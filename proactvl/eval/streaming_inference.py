"""Per-second causal streaming inference for Proact-VL2 checkpoints.

Library used by ``proactvl.eval.run_eval_shard`` (launched by
``eval/scripts/run_eval_parallel.sh``). At every second the conversation is
rebuilt the way ``sft.dataset`` renders training samples, and the model's own
previous outputs (never the reference) form the assistant history.

Two backends build the same prompts and split the video into one 2-frame clip
per second:

* Hugging Face ``generate`` (``per_record_inference``) decodes the video with
  ``qwen_vl_utils``. The per-frame pixel budget is
  ``min(MAX_PIXELS, MAX_VIDEO_PIXELS // (video_end - video_begin))``
  (``proactvl.utils.constants``, shared with SFT), so long clips are seen at
  a lower resolution.
* An offline SGLang engine (``batched_sglang_record_inference``) reads frames
  from the pre-decoded frame cache built by the launcher, with a fixed
  per-frame budget (``PROACTVL_VIDEO_MIN_PIXELS`` / ``PROACTVL_VIDEO_MAX_PIXELS`` /
  ``PROACTVL_VIDEO_MAX_SECONDS``, default ``128*28*28`` / ``196*28*28`` / 60;
  the last caps the cached seconds per clip, 2 frames each).
  Without a frame cache it falls back to ``qwen_vl_utils`` like the HF backend.
"""
from __future__ import annotations

import hashlib
import os
import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterator, Optional, Sequence

import torch

from transformers import AutoProcessor, AutoModelForImageTextToText

from proactvl.data.video_frame_cache import (
    DEFAULT_MAX_PIXELS as RL_MAX_PIXELS,
    FRAMES_PER_SECOND,
    FrameCacheError,
    cache_spec,
    get_frame_cache_reader,
)
from proactvl.eval.peer_timing import visible_peer_turns
from proactvl.utils.constants import (
    ACTIVE_EOS_TOKEN,
    DEFAULT_SILENCE_TEXT,
    MAX_PIXELS,
    MAX_VIDEO_PIXELS,
    MIN_PIXELS,
)
from proactvl.utils.silence import is_silent_text
from proactvl.utils.prompt_dump import maybe_log_prompt

# Frame-cache budget of the SGLang backend (also the defaults of
# eval/scripts/run_eval_parallel.sh): the RL rollout per-frame pixel budget
# and up to 60 seconds per clip.
EVAL_CACHE_MAX_PIXELS = RL_MAX_PIXELS
EVAL_CACHE_MAX_SECONDS = 60

SILENCE = DEFAULT_SILENCE_TEXT



@dataclass
class SglangRecordState:
    """Progress of one record in ``batched_sglang_record_inference``."""
    position: int
    sample_index: int
    record: dict
    second: int
    history: list[tuple[int, str]] = field(default_factory=list)
    predictions: list[dict] = field(default_factory=list)
    video_turn_cache: dict[tuple[str, int], tuple[torch.Tensor, dict]] = field(
        default_factory=dict
    )
    started_at: float = field(default_factory=time.time)

    @property
    def done(self) -> bool:
        return self.second >= int(self.record["video_end"])


@dataclass
class PreparedSglangStep:
    """SGLang request for the current second of one record."""
    prompt: str
    videos: Optional[list]
    video_metadata: Optional[list[dict]]
    sampling_params: dict


@dataclass
class CompletedSglangRecord:
    """Per-second predictions of a finished record."""
    position: int
    sample_index: int
    record: dict
    predictions: list[dict]
    elapsed_s: float


def stable_sampling_seed(base_seed: int, sample_index: int, second: int) -> int:
    """Return an order-independent signed-int64-safe sampling seed."""
    payload = f"{int(base_seed)}|{int(sample_index)}|{int(second)}".encode("utf-8")
    return int.from_bytes(hashlib.sha256(payload).digest()[:8], "big") % (2**63)


def _is_lora_dir(p: Path) -> bool:
    return p.is_dir() and (p / "adapter_config.json").is_file()


def _is_full_model_dir(p: Path) -> bool:
    return p.is_dir() and (p / "config.json").is_file()


def resolve_model_sources(base_model: str | Path,
                          ckpt: str | Path) -> tuple[str, str | None]:
    """Classify ``ckpt`` into the arguments expected by ``load_model``."""
    ckpt_path = Path(ckpt)
    if _is_lora_dir(ckpt_path):
        return str(base_model), str(ckpt_path)
    if _is_full_model_dir(ckpt_path):
        return str(ckpt_path), None
    raise ValueError(
        f"{ckpt_path} is neither a LoRA dir (adapter_config.json) "
        "nor a full model dir (config.json)."
    )


def load_model(base_model: str, lora_dir: str | None, dtype: str):
    """Load the HF model on CUDA (LoRA merged in when given) and its processor.
    ``PROACTVL_ATTN_IMPL`` sets ``attn_implementation`` (default
    ``flash_attention_2``; e.g. ``sdpa`` without flash-attn)."""
    torch_dtype = {"bf16": torch.bfloat16, "fp16": torch.float16,
                   "fp32": torch.float32}[dtype]
    processor = AutoProcessor.from_pretrained(base_model)
    model = AutoModelForImageTextToText.from_pretrained(
        base_model, torch_dtype=torch_dtype,
        attn_implementation=os.environ.get("PROACTVL_ATTN_IMPL", "flash_attention_2"),
        low_cpu_mem_usage=True,
    )
    if lora_dir:
        from peft import PeftModel
        print(f"[eval_shard] loading LoRA adapter from {lora_dir}")
        model = PeftModel.from_pretrained(model, lora_dir)
        model = model.merge_and_unload()
    model.eval()
    model = model.to("cuda")
    return model, processor


def build_conversation_for_second(record, second, history,
                                   inject_history: bool = True):
    """Build the conversation for predicting ``second`` the way
    ``sft.dataset.construct_conversation_prompt`` renders training clips.

    There is one user turn (a 1-s video chunk) per second from
    ``video_begin`` to ``second``. Each earlier second is
    followed by an assistant turn holding the model's own output from
    ``history`` (``[SILENT]`` when silent).

      * Before the video, ``<history>...</history>`` holds ``record["history"]``
        (first turn, when ``inject_history``) and the named peer lines visible at that second
        (``peer_timing.visible_peer_turns``), rendered as ``[SPEAKER]: text``.
      * After the video, ``<query>...</query>`` holds the user queries that
        start at that second, plus ``record["query"]`` on the first turn
        unless one of those queries already has the same text.
      * Assistant and peer lines that do not end in ``.``, ``!`` or ``?`` get
        ``ACTIVE_EOS_TOKEN`` appended.
    """
    begin = int(record["video_begin"])
    end = int(record["video_end"])

    cocaster_by_sec: dict[int, list[dict]] = {}
    for ct in record.get("cocaster_turns", []) or []:
        try:
            s_ct = int(float(ct["start"]))
        except (KeyError, ValueError, TypeError):
            continue
        cocaster_by_sec.setdefault(s_ct, []).append(ct)

    history_text = (record.get("history") or "").strip()

    convo = [{"role": "system",
              "content": [{"type": "text", "text": record["system_prompt"]}]}]

    for sec in range(begin, second + 1):
        prefix_parts: list[str] = []
        if inject_history and sec == begin and history_text:
            prefix_parts.append(history_text)
        for ct in reversed(visible_peer_turns(record, sec)):
            spk = ct.get("speaker") or ""
            txt = (ct.get("text") or "").strip()
            if not txt:
                continue
            line = f"[{spk}]: {txt}"
            if line[-1] not in (".", "!", "?"):
                line += ACTIVE_EOS_TOKEN
            prefix_parts.append(line)

        suffix_parts: list[str] = []
        for ct in reversed(cocaster_by_sec.get(sec, [])):
            if (ct.get("speaker") or "") != "user":
                continue
            qtxt = (ct.get("query") or "").strip()
            if qtxt:
                suffix_parts.append(qtxt)
        record_query = (record.get("query") or "").strip()
        # The task query usually also arrives as the user annotation at
        # video_begin; render it once, as SFT and RL prompts do.
        if sec == begin and record_query and record_query not in suffix_parts:
            suffix_parts.append(record_query)

        user_content = []
        if prefix_parts:
            user_content.append({
                "type": "text",
                "text": "<history>" + " ".join(prefix_parts) + "</history>",
            })
        user_content.append({
            "type": "video",
            "video": record["video_path"],
            "video_start": begin,
            "video_end": end,
            "nframes": FRAMES_PER_SECOND * (end - begin),
            "chunk_start": sec,
            "chunk_end": sec + 1,
            "min_pixels": MIN_PIXELS,
            "max_pixels": min(MAX_PIXELS, MAX_VIDEO_PIXELS // max(1, end - begin)),
        })
        if suffix_parts:
            user_content.append({
                "type": "text",
                "text": "<query>" + " ".join(suffix_parts) + "</query>",
            })
        convo.append({"role": "user", "content": user_content})

        if sec < second:
            prev = next((txt for (t, txt) in history if t == sec), SILENCE)
            prev = prev or SILENCE
            if prev != SILENCE and prev[-1] not in (".", "!", "?"):
                prev = prev + ACTIVE_EOS_TOKEN
            convo.append({"role": "assistant",
                          "content": [{"type": "text", "text": prev}]})
    return convo


def _processor_image_patch_size(processor) -> int:
    """Positive integer ``processor.image_processor.patch_size``."""
    image_processor = getattr(processor, "image_processor", None)
    patch_size = getattr(image_processor, "patch_size", None)
    try:
        value = int(patch_size)
    except (TypeError, ValueError) as exc:
        raise FrameCacheError(
            f"cannot determine image patch size from {processor.__class__.__name__}"
        ) from exc
    if value <= 0:
        raise FrameCacheError(f"invalid processor image patch size: {value}")
    return value


def eval_frame_cache_spec(processor) -> dict:
    """Return the video preprocessing spec the eval frame cache must match."""
    return cache_spec(
        image_patch_size=_processor_image_patch_size(processor),
        min_pixels=int(os.getenv(
            "PROACTVL_VIDEO_MIN_PIXELS", str(MIN_PIXELS)
        )),
        max_pixels=int(os.getenv(
            "PROACTVL_VIDEO_MAX_PIXELS", str(EVAL_CACHE_MAX_PIXELS)
        )),
        max_seconds=int(os.getenv(
            "PROACTVL_VIDEO_MAX_SECONDS", str(EVAL_CACHE_MAX_SECONDS)
        )),
    )


def get_validated_eval_frame_cache_reader(processor):
    """Configured frame-cache reader, or None; raises if its spec differs from
    ``eval_frame_cache_spec(processor)``."""
    reader = get_frame_cache_reader()
    if reader is None:
        return None
    expected = eval_frame_cache_spec(processor)
    if reader.spec != expected:
        raise FrameCacheError(
            "eval/frame-cache preprocessing mismatch: "
            f"eval={expected!r}, cache={reader.spec!r}"
        )
    return reader


def _conversation_video_turns(convo: list[dict]):
    """Yield ``(video_path, chunk_start)`` for the video entry of each user turn."""
    for message in convo:
        if message["role"] != "user":
            continue
        for part in message["content"]:
            if part["type"] == "video":
                yield part["video"], int(part["chunk_start"])


def prepare_video_turns(
    processor,
    convo: list[dict],
    video_turn_cache: Optional[
        dict[tuple[str, int], tuple[torch.Tensor, dict]]
    ] = None,
):
    """Return ``(images, videos, video_metadata, video_kwargs)`` for ``convo``.

    Videos are split into one 2-frame clip per user turn, with per-clip frame
    metadata, as ``sft.dataset`` prepares Qwen3-VL training inputs. Frames come
    from the pre-decoded frame cache when ``PROACTVL_FRAME_CACHE_MANIFEST`` is
    set (``video_turn_cache`` keeps already-loaded seconds across calls),
    otherwise from ``qwen_vl_utils`` with the pixel budget in the conversation's
    video entries. Both backends call this function.
    """
    reader = get_validated_eval_frame_cache_reader(processor)
    if reader is not None:
        cached = video_turn_cache if video_turn_cache is not None else {}
        conversation_turns = list(_conversation_video_turns(convo))
        if video_turn_cache is not None:
            active_keys = set(conversation_turns)
            for key in list(cached):
                if key not in active_keys:
                    del cached[key]
        videos_grouped = []
        metadata_grouped = []
        for video_path, second in conversation_turns:
            key = (video_path, second)
            value = cached.get(key)
            if value is None:
                value = reader.load_second(video_path, second)
                cached[key] = value
            frames, metadata = value
            videos_grouped.append(frames)
            metadata_grouped.append(dict(metadata))
        if not videos_grouped:
            return None, None, None, {}
        fps_values = {float(metadata["fps"]) for metadata in metadata_grouped}
        if len(fps_values) != 1:
            raise FrameCacheError(
                f"cached video turns disagree on FPS: {sorted(fps_values)}"
            )
        return (
            None,
            videos_grouped,
            metadata_grouped,
            {"fps": fps_values.pop()},
        )

    from qwen_vl_utils import process_vision_info as process_vision_info_vl

    images, raw_videos, video_kwargs = process_vision_info_vl(
        convo[1:2],
        image_patch_size=_processor_image_patch_size(processor),
        return_video_kwargs=True,
        return_video_metadata=True,
    )
    if not raw_videos:
        return images, None, None, video_kwargs

    videos_first, source_metadata = raw_videos[0]
    n_user_turns = sum(1 for message in convo if message["role"] == "user")
    offsets = range(0, FRAMES_PER_SECOND * n_user_turns, FRAMES_PER_SECOND)
    videos_grouped = [
        videos_first[offset:offset + FRAMES_PER_SECOND] for offset in offsets
    ]
    fps = float(source_metadata["fps"])
    frame_indices = list(source_metadata["frames_indices"])
    metadata_grouped = []
    for offset, clip in zip(offsets, videos_grouped):
        clip_indices = frame_indices[offset:offset + len(clip)]
        if len(clip_indices) != len(clip):
            raise RuntimeError(
                "Qwen3VL frame metadata does not align with video turns: "
                f"{len(clip_indices)} indices for {len(clip)} frames"
            )
        metadata_grouped.append({
            "fps": fps,
            "frames_indices": clip_indices,
            "total_num_frames": source_metadata["total_num_frames"],
            "video_backend": source_metadata["video_backend"],
        })
    return images, videos_grouped, metadata_grouped, video_kwargs


def _log_eval_prompt(text: str, record: dict, second: int) -> None:
    """``maybe_log_prompt`` for the rendered prompt of ``record`` at ``second``."""
    maybe_log_prompt(
        text,
        source="eval",
        ann={
            "metadata": {
                "dataset_name": record.get("source"),
                "tag": record.get("tag"),
            },
            "video_path": record.get("video_path"),
            "video_begin": second,
            "video_end": record.get("video_end"),
        },
        default_log_count=2,
    )


def _check_sample_index(do_sample: bool, sample_index: int) -> None:
    """Sampled decoding seeds each step from the global record index."""
    if do_sample and sample_index < 0:
        raise ValueError(
            "sampled eval requires a nonnegative global sample_index for "
            "order-independent seeding"
        )


def make_sglang_record_state(
    position: int,
    sample_index: int,
    record: dict,
) -> SglangRecordState:
    """Start state for one record at its first second."""
    begin = int(record["video_begin"])
    end = int(record["video_end"])
    if end <= begin:
        raise ValueError(f"record has invalid interval [{begin}, {end})")
    return SglangRecordState(
        position=position,
        sample_index=int(sample_index),
        record=record,
        second=begin,
    )


def prepare_sglang_step(
    processor,
    state: SglangRecordState,
    *,
    max_new_tokens: int,
    repetition_penalty: float,
    inject_history: bool,
    do_sample: bool,
    temperature: float,
    top_k: int,
    base_seed: int,
) -> PreparedSglangStep:
    """Render the prompt, video frames and sampling params for ``state.second``."""
    from proactvl.infer.sglang_video_client import hf_gen_kwargs_to_sglang

    second = state.second
    record = state.record
    convo = build_conversation_for_second(
        record,
        second,
        state.history,
        inject_history=inject_history,
    )
    text = processor.apply_chat_template(
        convo, add_generation_prompt=True, tokenize=False
    )
    _log_eval_prompt(text, record, second)
    _, videos, video_metadata, _ = prepare_video_turns(
        processor, convo, state.video_turn_cache
    )

    _check_sample_index(do_sample, state.sample_index)
    sampling_seed = (
        stable_sampling_seed(base_seed, state.sample_index, second)
        if state.sample_index >= 0 else None
    )
    sampling_params = hf_gen_kwargs_to_sglang(
        max_new_tokens=max_new_tokens,
        do_sample=do_sample,
        temperature=temperature,
        top_k=top_k,
        repetition_penalty=repetition_penalty,
        sampling_seed=sampling_seed,
    )
    return PreparedSglangStep(
        prompt=text,
        videos=videos,
        video_metadata=video_metadata,
        sampling_params=sampling_params,
    )


def apply_sglang_response(state: SglangRecordState, response: str) -> None:
    """Record the response for ``state.second`` and advance to the next second."""
    text = response.strip()
    active = not is_silent_text(text)
    state.predictions.append({
        "second": state.second,
        "active": active,
        "text": text,
    })
    state.history.append((state.second, text if active else SILENCE))
    state.second += 1


def batched_sglang_record_inference(
    processor,
    indexed_records: Sequence[tuple[int, int, dict]],
    *,
    max_concurrent_records: int = 4,
    max_new_tokens: int = 64,
    repetition_penalty: float = 1.05,
    inject_history: bool = True,
    do_sample: bool = False,
    temperature: float = 1.0,
    top_k: int = 0,
    base_seed: int = 0,
    client=None,
) -> Iterator[CompletedSglangRecord]:
    """SGLang backend: decode up to ``max_concurrent_records`` records together,
    one second of each per batch, and yield each record when it finishes."""
    if max_concurrent_records < 1:
        raise ValueError("max_concurrent_records must be positive")
    if client is None:
        from proactvl.infer.sglang_video_client import get_client
        client = get_client()

    pending = deque(indexed_records)
    active: list[SglangRecordState] = []

    def refill() -> None:
        while pending and len(active) < max_concurrent_records:
            position, sample_index, record = pending.popleft()
            active.append(make_sglang_record_state(position, sample_index, record))

    refill()
    while active:
        prepared = [
            prepare_sglang_step(
                processor,
                state,
                max_new_tokens=max_new_tokens,
                repetition_penalty=repetition_penalty,
                inject_history=inject_history,
                do_sample=do_sample,
                temperature=temperature,
                top_k=top_k,
                base_seed=base_seed,
            )
            for state in active
        ]
        responses = client.generate_batch(
            [step.prompt for step in prepared],
            [step.videos for step in prepared],
            [step.sampling_params for step in prepared],
            video_metadata=[step.video_metadata for step in prepared],
        )
        if len(responses) != len(active):
            raise RuntimeError(
                f"sglang returned {len(responses)} outputs for {len(active)} states"
            )

        survivors = []
        completed = []
        for state, response in zip(active, responses):
            apply_sglang_response(state, response)
            if state.done:
                completed.append(CompletedSglangRecord(
                    position=state.position,
                    sample_index=state.sample_index,
                    record=state.record,
                    predictions=state.predictions,
                    elapsed_s=time.time() - state.started_at,
                ))
            else:
                survivors.append(state)
        active = survivors
        refill()
        yield from completed


def per_record_inference(model, processor, record, *,
                         max_new_tokens=64,
                         repetition_penalty: float = 1.05,
                         inject_history: bool = True,
                         do_sample: bool = False,
                         temperature: float = 1.0,
                         top_k: int = 0,
                         sample_index: int = -1,
                         base_seed: int = 0):
    """Hugging Face backend: run one record second by second."""
    begin = int(record["video_begin"])
    end = int(record["video_end"])
    predictions = []
    history: list[tuple[int, str]] = []

    for sec in range(begin, end):
        convo = build_conversation_for_second(
            record, sec, history,
            inject_history=inject_history,
        )

        text = processor.apply_chat_template(
            convo, add_generation_prompt=True, tokenize=False
        )
        _log_eval_prompt(text, record, sec)
        images, videos, video_metadata, video_kwargs = prepare_video_turns(
            processor, convo
        )
        inputs = processor(
            text=text,
            images=images,
            videos=videos,
            video_metadata=video_metadata,
            return_tensors="pt",
            do_resize=False,
            **video_kwargs,
        ).to(model.device)
        if hasattr(model, "dtype") and inputs.get("pixel_values_videos") is not None:
            inputs["pixel_values_videos"] = inputs["pixel_values_videos"].to(
                model.dtype
            )

        gen_kwargs = {
            "max_new_tokens": max_new_tokens,
            "repetition_penalty": repetition_penalty,
            "do_sample": do_sample,
        }
        if do_sample:
            _check_sample_index(do_sample, sample_index)
            gen_kwargs["temperature"] = temperature
            if top_k and top_k > 0:
                gen_kwargs["top_k"] = top_k
        else:
            gen_kwargs["temperature"] = 1.0

        with torch.inference_mode():
            if do_sample:
                seed = stable_sampling_seed(base_seed, sample_index, sec)
                cuda_devices = []
                if model.device.type == "cuda":
                    cuda_devices = [
                        model.device.index
                        if model.device.index is not None
                        else torch.cuda.current_device()
                    ]
                with torch.random.fork_rng(devices=cuda_devices):
                    torch.manual_seed(seed)
                    if cuda_devices:
                        torch.cuda.manual_seed(seed)
                    out = model.generate(**inputs, **gen_kwargs)
            else:
                out = model.generate(**inputs, **gen_kwargs)
        gen_ids = out[0][inputs["input_ids"].shape[1]:]
        gen_text = processor.tokenizer.decode(
            gen_ids, skip_special_tokens=True
        ).strip()
        active = not is_silent_text(gen_text)
        predictions.append({"second": sec, "active": active, "text": gen_text})
        history.append((sec, gen_text if active else SILENCE))

        del inputs, out, gen_ids
        torch.cuda.empty_cache()

    return predictions
