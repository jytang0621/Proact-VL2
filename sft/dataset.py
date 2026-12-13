import json
import logging
import os
import random
import traceback
from dataclasses import dataclass, fields

import torch
from qwen_vl_utils import process_vision_info as process_vision_info_vl
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import Dataset

from proactvl.utils.constants import (
    ACTIVE_EOS_TOKEN,
    DEFAULT_ASSISTANT_ROLE_TOKEN,
    DEFAULT_IM_END_TOKEN,
    DEFAULT_IM_START_TOKEN,
    DEFAULT_SILENCE_TEXT,
    DEFAULT_SYSTEM_ROLE_TOKEN,
    DEFAULT_USER_ROLE_TOKEN,
    IGNORE_INDEX,
    MAX_PIXELS,
    MAX_VIDEO_PIXELS,
    MIN_PIXELS,
)
from proactvl.eval.peer_timing import PROMPT_VISIBLE_TIMING
from proactvl.utils.prompt_dump import maybe_log_prompt
from proactvl.utils.conversations import construct_system_prompt


logger = logging.getLogger(__name__)


def _is_peer_turn(item: dict) -> bool:
    """True for a non-empty user-role turn spoken by a named co-speaker."""
    return (
        item.get("role") == "user"
        and item.get("speaker") not in (None, "", "user")
        and bool((item.get("text") or "").strip())
    )


def validate_peer_timing(ann: dict) -> None:
    """Require named co-speaker text to use the stored prompt-visible clock."""
    has_peer = any(_is_peer_turn(item) for item in ann.get("annotations", []) or [])
    declared = ann.get("peer_timing")
    if declared is None:
        if not has_peer:
            return
        raise ValueError(
            "multi-speaker SFT record has no peer_timing metadata; build it with "
            "`python -m data_pipeline.sft`"
        )
    if declared != PROMPT_VISIBLE_TIMING:
        raise ValueError(
            f"SFT dataset requires stored prompt-visible peer timing {PROMPT_VISIBLE_TIMING!r}; "
            f"got {declared!r}"
        )


@dataclass
class SupervisedSample:
    input_ids: torch.Tensor
    pixel_values_videos: torch.Tensor
    video_grid_thw: torch.Tensor
    attention_mask: torch.Tensor
    labels: torch.Tensor
    protect_silence_mask: torch.Tensor
    first_silence_mask: torch.Tensor
    boundary_weight: torch.Tensor | None = None


def _annotation_second(value, field: str, one_ann: dict) -> int:
    """Annotation ``start``/``end`` as an int second. Integral floats (``3.0``)
    are accepted; anything else is rejected rather than silently truncated."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"Annotation {field} must be a number: {one_ann}")
    if value != int(value):
        raise ValueError(f"Annotation {field} must be a whole second: {one_ann}")
    return int(value)


def rendered_annotations(ann: dict):
    """Yield ``(kind, start, end, one_ann)`` for every annotation that
    `construct_conversation_prompt` renders, in file order, where ``kind`` is
    ``"assistant"``, ``"peer"`` (named co-speaker text) or ``"query"`` (viewer
    query) and ``start``/``end`` are int seconds.

    This is the single source of truth for which annotations appear in the
    prompt: annotations outside ``[video_begin, video_end]`` are skipped (that
    second renders as silence), and invalid ones raise. The loss-mask helpers in
    `SFTDataset` use it too, so masks and prompt cannot disagree."""
    video_begin = int(ann["video_begin"])
    video_end = int(ann["video_end"])
    for one_ann in ann.get("annotations") or []:
        start = _annotation_second(one_ann["start"], "start", one_ann)
        end = _annotation_second(one_ann["end"], "end", one_ann)
        if end > video_end or start < video_begin:
            continue
        role = one_ann["role"]
        if role == "assistant":
            if not one_ann.get("text", ""):
                raise ValueError(f"Assistant annotation must contain text: {one_ann}")
            yield "assistant", start, end, one_ann
        elif role == "user":
            if (
                one_ann.get("text")
                and one_ann["text"].strip()
                and one_ann.get("speaker") != "user"
            ):
                yield "peer", start, end, one_ann
            elif (
                one_ann.get("query")
                and one_ann["query"].strip()
                and one_ann.get("speaker") == "user"
            ):
                yield "query", start, end, one_ann
            else:
                raise ValueError(f"User annotation must contain text or query: {one_ann}")
        else:
            raise ValueError(f"Invalid role: {one_ann['role']}")


def construct_conversation_prompt(
    ann,
    active_eos_token: str = "",
    silence_text: str = DEFAULT_SILENCE_TEXT,
):
    """Render a clip as a Qwen3-VL chat: a system turn, then one user turn (the
    one-second video chunk plus any history, co-speaker text or viewer query) and
    one assistant turn per second. Kept in sync with the prompt builder in
    proactvl/eval/streaming_inference.py."""
    video_begin_time = int(ann["video_begin"])
    video_end_time = int(ann["video_end"])
    cur_conversation = [
        {
            "role": "system",
            "content": [{"type": "text", "text": ann["system_prompt"]}],
        }
    ]

    for second in range(video_begin_time, video_end_time):
        cur_conversation.append(
            {
                "role": "user",
                "content": [
                    {
                        "type": "video",
                        "video": ann["video_path"],
                        "video_start": video_begin_time,
                        "video_end": video_end_time,
                        "nframes": 2 * int(video_end_time - video_begin_time),
                        "chunk_start": second,
                        "chunk_end": second + 1,
                        "min_pixels": MIN_PIXELS,
                        "max_pixels": min(
                            MAX_PIXELS,
                            MAX_VIDEO_PIXELS // (video_end_time - video_begin_time),
                        ),
                    }
                ],
            }
        )
        cur_conversation.append({"role": "assistant", "content": []})

    if ann.get("history") and ann["history"].strip():
        cur_conversation[1]["content"].insert(0, {"type": "text", "text": ann["history"]})

    for kind, start, _end, one_ann in reversed(list(rendered_annotations(ann))):
        begin_idx = start - video_begin_time
        if kind == "assistant":
            assistant_text = one_ann["text"]
            is_silent = assistant_text == silence_text
            if is_silent:
                rendered_text = assistant_text
            elif assistant_text[-1] not in [".", "!", "?"]:
                rendered_text = assistant_text + active_eos_token
            else:
                rendered_text = assistant_text
            # Annotations are visited in reverse, so prepend to keep the
            # utterances of one second in chronological order.
            assistant_content = cur_conversation[begin_idx * 2 + 2]["content"]
            if assistant_content and not is_silent:
                assistant_content[0]["text"] = " " + assistant_content[0]["text"]
            assistant_content.insert(0, {"type": "text", "text": rendered_text})
        elif kind == "peer":
            to_append_text = f'[{one_ann["speaker"]}]: {one_ann["text"]}'
            if to_append_text[-1] not in [".", "!", "?"]:
                to_append_text += active_eos_token
            if cur_conversation[begin_idx * 2 + 1]["content"][0]["type"] == "text":
                cur_conversation[begin_idx * 2 + 1]["content"][0]["text"] += (
                    " " + to_append_text
                )
            else:
                cur_conversation[begin_idx * 2 + 1]["content"].insert(
                    0, {"type": "text", "text": to_append_text}
                )
        else:  # "query"
            # Queries are the only text after the video part; queries of the
            # same second share one <query> block, as at inference.
            user_content = cur_conversation[begin_idx * 2 + 1]["content"]
            if user_content[-1]["type"] == "text":
                user_content[-1]["text"] += " " + one_ann["query"]
            else:
                user_content.append({"type": "text", "text": one_ann["query"]})

    for conv in cur_conversation:
        if conv["role"] == "assistant":
            if not conv["content"]:
                conv["content"].append({"type": "text", "text": silence_text})
        elif conv["role"] == "user":
            if conv["content"][0]["type"] != "video":
                conv["content"][0]["text"] = (
                    "<history>" + conv["content"][0]["text"] + "</history>"
                )
            if conv["content"][-1]["type"] != "video":
                conv["content"][-1]["text"] = (
                    "<query>" + conv["content"][-1]["text"] + "</query>"
                )
    return cur_conversation


class SFTDataset(Dataset):
    """Per-second streaming commentary clips rendered as Qwen3-VL chat samples."""

    def __init__(
        self,
        combined_jsonl_path: str,
        data_dir_path: str,
        processor,
        onset_weight: float = 1.0,
        boundary_ramp: list[float] | None = None,
    ):
        super().__init__()
        self.processor = processor
        if processor.__class__.__name__ != "Qwen3VLProcessor":
            raise NotImplementedError(
                "sft/ supports Qwen3-VL processors only, got "
                f"{processor.__class__.__name__}"
            )
        self.data_dir_path = data_dir_path
        self.silence_text = DEFAULT_SILENCE_TEXT
        self.onset_weight = onset_weight
        self.boundary_ramp = list(boundary_ramp) if boundary_ramp else [1.0]
        self._boundary_weighting = self.onset_weight != 1.0
        self.im_start_token_id = self.processor.tokenizer.convert_tokens_to_ids(
            DEFAULT_IM_START_TOKEN
        )
        self.im_end_token_id = self.processor.tokenizer.convert_tokens_to_ids(
            DEFAULT_IM_END_TOKEN
        )
        self.ann_list = []

        with open(combined_jsonl_path, "r", encoding="utf-8") as handle:
            for line in handle:
                if not line.strip():
                    continue
                ann = json.loads(line)
                validate_peer_timing(ann)
                ann["video_path"] = os.path.join(data_dir_path, ann["video_path"])
                ann["system_prompt"] = construct_system_prompt(
                    ann["metadata"]["dataset_name"],
                    ann["metadata"]["tag"],
                    ann["active_speaker"]["persona"],
                )
                self.ann_list.append(ann)

    def __len__(self):
        return len(self.ann_list)

    def _chat_spans(self, input_ids: torch.Tensor):
        """Yield ``(start, end, role)`` for every ``<|im_start|>role ... <|im_end|>``
        span, where ``start``/``end`` index the two delimiter tokens."""
        im_start_index = torch.where(input_ids == self.im_start_token_id)[1]
        im_end_index = torch.where(input_ids == self.im_end_token_id)[1]
        for start_idx, end_idx in zip(im_start_index.tolist(), im_end_index.tolist()):
            if start_idx >= end_idx:
                raise ValueError(f"Invalid chat span: {start_idx}, {end_idx}")
            role = self.processor.tokenizer.convert_ids_to_tokens(
                input_ids[0][start_idx + 1].item()
            )
            yield start_idx, end_idx, role

    def _assistant_turn_spans(self, input_ids: torch.Tensor, video_begin: int):
        """Yield ``(second, start, end)`` for every assistant turn. The k-th
        assistant turn is second ``video_begin + k`` because
        `construct_conversation_prompt` emits exactly one user+assistant pair
        per second, in order."""
        assistant_ord = 0
        for start_idx, end_idx, role in self._chat_spans(input_ids):
            if role == DEFAULT_ASSISTANT_ROLE_TOKEN:
                yield video_begin + assistant_ord, start_idx, end_idx
                assistant_ord += 1

    def prepare_labels_for_multimodal(self, input_ids: torch.Tensor) -> torch.Tensor:
        """Supervise only assistant content: system/user spans are fully masked;
        for assistant spans the ``<|im_start|>assistant\\n`` header and the
        token after ``<|im_end|>`` are masked, while the content and
        ``<|im_end|>`` stay supervised."""
        labels = input_ids.clone()
        for start_idx, end_idx, role in self._chat_spans(input_ids):
            if role in {DEFAULT_SYSTEM_ROLE_TOKEN, DEFAULT_USER_ROLE_TOKEN}:
                labels[0][start_idx : end_idx + 2] = IGNORE_INDEX
            elif role == DEFAULT_ASSISTANT_ROLE_TOKEN:
                labels[0][start_idx : start_idx + 3] = IGNORE_INDEX
                labels[0][end_idx + 1] = IGNORE_INDEX
            else:
                raise ValueError(f"Invalid role token: {role}")
        return labels

    def _cocaster_seconds(self, ann) -> set:
        """Seconds where a named co-speaker (co-host or fellow commentator, as
        opposed to the viewer, whose input is a query) is talking. Silence at
        these seconds means yielding the turn and uses defer_silence_keep_prob.
        Only peer turns that the prompt actually renders count."""
        secs = set()
        for kind, start, end, _ in rendered_annotations(ann):
            if kind == "peer":
                secs.update(range(start, end))
        return secs

    def _assistant_silent_seconds(self, ann) -> set:
        """Seconds rendered as the assistant's silence target in this clip: no
        rendered assistant annotation, or only silence-text ones. Uses the same
        annotation filter as `construct_conversation_prompt`."""
        b = int(ann["video_begin"]); e = int(ann["video_end"])
        speaking = {
            start for kind, start, _end, one_ann in rendered_annotations(ann)
            if kind == "assistant" and one_ann["text"] != self.silence_text
        }
        return {s for s in range(b, e) if s not in speaking}

    def _first_silence_seconds(self, ann) -> set:
        """Seconds that are the FIRST of a silence run (this second is silent,
        the previous second was speaking). Seconds without an assistant
        annotation default to silence in `construct_conversation_prompt`, so
        the silent set includes those gaps. Deciding to *stop* talking is a
        rare transition that is kept at first_silence_keep_prob.

        The clip's first second is never flagged: the second before it lies
        outside the clip, so there is no evidence the assistant was speaking.
        `_reply_onset_seconds` excludes the first second for the same reason."""
        b = int(ann["video_begin"])
        silent = self._assistant_silent_seconds(ann)
        return {s for s in silent if s > b and (s - 1) not in silent}

    def _reply_onset_seconds(self, ann) -> set:
        """Seconds that START a speaking run (this second speaks, the previous
        second was silent). The decision to begin talking — upweighted in the
        loss."""
        b = int(ann["video_begin"]); e = int(ann["video_end"])
        silent = self._assistant_silent_seconds(ann)
        return {s for s in range(b, e) if s not in silent and (s - 1) in silent}

    def _build_assistant_sec_mask(self, input_ids, secs, video_begin):
        """Bool mask over `input_ids` flagging the assistant-turn tokens
        (``<|im_start|>`` through the token after ``<|im_end|>``) at the given
        seconds."""
        mask = torch.zeros_like(input_ids, dtype=torch.bool)
        if not secs:
            return mask
        for sec, start_idx, end_idx in self._assistant_turn_spans(input_ids, video_begin):
            if sec in secs:
                mask[0][start_idx : end_idx + 2] = True
        return mask

    def _build_boundary_weight(self, input_ids, ann):
        """Per-token float weight tensor (1.0 default) with a one-sided ramped
        upweight extending FORWARD from each reply-onset (decide-to-speak)
        boundary into the following speech, peaking at onset_weight.

        The bonus at distance ``d`` seconds from an onset is
        ``(onset_weight - 1) * boundary_ramp[d]``; expansion stops at the first
        non-speaking second so the ramp never leaks into idle silence, and
        overlapping windows are merged by max."""
        b = int(ann["video_begin"]); e = int(ann["video_end"])
        speaking_secs = set(range(b, e)) - self._assistant_silent_seconds(ann)
        bonus_by_sec = {}
        for onset in self._reply_onset_seconds(ann):
            for d, r in enumerate(self.boundary_ramp):
                sec = onset + d
                if d > 0 and sec not in speaking_secs:
                    break
                bonus = (self.onset_weight - 1.0) * float(r)
                if bonus <= 0.0:
                    continue
                if bonus > bonus_by_sec.get(sec, 0.0):
                    bonus_by_sec[sec] = bonus

        weights = torch.ones_like(input_ids, dtype=torch.float)
        if not bonus_by_sec:
            return weights
        for sec, start_idx, end_idx in self._assistant_turn_spans(input_ids, b):
            bonus = bonus_by_sec.get(sec)
            if bonus is not None:
                weights[0][start_idx : end_idx + 2] = 1.0 + bonus
        return weights

    def _maybe_log_prompt(self, text: str, source: str, ann: dict | None = None):
        maybe_log_prompt(
            text,
            source=source,
            split="train",
            ann=ann,
            default_log_count=2,
        )

    def _prepare_qwen3_inputs(self, conversation, ann=None):
        text = self.processor.apply_chat_template(
            conversation, add_generation_prompt=False, tokenize=False
        )
        self._maybe_log_prompt(text, source="qwen3_vl", ann=ann)
        images, videos, video_kwargs = process_vision_info_vl(
            conversation[1:2],
            image_patch_size=16,
            return_video_kwargs=True,
            return_video_metadata=True,
        )
        videos, video_metadatas = zip(*videos)
        chunk_length = len(videos[0]) // 2
        videos = [videos[0][i : i + 2] for i in range(0, len(videos[0]), 2)]
        video_metadatas = [
            {
                "fps": video_metadatas[0]["fps"],
                "frames_indices": video_metadatas[0]["frames_indices"][i * 2 : i * 2 + 2],
                "total_num_frames": video_metadatas[0]["total_num_frames"],
                "video_backend": video_metadatas[0]["video_backend"],
            }
            for i in range(chunk_length)
        ]
        inputs = self.processor(
            text=text,
            images=images,
            videos=videos,
            video_metadata=video_metadatas,
            return_tensors="pt",
            do_resize=False,
            **video_kwargs,
        )
        return inputs

    def _build_sample(self, index):
        ann = self.ann_list[index]
        conversation = construct_conversation_prompt(
            ann,
            active_eos_token=ACTIVE_EOS_TOKEN,
            silence_text=self.silence_text,
        )
        inputs = self._prepare_qwen3_inputs(conversation, ann=ann)
        labels = self.prepare_labels_for_multimodal(inputs["input_ids"])
        protect_silence_mask = self._build_assistant_sec_mask(
            inputs["input_ids"],
            self._cocaster_seconds(ann),
            int(ann["video_begin"]),
        )
        first_silence_mask = self._build_assistant_sec_mask(
            inputs["input_ids"],
            self._first_silence_seconds(ann),
            int(ann["video_begin"]),
        )
        boundary_weight = None
        if self._boundary_weighting:
            boundary_weight = self._build_boundary_weight(inputs["input_ids"], ann)
        allowed_fields = {f.name for f in fields(SupervisedSample)}
        inputs = {k: v for k, v in inputs.items() if k in allowed_fields}
        return SupervisedSample(
            **inputs, labels=labels, protect_silence_mask=protect_silence_mask,
            first_silence_mask=first_silence_mask,
            boundary_weight=boundary_weight,
        )

    def __getitem__(self, index):
        """Build sample ``index``. If building raises (other than
        NotImplementedError), log a warning and retry with a uniformly random
        index (which may repeat), up to 8 attempts in total, then raise
        RuntimeError."""
        max_retries = 8
        attempt_index = index
        for attempt in range(max_retries):
            try:
                return self._build_sample(attempt_index)
            except NotImplementedError:
                raise
            except Exception as exc:
                self.num_load_failures = getattr(self, "num_load_failures", 0) + 1
                ann = (
                    self.ann_list[attempt_index]
                    if 0 <= attempt_index < len(self.ann_list)
                    else {}
                )
                logger.warning(
                    "[sft.dataset] failed to load sample idx=%s "
                    "video=%s (%s: %s); resampling (attempt %d/%d, %d load "
                    "failures so far in this worker)\n%s",
                    attempt_index,
                    ann.get("video_path") if isinstance(ann, dict) else None,
                    type(exc).__name__,
                    exc,
                    attempt + 1,
                    max_retries,
                    self.num_load_failures,
                    traceback.format_exc(limit=2),
                )
                attempt_index = random.randint(0, len(self.ann_list) - 1)
        raise RuntimeError(
            f"Failed to load a usable sample after {max_retries} retries "
            f"starting from index {index}."
        )


class SFTDataCollator:
    def __init__(self, tokenizer, silent_token_ids: list[int] | None = None,
                 silence_keep_prob: float = 1.0,
                 defer_silence_keep_prob: float = 1.0,
                 first_silence_keep_prob: float = 1.0,
                 pixel_values_dtype: torch.dtype = torch.bfloat16):
        self.tokenizer = tokenizer
        self.silent_token_ids = list(silent_token_ids) if silent_token_ids else None
        self.silence_keep_prob = silence_keep_prob
        self.defer_silence_keep_prob = defer_silence_keep_prob
        self.first_silence_keep_prob = first_silence_keep_prob
        self.pixel_values_dtype = pixel_values_dtype

    def __call__(self, samples):
        input_ids_list = [sample.input_ids.squeeze(0) for sample in samples]
        attention_mask_list = [sample.attention_mask.squeeze(0) for sample in samples]
        pixel_values_videos_list = [sample.pixel_values_videos.squeeze(0) for sample in samples]
        # One (t, h, w) row per one-second chunk; reshape rather than squeeze so
        # a single-chunk sample keeps its [1, 3] shape.
        video_grid_thw_list = [sample.video_grid_thw.reshape(-1, 3) for sample in samples]
        labels_list = [sample.labels.squeeze(0) for sample in samples]

        pad_token_id = self.tokenizer.convert_tokens_to_ids(self.tokenizer.pad_token)

        batch_input_ids = pad_sequence(
            input_ids_list,
            batch_first=True,
            padding_value=pad_token_id,
        )
        batch_attention_mask = pad_sequence(
            attention_mask_list,
            batch_first=True,
            padding_value=0,
        )
        batch_pixel_values_videos = torch.cat(pixel_values_videos_list, dim=0)
        batch_video_grid_thw = torch.cat(video_grid_thw_list, dim=0)
        batch_labels = pad_sequence(
            labels_list,
            batch_first=True,
            padding_value=IGNORE_INDEX,
        )

        batch_protect = pad_sequence(
            [sample.protect_silence_mask.squeeze(0) for sample in samples],
            batch_first=True,
            padding_value=False,
        )
        batch_first = pad_sequence(
            [sample.first_silence_mask.squeeze(0) for sample in samples],
            batch_first=True,
            padding_value=False,
        )

        if (
            self.silent_token_ids
            and (
                0.0 <= self.silence_keep_prob < 1.0
                or 0.0 <= self.defer_silence_keep_prob < 1.0
                or 0.0 <= self.first_silence_keep_prob < 1.0
            )
        ):
            N = len(self.silent_token_ids)
            T = batch_labels.shape[1]
            if T >= N:
                starts = (batch_labels[:, : T - N + 1] == self.silent_token_ids[0])
                for i in range(1, N):
                    starts = starts & (
                        batch_labels[:, i : T - N + 1 + i] == self.silent_token_ids[i]
                    )
                keep_map = torch.full_like(
                    starts, self.silence_keep_prob, dtype=torch.float
                )
                keep_map = torch.where(
                    batch_protect[:, : T - N + 1],
                    torch.tensor(
                        self.defer_silence_keep_prob,
                        device=batch_labels.device,
                        dtype=torch.float,
                    ),
                    keep_map,
                )
                keep_map = torch.where(
                    batch_first[:, : T - N + 1],
                    torch.tensor(
                        self.first_silence_keep_prob,
                        device=batch_labels.device,
                        dtype=torch.float,
                    ),
                    keep_map,
                )
                if starts.any():
                    drop_start = (
                        torch.rand(starts.shape, device=batch_labels.device)
                        >= keep_map
                    ) & starts
                    full_mask = torch.zeros_like(batch_labels, dtype=torch.bool)
                    for i in range(N):
                        full_mask[:, i : T - N + 1 + i] |= drop_start
                    batch_labels = batch_labels.masked_fill(
                        full_mask, IGNORE_INDEX
                    )

        batch_pixel_values_videos = batch_pixel_values_videos.to(self.pixel_values_dtype)

        batch = {
            "input_ids": batch_input_ids,
            "attention_mask": batch_attention_mask,
            "pixel_values_videos": batch_pixel_values_videos,
            "video_grid_thw": batch_video_grid_thw,
            "labels": batch_labels,
        }
        if samples[0].boundary_weight is not None:
            bw_list = [s.boundary_weight.squeeze(0) for s in samples]
            batch["loss_weights"] = pad_sequence(
                bw_list, batch_first=True, padding_value=1.0
            )
        return batch
