"""Offline SGLang client for the streaming evaluator.

Video turns are passed to SGLang as pre-decoded frames wrapped in a marker dict
(``{"__proactvl_video_frames__": frames, "video_metadata": {...}}``), the same
format the RL rollout server uses, so SGLang never re-decodes the video file.

Requires an SGLang install patched by
``scripts/install_env.sh``
(``rl/recipe/proactive/changes/sglang_video_frames.py`` and
``rl/recipe/proactive/changes/sglang_rope_qwen_vl_text.py``);
``verify_sglang_runtime`` checks for both patches.
"""
from __future__ import annotations

import inspect
import os
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any, Dict, Optional, Sequence

EXPECTED_SGLANG_VERSION = "0.5.5.post3"
_VIDEO_PATCH_MARKER = "PROACTVL_VIDEO_FRAMES_PATCH"
_ROPE_PATCH_MARKER = "_PROACTVL_ORIG_GET_ROPE_INDEX"
_ENGINE: Optional["SglangVideoClient"] = None


def _marker(frames: Any, metadata: dict) -> dict:
    """Wrap pre-decoded frames the way the patched sglang qwen_vl processor
    expects (the same format the RL rollout server sends)."""
    f = frames.detach().cpu() if hasattr(frames, "detach") else frames
    return {
        "__proactvl_video_frames__": f,
        "video_metadata": dict(metadata),
    }


def verify_sglang_runtime(
    package_root: Optional[str | Path] = None,
    installed_version: Optional[str] = None,
) -> Path:
    """Raise unless the pinned SGLang version and both Proact-VL2 patches are
    installed; return the SGLang package root.

    ``package_root``/``installed_version`` default to the active environment.
    """
    import sglang as sgl

    if installed_version is None:
        try:
            installed_version = version("sglang")
        except PackageNotFoundError as exc:
            raise RuntimeError("sglang package metadata is missing") from exc
    if installed_version != EXPECTED_SGLANG_VERSION:
        raise RuntimeError(
            f"sglang=={EXPECTED_SGLANG_VERSION} is required, got "
            f"{installed_version}"
        )

    generate_params = inspect.signature(sgl.Engine.generate).parameters
    required_params = {"prompt", "sampling_params", "video_data"}
    missing_params = required_params - set(generate_params)
    if missing_params:
        raise RuntimeError(
            "sglang Engine.generate lacks required batch parameters: "
            + ", ".join(sorted(missing_params))
        )

    root = Path(package_root) if package_root else Path(sgl.__file__).resolve().parent
    qwen_path = root / "srt" / "multimodal" / "processors" / "qwen_vl.py"
    if not qwen_path.is_file():
        raise RuntimeError(f"sglang Qwen-VL processor not found: {qwen_path}")
    if _VIDEO_PATCH_MARKER not in qwen_path.read_text(encoding="utf-8"):
        raise RuntimeError(f"ProactVL video-frames patch missing from {qwen_path}")

    rope_path = root / "srt" / "layers" / "rotary_embedding.py"
    if not rope_path.is_file():
        raise RuntimeError(f"sglang rotary embedding module not found: {rope_path}")
    if _ROPE_PATCH_MARKER not in rope_path.read_text(encoding="utf-8"):
        raise RuntimeError(f"ProactVL Qwen-VL rope patch missing from {rope_path}")
    return root


def hf_gen_kwargs_to_sglang(
    *,
    max_new_tokens: int,
    do_sample: bool = False,
    temperature: float = 1.0,
    top_k: int = 0,
    repetition_penalty: float = 1.0,
    sampling_seed: Optional[int] = None,
) -> Dict[str, Any]:
    """Map HF `model.generate` kwargs to sglang sampling_params, so switching
    engines does not change the sampler."""
    sp: Dict[str, Any] = {
        "max_new_tokens": int(max_new_tokens),
        "repetition_penalty": float(repetition_penalty),
    }
    if do_sample:
        sp["temperature"] = float(temperature)
        if top_k and top_k > 0:
            sp["top_k"] = int(top_k)
    else:
        sp["temperature"] = 0.0
    if sampling_seed is not None:
        sp["sampling_seed"] = int(sampling_seed)
    return sp


class SglangVideoClient:
    """Offline ``sglang.Engine`` that takes pre-decoded video frames."""

    def __init__(self, model_path: str):
        import sglang as sgl

        verify_sglang_runtime()
        # PROACTVL_SGLANG_MEM_FRACTION overrides the share of GPU memory
        # sglang reserves for weights + KV cache (default 0.8).
        mem_fraction = float(os.environ.get("PROACTVL_SGLANG_MEM_FRACTION", "0.8"))
        if not 0.0 < mem_fraction < 1.0:
            raise ValueError(
                f"PROACTVL_SGLANG_MEM_FRACTION must be in (0, 1), got {mem_fraction}"
            )
        self.engine = sgl.Engine(
            model_path=model_path,
            mem_fraction_static=mem_fraction,
            tp_size=1,
            dtype="bfloat16",
            trust_remote_code=True,
        )

    @staticmethod
    def _video_items(
        videos: Optional[Sequence[Any]],
        video_metadata: Sequence[dict],
    ) -> Optional[list[dict]]:
        if not videos:
            return None
        if len(video_metadata) != len(videos):
            raise ValueError(
                "video_metadata must have one entry per video turn: "
                f"{len(video_metadata)} != {len(videos)}"
            )
        return [
            _marker(frames, metadata)
            for frames, metadata in zip(videos, video_metadata)
        ]

    def generate_batch(
        self,
        prompts: Sequence[str],
        videos: Sequence[Optional[Sequence[Any]]],
        sampling_params: Sequence[Dict[str, Any]],
        *,
        video_metadata: Sequence[Optional[Sequence[dict]]],
    ) -> list[str]:
        """Generate one current-second response for each independent record.

        ``videos[i]`` holds the per-turn frame tensors of request ``i`` and
        ``video_metadata[i]`` their frame metadata (``prepare_video_turns``).
        """
        prompts = list(prompts)
        videos = list(videos)
        sampling_params = [dict(params) for params in sampling_params]
        metadata_batch = list(video_metadata)
        n_requests = len(prompts)
        if n_requests == 0:
            return []
        if not (len(videos) == len(sampling_params) == len(metadata_batch)
                == n_requests):
            raise ValueError(
                "prompts, videos, sampling_params, and video_metadata must have "
                f"equal lengths: {n_requests}, {len(videos)}, "
                f"{len(sampling_params)}, {len(metadata_batch)}"
            )

        video_data = [
            self._video_items(request_videos, request_metadata)
            for request_videos, request_metadata in zip(videos, metadata_batch)
        ]
        outputs = self.engine.generate(
            prompt=prompts,
            video_data=video_data,
            sampling_params=sampling_params,
        )
        if isinstance(outputs, dict):
            outputs = [outputs]
        if not isinstance(outputs, list) or len(outputs) != n_requests:
            actual = len(outputs) if isinstance(outputs, list) else type(outputs).__name__
            raise RuntimeError(
                f"sglang returned {actual} outputs for {n_requests} requests"
            )
        return [
            output.get("text", "") if isinstance(output, dict) else str(output)
            for output in outputs
        ]


def get_client(model_path: Optional[str] = None) -> SglangVideoClient:
    """Process-wide singleton (one sglang Engine per process). First call must
    pass `model_path`; later calls reuse the loaded Engine."""
    global _ENGINE
    if _ENGINE is None:
        if not model_path:
            raise ValueError("first get_client() call must pass model_path")
        _ENGINE = SglangVideoClient(model_path)
    return _ENGINE
