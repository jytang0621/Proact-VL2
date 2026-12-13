"""RLHFDataset variant that resolves ProactVL pre-decoded video markers."""
from __future__ import annotations

from typing import Any

from verl.utils.dataset.rl_dataset import RLHFDataset

from proactvl.data.video_frame_cache import (
    CACHE_MARKER_KEY,
    FrameCacheError,
    frame_cache_required,
    get_frame_cache_reader,
    iter_cache_markers,
)


def _vision_kinds(messages: list[dict[str, Any]]) -> tuple[bool, bool]:
    has_regular_video = False
    has_image = False
    for message in messages:
        content = message.get("content")
        if not isinstance(content, list):
            continue
        for part in content:
            if not isinstance(part, dict):
                continue
            kind = part.get("type")
            if kind == "video" and CACHE_MARKER_KEY not in part:
                has_regular_video = True
            elif kind in {"image", "image_url"} or "image" in part or "image_url" in part:
                has_image = True
    return has_regular_video, has_image


class CachedVideoRLHFDataset(RLHFDataset):
    """Load video tensors from the durable cache instead of opening MP4 files."""

    @classmethod
    async def process_vision_info(
        cls,
        messages: list[dict[str, Any]],
        image_patch_size,
        config,
    ):
        markers = list(iter_cache_markers(messages))
        regular_video, has_image = _vision_kinds(messages)
        required = frame_cache_required()

        if markers:
            if regular_video or has_image:
                raise FrameCacheError(
                    "cached ProactVL video markers cannot be mixed with ordinary "
                    "video/image content in one rollout turn"
                )
            reader = get_frame_cache_reader(required=True)
            expected_patch_size = int(reader.spec["image_patch_size"])
            if int(image_patch_size) != expected_patch_size:
                raise FrameCacheError(
                    "processor/frame-cache patch-size mismatch: "
                    f"processor={image_patch_size}, cache={expected_patch_size}"
                )
            videos = [reader.load_marker(marker) for marker in markers]
            return None, videos

        if required and regular_video:
            raise FrameCacheError(
                "ordinary MP4 video input reached CachedVideoRLHFDataset while "
                "PROACTVL_FRAME_CACHE_REQUIRED=1"
            )

        from qwen_vl_utils import process_vision_info

        return process_vision_info(
            messages,
            image_patch_size=image_patch_size,
            return_video_metadata=True,
        )
