"""Mmap-backed frame cache read by the RL rollout, the RL reward, and streaming eval.

``data_pipeline.rl.build_video_frame_cache`` decodes every needed video second
into ``FRAMES_PER_SECOND`` frames, stores them per video as a uint8 ``.npy``
array, and writes a ``manifest.json`` with the preprocessing ``spec``, the
assets and the episodes. Readers locate the manifest through
``PROACTVL_FRAME_CACHE_MANIFEST``.
"""
from __future__ import annotations

import hashlib
import json
import os
import tempfile
from collections import OrderedDict
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import torch

from proactvl.utils.constants import MIN_PIXELS

CACHE_CONTRACT = "proactvl_video_frame_cache"
CACHE_MARKER_KEY = "proactvl_frame_cache"
CACHE_MANIFEST_ENV = "PROACTVL_FRAME_CACHE_MANIFEST"
CACHE_REQUIRED_ENV = "PROACTVL_FRAME_CACHE_REQUIRED"

DEFAULT_IMAGE_PATCH_SIZE = 16
# Frames per second of video, fixed by the model's 2 fps input.
FRAMES_PER_SECOND = 2
DEFAULT_MIN_PIXELS = MIN_PIXELS
# The RL rollout settings. ``max_seconds`` caps the cached seconds of each
# episode from video_begin (2 frames each). Streaming eval uses the same pixel
# budget but up to 60 seconds (proactvl.eval.streaming_inference.
# EVAL_CACHE_MAX_SECONDS; both overridable with PROACTVL_VIDEO_MAX_PIXELS /
# PROACTVL_VIDEO_MAX_SECONDS).
DEFAULT_MAX_PIXELS = 196 * 28 * 28
DEFAULT_MAX_SECONDS = 50


class FrameCacheError(RuntimeError):
    """Raised when a required frame cache is missing, stale, or incomplete."""


def cache_spec(
    *,
    image_patch_size: int = DEFAULT_IMAGE_PATCH_SIZE,
    min_pixels: int = DEFAULT_MIN_PIXELS,
    max_pixels: int = DEFAULT_MAX_PIXELS,
    max_seconds: int = DEFAULT_MAX_SECONDS,
) -> dict[str, Any]:
    """Preprocessing spec stored in the manifest; readers require an exact match."""
    return {
        "qwen_vl_utils_version": "0.0.14",
        "image_patch_size": int(image_patch_size),
        "nframes_per_sec": FRAMES_PER_SECOND,
        "min_pixels": int(min_pixels),
        "max_pixels": int(max_pixels),
        "max_seconds": int(max_seconds),
        "storage_dtype": "uint8",
        "frame_layout": "seconds,frames,channels,height,width",
    }


def frame_cache_required() -> bool:
    """Whether ``PROACTVL_FRAME_CACHE_REQUIRED`` is set to a true value."""
    return os.environ.get(CACHE_REQUIRED_ENV, "0").strip().lower() in {
        "1", "true", "yes", "on",
    }


def configured_manifest_path(required: bool | None = None) -> Path | None:
    """Manifest path from ``PROACTVL_FRAME_CACHE_MANIFEST``, or None when unset or
    missing; raises instead when the cache is required."""
    value = os.environ.get(CACHE_MANIFEST_ENV, "").strip()
    must_exist = frame_cache_required() if required is None else required
    if not value:
        if must_exist:
            raise FrameCacheError(
                f"{CACHE_MANIFEST_ENV} is required when {CACHE_REQUIRED_ENV}=1"
            )
        return None
    path = Path(value).expanduser()
    if not path.is_file():
        if must_exist:
            raise FrameCacheError(f"frame-cache manifest does not exist: {path}")
        return None
    return path


def normalize_video_path(path: str | os.PathLike[str]) -> str:
    value = os.fspath(path)
    if value.startswith("file://"):
        value = value[7:]
    return os.path.realpath(os.path.abspath(os.path.expanduser(value)))


def episode_digest(episodes: Iterable[dict[str, Any]]) -> str:
    canonical = [
        {
            "question_id": str(item["question_id"]),
            "video_path": str(item["video_path"]),
            "video_begin": float(item["video_begin"]),
            "video_end": float(item["video_end"]),
        }
        for item in episodes
    ]
    canonical.sort(key=lambda item: item["question_id"])
    payload = json.dumps(
        canonical, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def asset_id_for_path(path: str | os.PathLike[str]) -> str:
    return hashlib.sha256(normalize_video_path(path).encode("utf-8")).hexdigest()[:24]


def atomic_write_json(path: str | Path, payload: Any) -> None:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary: str | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=destination.parent,
            prefix=f".{destination.name}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            temporary = handle.name
            json.dump(payload, handle, indent=2, sort_keys=True)
            handle.write("\n")
        os.replace(temporary, destination)
        temporary = None
    finally:
        if temporary is not None:
            Path(temporary).unlink(missing_ok=True)


def load_manifest(
    path: str | Path,
    *,
    expected_spec: dict[str, Any] | None = None,
    verify_assets: bool = True,
) -> dict[str, Any]:
    manifest_path = Path(path)
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise FrameCacheError(f"cannot read frame-cache manifest {manifest_path}: {exc}") from exc
    if manifest.get("contract") != CACHE_CONTRACT:
        raise FrameCacheError(
            f"unsupported frame-cache contract in {manifest_path}: "
            f"{manifest.get('contract')!r}"
        )
    if expected_spec is not None and manifest.get("spec") != expected_spec:
        raise FrameCacheError(
            f"frame-cache preprocessing spec mismatch in {manifest_path}: "
            f"expected={expected_spec!r}, actual={manifest.get('spec')!r}"
        )
    assets = manifest.get("assets")
    episodes = manifest.get("episodes")
    if not isinstance(assets, dict) or not isinstance(episodes, dict):
        raise FrameCacheError(f"frame-cache manifest lacks assets/episodes maps: {manifest_path}")
    if verify_assets:
        root = manifest_path.parent
        for key, asset in assets.items():
            _validate_asset_record(root, key, asset)
    return manifest


def _validate_asset_record(root: Path, key: str, asset: Any) -> None:
    if not isinstance(asset, dict):
        raise FrameCacheError(f"invalid frame-cache asset record {key!r}")
    seconds = asset.get("seconds")
    indices = asset.get("frames_indices")
    clip_counts = asset.get("clip_num_frames")
    shape = asset.get("shape")
    if not (
        isinstance(seconds, list)
        and isinstance(indices, list)
        and isinstance(clip_counts, list)
        and len(seconds) == len(indices) == len(clip_counts)
    ):
        raise FrameCacheError(f"frame-cache asset {key!r} has inconsistent metadata lengths")
    if seconds != sorted(set(seconds)):
        raise FrameCacheError(f"frame-cache asset {key!r} seconds are not sorted and unique")
    if not (
        isinstance(shape, list)
        and len(shape) == 5
        and shape[0] == len(seconds)
        and shape[1] == FRAMES_PER_SECOND
        and shape[2] == 3
    ):
        raise FrameCacheError(f"frame-cache asset {key!r} has invalid shape {shape!r}")
    if asset.get("dtype") != "uint8":
        raise FrameCacheError(f"frame-cache asset {key!r} must use uint8 storage")
    frames_path = root / str(asset.get("frames_file", ""))
    if not frames_path.is_file():
        raise FrameCacheError(f"frame-cache asset file is missing: {frames_path}")
    try:
        array = np.load(frames_path, mmap_mode="r", allow_pickle=False)
    except (OSError, ValueError) as exc:
        raise FrameCacheError(f"cannot open frame-cache asset {frames_path}: {exc}") from exc
    if list(array.shape) != shape or str(array.dtype) != "uint8":
        raise FrameCacheError(
            f"frame-cache asset {key!r} shape/dtype mismatch: "
            f"manifest={shape}/uint8, actual={list(array.shape)}/{array.dtype}"
        )


def make_cache_marker(video_path: str, absolute_second: int) -> dict[str, Any]:
    return {
        "type": "video",
        CACHE_MARKER_KEY: {
            "video_path": normalize_video_path(video_path),
            "absolute_second": int(absolute_second),
        },
    }


def iter_cache_markers(messages: list[dict[str, Any]]) -> Iterable[dict[str, Any]]:
    for message in messages:
        content = message.get("content")
        if not isinstance(content, list):
            continue
        for part in content:
            if isinstance(part, dict) and CACHE_MARKER_KEY in part:
                marker = part[CACHE_MARKER_KEY]
                if not isinstance(marker, dict):
                    raise FrameCacheError(f"invalid {CACHE_MARKER_KEY} marker: {marker!r}")
                yield marker


class FrameCacheReader:
    """Read the two frames of one video second from the cache's numpy memmaps."""

    def __init__(
        self,
        manifest_path: str | Path,
        *,
        expected_spec: dict[str, Any] | None = None,
        max_open_assets: int = 8,
        verify_assets: bool = False,
    ) -> None:
        self.manifest_path = Path(manifest_path)
        self.root = self.manifest_path.parent
        self.manifest = load_manifest(
            self.manifest_path,
            expected_spec=expected_spec,
            verify_assets=verify_assets,
        )
        self.max_open_assets = max(1, int(max_open_assets))
        self._arrays: OrderedDict[str, np.ndarray] = OrderedDict()
        self._rows: dict[str, dict[int, int]] = {}
        self._assets_by_path: dict[str, tuple[str, dict[str, Any]]] = {}
        for key, asset in self.manifest["assets"].items():
            for value in (asset.get("video_path"), asset.get("resolved_video_path")):
                if value:
                    self._assets_by_path[normalize_video_path(value)] = (key, asset)

    @property
    def spec(self) -> dict[str, Any]:
        return dict(self.manifest["spec"])

    def validate_episode_ids(self, question_ids: Iterable[str]) -> None:
        expected = {str(value) for value in question_ids}
        available = set(self.manifest["episodes"])
        missing = sorted(expected - available)
        if missing:
            raise FrameCacheError(
                f"frame cache misses {len(missing)} episode ids; examples={missing[:10]}"
            )

    def _asset_for_path(self, video_path: str) -> tuple[str, dict[str, Any]]:
        normalized = normalize_video_path(video_path)
        try:
            return self._assets_by_path[normalized]
        except KeyError as exc:
            raise FrameCacheError(f"video is not present in frame cache: {normalized}") from exc

    def _array(self, key: str, asset: dict[str, Any]) -> np.ndarray:
        array = self._arrays.pop(key, None)
        if array is None:
            path = self.root / asset["frames_file"]
            try:
                array = np.load(path, mmap_mode="r", allow_pickle=False)
            except (OSError, ValueError) as exc:
                raise FrameCacheError(f"cannot mmap frame-cache asset {path}: {exc}") from exc
            if list(array.shape) != asset["shape"] or str(array.dtype) != asset["dtype"]:
                raise FrameCacheError(
                    f"frame-cache asset shape/dtype mismatch for {path}: "
                    f"manifest={asset['shape']}/{asset['dtype']}, "
                    f"actual={list(array.shape)}/{array.dtype}"
                )
        self._arrays[key] = array
        while len(self._arrays) > self.max_open_assets:
            self._arrays.popitem(last=False)
        return array

    def load_second(
        self,
        video_path: str,
        absolute_second: int,
    ) -> tuple[torch.Tensor, dict[str, Any]]:
        key, asset = self._asset_for_path(video_path)
        rows = self._rows.get(key)
        if rows is None:
            rows = {int(second): row for row, second in enumerate(asset["seconds"])}
            self._rows[key] = rows
        second = int(absolute_second)
        try:
            row = rows[second]
        except KeyError as exc:
            raise FrameCacheError(
                f"frame cache has no second {second} for {normalize_video_path(video_path)}"
            ) from exc
        array = self._array(key, asset)
        frames = torch.from_numpy(np.array(array[row], copy=True)).to(torch.float32)
        frame_indices = [int(value) for value in asset["frames_indices"][row]]
        if len(frame_indices) != FRAMES_PER_SECOND:
            raise FrameCacheError(
                f"cached second {second} has invalid frame indices: {frame_indices!r}"
            )
        metadata = {
            "fps": float(asset["fps"]),
            "frames_indices": frame_indices,
            "total_num_frames": int(asset["clip_num_frames"][row]),
            "video_backend": "proactvl_frame_cache",
        }
        return frames, metadata

    def load_marker(self, marker: dict[str, Any]) -> tuple[torch.Tensor, dict[str, Any]]:
        if CACHE_MARKER_KEY in marker:
            marker = marker[CACHE_MARKER_KEY]
        try:
            video_path = marker["video_path"]
            absolute_second = int(marker["absolute_second"])
        except (KeyError, TypeError, ValueError) as exc:
            raise FrameCacheError(f"invalid frame-cache marker: {marker!r}") from exc
        return self.load_second(video_path, absolute_second)


_READERS: dict[str, FrameCacheReader] = {}


def get_frame_cache_reader(*, required: bool | None = None) -> FrameCacheReader | None:
    """Process-wide reader for the configured manifest, or None without one."""
    manifest_path = configured_manifest_path(required=required)
    if manifest_path is None:
        return None
    key = normalize_video_path(manifest_path)
    reader = _READERS.get(key)
    if reader is None:
        reader = FrameCacheReader(manifest_path)
        _READERS[key] = reader
    return reader
