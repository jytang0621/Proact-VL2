"""Build the pre-decoded video frame cache read by GRPO rollouts and offline eval.

Input is either the RL provider episode index (``--episode-index``) or an
SFT-schema eval JSONL (``--eval-jsonl``). For every second of every episode
(the first ``--max-seconds`` seconds from ``video_begin``), two
frames are sampled at the second's endpoints as qwen-vl-utils does, holding
the last frame at the end of the video, and resized with ``smart_resize``.
One uint8 ``.npy`` array per video (``assets/<asset_id>.npy`` plus a JSON
sidecar) covers the union of requested seconds; ``manifest.json`` indexes
episodes and assets. Up-to-date assets and manifests are reused unless
``--force``.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import numpy as np

from data_pipeline.common.files import iter_jsonl
from data_pipeline.common.numbers import finite_float
from proactvl.data.video_frame_cache import (
    CACHE_CONTRACT,
    DEFAULT_IMAGE_PATCH_SIZE,
    DEFAULT_MAX_SECONDS,
    DEFAULT_MAX_PIXELS,
    DEFAULT_MIN_PIXELS,
    FRAMES_PER_SECOND,
    FrameCacheError,
    asset_id_for_path,
    atomic_write_json,
    cache_spec,
    episode_digest,
    load_manifest,
    normalize_video_path,
)


@dataclass(frozen=True)
class CacheRequest:
    video_path: str
    seconds: tuple[int, ...]

    @property
    def asset_id(self) -> str:
        return asset_id_for_path(self.video_path)

    @property
    def digest(self) -> str:
        payload = json.dumps(
            {"video_path": self.video_path, "seconds": self.seconds},
            separators=(",", ":"),
            sort_keys=True,
        ).encode("utf-8")
        return hashlib.sha256(payload).hexdigest()


def collect_episode_index(path: str | Path) -> list[dict[str, Any]]:
    """Load ``question_id``/``video_path``/``video_begin``/``video_end`` from a provider index."""
    index_path = Path(path)
    try:
        payload = json.loads(index_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise FrameCacheError(f"cannot read provider episode index {index_path}: {exc}") from exc
    if not isinstance(payload, dict):
        raise FrameCacheError(f"provider episode index must be an object: {index_path}")
    episodes = []
    for question_id, entry in sorted(payload.items()):
        if not isinstance(entry, dict):
            raise FrameCacheError(f"invalid provider episode {question_id!r}")
        try:
            episodes.append({
                "question_id": str(question_id),
                "video_path": str(entry["video_path"]),
                "video_begin": float(entry["video_begin"]),
                "video_end": float(entry["video_end"]),
            })
        except (KeyError, TypeError, ValueError) as exc:
            raise FrameCacheError(
                f"invalid provider episode {question_id!r}: {entry!r}"
            ) from exc
    return episodes


def _eval_integer(value: Any, *, field: str, line_number: int) -> int:
    number = None if isinstance(value, bool) else finite_float(value)
    if number is None or not number.is_integer():
        raise FrameCacheError(
            f"eval JSONL line {line_number} field {field} must be an integer"
        )
    return int(number)


def collect_eval_jsonl(path: str | Path) -> list[dict[str, Any]]:
    """Load the episodes of an eval JSONL.

    Besides ``common.files.iter_jsonl``'s checks, an empty file, a blank line,
    a missing or duplicate ``question_id``, a blank ``video_path``, or a
    non-integer or empty interval raises ``FrameCacheError``.
    """
    jsonl_path = Path(path)
    try:
        records = list(iter_jsonl(jsonl_path, skip_blank_lines=False))
    except (OSError, ValueError) as exc:
        raise FrameCacheError(f"cannot read eval JSONL {jsonl_path}: {exc}") from exc
    if not records:
        raise FrameCacheError(f"eval JSONL is empty: {jsonl_path}")

    episodes: list[dict[str, Any]] = []
    seen_question_ids: set[str] = set()
    for line_number, record in enumerate(records, start=1):
        question_id = record.get("question_id")
        video_path = record.get("video_path")
        if not isinstance(question_id, str) or not question_id.strip():
            raise FrameCacheError(
                f"eval JSONL line {line_number} has no nonblank question_id"
            )
        question_id = question_id.strip()
        if question_id in seen_question_ids:
            raise FrameCacheError(f"duplicate eval question_id {question_id!r}")
        if not isinstance(video_path, str) or not video_path.strip():
            raise FrameCacheError(
                f"eval JSONL line {line_number} has no nonblank video_path"
            )
        begin = _eval_integer(
            record.get("video_begin"), field="video_begin", line_number=line_number
        )
        end = _eval_integer(
            record.get("video_end"), field="video_end", line_number=line_number
        )
        if end <= begin:
            raise FrameCacheError(
                f"eval JSONL line {line_number} has invalid interval [{begin}, {end})"
            )

        seen_question_ids.add(question_id)
        episode = {
            "question_id": question_id,
            "video_path": video_path.strip(),
            "video_begin": begin,
            "video_end": end,
        }
        episodes.append(episode)
    return episodes


def build_requests(
    episodes: Iterable[dict[str, Any]],
    *,
    data_root: str | Path,
    max_seconds: int,
) -> tuple[list[CacheRequest], dict[str, dict[str, Any]]]:
    """Return one request per video (sorted seconds) and the per-episode manifest entries."""
    root = Path(data_root)
    seconds_by_path: dict[str, set[int]] = {}
    episode_records: dict[str, dict[str, Any]] = {}
    for episode in episodes:
        raw_path = str(episode["video_path"])
        resolved = Path(raw_path)
        if not resolved.is_absolute():
            resolved = root / resolved
        video_path = normalize_video_path(resolved)
        begin = int(float(episode["video_begin"]))
        end = int(float(episode["video_end"]))
        capped_end = min(end, begin + int(max_seconds))
        seconds = list(range(begin, max(begin, capped_end)))
        seconds_by_path.setdefault(video_path, set()).update(seconds)
        episode_records[str(episode["question_id"])] = {
            "video_path": raw_path,
            "resolved_video_path": video_path,
            "video_begin": float(episode["video_begin"]),
            "video_end": float(episode["video_end"]),
            "cached_begin": begin,
            "cached_end": capped_end,
            "asset_id": asset_id_for_path(video_path),
        }
    requests = [
        CacheRequest(path, tuple(sorted(seconds)))
        for path, seconds in sorted(seconds_by_path.items())
    ]
    return requests, episode_records


def qwen_second_indices(
    *,
    second: int,
    total_frames: int,
    fps: float,
) -> tuple[list[int], int]:
    """Match Qwen's endpoint sampling, holding the final frame at stream end."""
    if fps <= 0 or total_frames <= 0:
        raise FrameCacheError(f"invalid video geometry: frames={total_frames}, fps={fps}")
    duration = total_frames / fps
    start_time = max(0.0, min(float(second), duration))
    end_time = max(0.0, min(float(second + 1), duration))
    start = math.ceil(start_time * fps)
    end = min(math.floor(end_time * fps), total_frames - 1)
    if start >= end:
        if float(second) <= duration and end_time == duration:
            final_frame = total_frames - 1
            return [final_frame, final_frame], 1
        raise FrameCacheError(
            f"cannot sample second {second}: frame range {start}..{end}, "
            f"video={total_frames} frames @ {fps:.6f} fps"
        )
    return [start, end], end - start + 1


def _smart_size(height: int, width: int, spec: dict[str, Any]) -> tuple[int, int]:
    try:
        from qwen_vl_utils.vision_process import smart_resize
    except ImportError as exc:
        raise FrameCacheError("qwen-vl-utils is required to build the frame cache") from exc
    factor = int(spec["image_patch_size"]) * 2
    resized_height, resized_width = smart_resize(
        height,
        width,
        factor=factor,
        min_pixels=int(spec["min_pixels"]),
        max_pixels=int(spec["max_pixels"]),
    )
    return int(resized_height), int(resized_width)


def _resize_uint8(video, size: tuple[int, int]):
    import torch
    from torchvision.transforms import InterpolationMode
    from torchvision.transforms import functional as tvf

    tensor = torch.as_tensor(video)
    resized = tvf.resize(
        tensor,
        list(size),
        interpolation=InterpolationMode.BICUBIC,
        antialias=True,
    )
    if resized.dtype != torch.uint8:
        resized = resized.round().clamp_(0, 255).to(torch.uint8)
    return resized.cpu().numpy()


def _decode_with_decord(
    request: CacheRequest,
    output_path: Path,
    spec: dict[str, Any],
    batch_seconds: int,
) -> dict[str, Any]:
    import decord
    from numpy.lib.format import open_memmap

    reader = decord.VideoReader(request.video_path, num_threads=1)
    total_source_frames = len(reader)
    fps = float(reader.get_avg_fps())
    all_indices: list[list[int]] = []
    clip_counts: list[int] = []
    for second in request.seconds:
        indices, clip_count = qwen_second_indices(
            second=second, total_frames=total_source_frames, fps=fps
        )
        all_indices.append(indices)
        clip_counts.append(clip_count)

    probe = reader.get_batch(all_indices[0]).asnumpy()
    height, width = _smart_size(int(probe.shape[1]), int(probe.shape[2]), spec)
    shape = (len(request.seconds), FRAMES_PER_SECOND, 3, height, width)
    frames = open_memmap(output_path, mode="w+", dtype=np.uint8, shape=shape)
    for start in range(0, len(request.seconds), max(1, int(batch_seconds))):
        stop = min(len(request.seconds), start + max(1, int(batch_seconds)))
        flat_indices = [index for pair in all_indices[start:stop] for index in pair]
        batch = reader.get_batch(flat_indices).asnumpy()
        batch = np.transpose(batch, (0, 3, 1, 2))
        resized = _resize_uint8(batch, (height, width))
        frames[start:stop] = resized.reshape(stop - start, FRAMES_PER_SECOND, 3, height, width)
        frames.flush()
    del frames
    return {
        "fps": fps,
        "source_total_num_frames": int(total_source_frames),
        "frames_indices": all_indices,
        "clip_num_frames": clip_counts,
        "shape": list(shape),
        "video_backend": "decord",
    }


def _decode_with_qwen_fallback(
    request: CacheRequest,
    output_path: Path,
    spec: dict[str, Any],
) -> dict[str, Any]:
    import torch
    from numpy.lib.format import open_memmap
    from qwen_vl_utils import fetch_video

    frames = None
    all_indices: list[list[int]] = []
    clip_counts: list[int] = []
    fps: float | None = None
    source_total_frames = 0
    backend = "torchvision"
    shape: tuple[int, ...] | None = None
    for row, second in enumerate(request.seconds):
        element = {
            "type": "video",
            "video": request.video_path,
            "video_start": second,
            "video_end": second + 1,
            "nframes": FRAMES_PER_SECOND,
            "min_pixels": int(spec["min_pixels"]),
            "max_pixels": int(spec["max_pixels"]),
        }
        video, metadata = fetch_video(
            element,
            image_patch_size=int(spec["image_patch_size"]),
            return_video_metadata=True,
        )
        video = torch.as_tensor(video)
        if video.shape[0] != FRAMES_PER_SECOND:
            raise FrameCacheError(
                f"qwen fallback returned {video.shape[0]} frames for {request.video_path} "
                f"second {second}"
            )
        if frames is None:
            shape = (len(request.seconds), *map(int, video.shape))
            frames = open_memmap(output_path, mode="w+", dtype=np.uint8, shape=shape)
        elif tuple(video.shape) != tuple(shape[1:]):
            raise FrameCacheError(
                f"resized shape changed within {request.video_path}: "
                f"expected={shape[1:]}, actual={tuple(video.shape)}"
            )
        frames[row] = video.round().clamp(0, 255).to(torch.uint8).cpu().numpy()
        frames.flush()
        current_fps = float(metadata["fps"])
        if fps is not None and abs(fps - current_fps) > 1e-6:
            raise FrameCacheError(f"video FPS changed within {request.video_path}")
        fps = current_fps
        all_indices.append([int(value) for value in metadata["frames_indices"]])
        clip_counts.append(int(metadata["total_num_frames"]))
        source_total_frames = max(source_total_frames, max(all_indices[-1]) + 1)
        backend = str(metadata.get("video_backend", backend))
    if frames is None or shape is None or fps is None:
        raise FrameCacheError(f"no frames requested for {request.video_path}")
    del frames
    return {
        "fps": fps,
        "source_total_num_frames": source_total_frames,
        "frames_indices": all_indices,
        "clip_num_frames": clip_counts,
        "shape": list(shape),
        "video_backend": backend,
    }


def _asset_paths(root: Path, asset_id: str) -> tuple[Path, Path]:
    return root / "assets" / f"{asset_id}.npy", root / "assets" / f"{asset_id}.json"


def _load_reusable_asset(
    frames_path: Path,
    sidecar_path: Path,
    *,
    request: CacheRequest,
    spec: dict[str, Any],
) -> dict[str, Any] | None:
    if not frames_path.is_file() or not sidecar_path.is_file():
        return None
    try:
        sidecar = json.loads(sidecar_path.read_text(encoding="utf-8"))
        if sidecar.get("request_digest") != request.digest or sidecar.get("spec") != spec:
            return None
        array = np.load(frames_path, mmap_mode="r", allow_pickle=False)
        if list(array.shape) != sidecar["shape"] or str(array.dtype) != "uint8":
            return None
    except (OSError, ValueError, KeyError, json.JSONDecodeError):
        return None
    return sidecar


def build_one_asset(
    request: CacheRequest,
    *,
    output_root: Path,
    spec: dict[str, Any],
    batch_seconds: int,
    force: bool = False,
) -> tuple[str, dict[str, Any], bool]:
    frames_path, sidecar_path = _asset_paths(output_root, request.asset_id)
    frames_path.parent.mkdir(parents=True, exist_ok=True)
    if not force:
        reusable = _load_reusable_asset(
            frames_path, sidecar_path, request=request, spec=spec
        )
        if reusable is not None:
            return request.asset_id, reusable, True

    fd, temporary_name = tempfile.mkstemp(
        dir=frames_path.parent,
        prefix=f".{request.asset_id}.",
        suffix=".npy",
    )
    os.close(fd)
    temporary_path = Path(temporary_name)
    temporary_path.unlink(missing_ok=True)
    try:
        try:
            decoded = _decode_with_decord(
                request, temporary_path, spec, batch_seconds
            )
        except Exception as decord_exc:  # noqa: BLE001
            temporary_path.unlink(missing_ok=True)
            print(
                f"[frame-cache] decord failed for {request.video_path}: "
                f"{type(decord_exc).__name__}: {decord_exc}; using qwen fallback",
                file=sys.stderr,
            )
            decoded = _decode_with_qwen_fallback(request, temporary_path, spec)
        sidecar = {
            "request_digest": request.digest,
            "spec": spec,
            "video_path": request.video_path,
            "seconds": list(request.seconds),
            "dtype": "uint8",
            "frames_file": str(frames_path.relative_to(output_root)),
            **decoded,
        }
        os.replace(temporary_path, frames_path)
        atomic_write_json(sidecar_path, sidecar)
        return request.asset_id, sidecar, False
    finally:
        temporary_path.unlink(missing_ok=True)


def expected_manifest(
    *,
    episodes: list[dict[str, Any]],
    episode_records: dict[str, dict[str, Any]],
    assets: dict[str, dict[str, Any]],
    spec: dict[str, Any],
    source_files: Iterable[str | Path],
) -> dict[str, Any]:
    return {
        "contract": CACHE_CONTRACT,
        "spec": spec,
        "episode_digest": episode_digest(episodes),
        "question_ids": sorted(episode_records),
        "source_files": [normalize_video_path(path) for path in source_files],
        "episodes": episode_records,
        "assets": assets,
    }


def manifest_is_current(
    manifest_path: Path,
    *,
    episodes: list[dict[str, Any]],
    episode_records: dict[str, dict[str, Any]],
    requests: list[CacheRequest],
    spec: dict[str, Any],
) -> bool:
    if not manifest_path.is_file():
        return False
    try:
        manifest = load_manifest(manifest_path, expected_spec=spec, verify_assets=False)
    except FrameCacheError:
        return False
    expected_assets = {request.asset_id: request.digest for request in requests}
    actual_assets = {
        key: asset.get("request_digest")
        for key, asset in manifest.get("assets", {}).items()
    }
    return (
        manifest.get("episode_digest") == episode_digest(episodes)
        and manifest.get("question_ids") == sorted(episode_records)
        and set(manifest.get("episodes", {})) == set(episode_records)
        and actual_assets == expected_assets
    )


def ensure_cache(
    *,
    episode_index: str | Path | None = None,
    eval_jsonl: str | Path | None = None,
    output_root: str | Path,
    data_root: str | Path,
    workers: int = 4,
    batch_seconds: int = 16,
    force: bool = False,
    dry_run: bool = False,
    spec: dict[str, Any] | None = None,
) -> dict[str, Any] | None:
    if (episode_index is None) == (eval_jsonl is None):
        raise FrameCacheError("provide exactly one of episode_index or eval_jsonl")
    if episode_index is not None:
        source_paths = [Path(episode_index)]
        episodes = collect_episode_index(episode_index)
    else:
        source_paths = [Path(eval_jsonl)]
        episodes = collect_eval_jsonl(eval_jsonl)
    effective_spec = dict(spec or cache_spec())
    requests, episode_records = build_requests(
        episodes,
        data_root=data_root,
        max_seconds=int(effective_spec["max_seconds"]),
    )
    root = Path(output_root)
    manifest_path = root / "manifest.json"
    unique_seconds = sum(len(request.seconds) for request in requests)
    estimated_bytes = (
        unique_seconds
        * FRAMES_PER_SECOND
        * int(effective_spec["max_pixels"])
        * 3
    )
    print(
        f"[frame-cache] episodes={len(episodes)} videos={len(requests)} "
        f"unique_seconds={unique_seconds} upper_bound_gb={estimated_bytes / 1e9:.2f} "
        f"root={root}"
    )
    if dry_run:
        return None
    if not force and manifest_is_current(
        manifest_path,
        episodes=episodes,
        episode_records=episode_records,
        requests=requests,
        spec=effective_spec,
    ):
        print(f"[frame-cache] current; reusing {manifest_path}")
        return load_manifest(manifest_path, expected_spec=effective_spec)

    root.mkdir(parents=True, exist_ok=True)
    assets: dict[str, dict[str, Any]] = {}
    reused = rebuilt = 0
    with ThreadPoolExecutor(max_workers=max(1, int(workers))) as pool:
        futures = {
            pool.submit(
                build_one_asset,
                request,
                output_root=root,
                spec=effective_spec,
                batch_seconds=batch_seconds,
                force=force,
            ): request
            for request in requests
        }
        for completed, future in enumerate(as_completed(futures), start=1):
            request = futures[future]
            try:
                asset_id, asset, was_reused = future.result()
            except Exception as exc:  # noqa: BLE001
                raise FrameCacheError(
                    f"failed to build frame cache for {request.video_path}: {exc}"
                ) from exc
            assets[asset_id] = asset
            reused += int(was_reused)
            rebuilt += int(not was_reused)
            print(
                f"[frame-cache] {completed}/{len(requests)} "
                f"{'reused' if was_reused else 'built'} {request.video_path} "
                f"seconds={len(request.seconds)}"
            )
    manifest = expected_manifest(
        episodes=episodes,
        episode_records=episode_records,
        assets={key: assets[key] for key in sorted(assets)},
        spec=effective_spec,
        source_files=source_paths,
    )
    atomic_write_json(manifest_path, manifest)
    load_manifest(manifest_path, expected_spec=effective_spec, verify_assets=True)
    actual_bytes = sum((root / asset["frames_file"]).stat().st_size for asset in assets.values())
    print(
        f"[frame-cache] published {manifest_path}; reused={reused} rebuilt={rebuilt} "
        f"actual_gb={actual_bytes / 1e9:.2f}"
    )
    return manifest


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--episode-index", type=Path,
                        help="Provider episode index (user_turns_episodes.json) of an RL train run.")
    source.add_argument("--eval-jsonl", type=Path,
                        help="SFT-schema eval JSONL (test_*.jsonl).")
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True,
                        help="Dataset root that relative video paths resolve against.")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--batch-seconds", type=int, default=16)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--image-patch-size", type=int, default=DEFAULT_IMAGE_PATCH_SIZE)
    parser.add_argument("--min-pixels", type=int, default=DEFAULT_MIN_PIXELS)
    parser.add_argument("--max-pixels", type=int, default=DEFAULT_MAX_PIXELS)
    parser.add_argument("--max-seconds", type=int, default=DEFAULT_MAX_SECONDS)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    spec = cache_spec(
        image_patch_size=args.image_patch_size,
        min_pixels=args.min_pixels,
        max_pixels=args.max_pixels,
        max_seconds=args.max_seconds,
    )
    try:
        ensure_cache(
            episode_index=args.episode_index,
            eval_jsonl=args.eval_jsonl,
            output_root=args.output_root,
            data_root=args.data_root,
            workers=args.workers,
            batch_seconds=args.batch_seconds,
            force=args.force,
            dry_run=args.dry_run,
            spec=spec,
        )
    except FrameCacheError as exc:
        print(f"[frame-cache] ERROR: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
