"""Frame sampling for the MM-TrajQ evaluation judge.

Frames are decoded from the video file: decord first, with torchvision
(PyAV) as the fallback for codecs decord cannot open, such as AV1. The RL
reward instead reads the same seconds from its pre-decoded frame cache. Both
use ``mm_trajq_judge`` for second subsampling and PNG encoding. Any decode
failure returns ``[]`` so the judge skips the clip.
"""
from __future__ import annotations

import importlib.util
import sys
import time
from typing import List, Optional, Tuple

from proactvl.metrics.mm_trajq_judge import (
    DEFAULT_FRAME_MAX_SIDE,
    DEFAULT_MAX_FRAMES,
    png_data_url,
    subsample_seconds,
)


def select_frame_seconds(begin: float, end: float,
                         max_frames: int = DEFAULT_MAX_FRAMES) -> List[int]:
    """Every absolute second in ``[begin, end)``, uniformly subsampled to
    ``<= max_frames`` for long clips."""
    return subsample_seconds(list(range(int(begin), int(end))), max_frames)


def sample_frames_b64(video_path: str,
                      seconds_abs: List[int],
                      frame_px: int = DEFAULT_FRAME_MAX_SIDE
                      ) -> List[Tuple[int, str]]:
    """Return ``[(absolute_second, data_url_png_b64), ...]``; ``[]`` on failure.

    ``seconds_abs`` are seconds in the video file's own timeline (they already
    include any clip offset); frames are read at ``sec * fps``. Two-tier decode:
      1. decord (``num_threads=1``, one transient retry) — fast primary.
      2. torchvision.io.read_video (PyAV/libdav1d) — AV1 / codecs decord can't
         open; slower per-frame seek, fallback only.
    """
    if not video_path or not seconds_abs:
        return []
    if importlib.util.find_spec("PIL") is None:
        print("  [mm_trajq] PIL missing; skipping frames", file=sys.stderr, flush=True)
        return []

    def _encode_arr(sec: int, arr) -> Tuple[int, str]:
        return (sec, png_data_url(arr, frame_px))

    decord_err: Optional[Exception] = None
    try:
        import decord  # type: ignore

        def _decord_once() -> List[Tuple[int, str]]:
            vr = decord.VideoReader(video_path, num_threads=1)
            fps = float(vr.get_avg_fps()) or 25.0
            n = len(vr)
            indices = [
                int(max(0, min(n - 1, round(float(sec) * fps))))
                for sec in seconds_abs
            ]
            out: List[Tuple[int, str]] = []
            batch_size = 8
            for start in range(0, len(indices), batch_size):
                batch_indices = indices[start:start + batch_size]
                arrays = vr.get_batch(batch_indices).asnumpy()
                for sec, arr in zip(seconds_abs[start:start + batch_size], arrays):
                    out.append(_encode_arr(sec, arr))
            return out

        try:
            return _decord_once()
        except Exception as e:  # noqa: BLE001
            is_transient = (
                "run_.load()" in str(e)
                or "avcodec_send_packet" in str(e)
                or "Error sending packet" in str(e)
            )
            if is_transient:
                time.sleep(0.1)
                try:
                    return _decord_once()
                except Exception as e2:  # noqa: BLE001
                    decord_err = e2
            else:
                decord_err = e
    except ImportError as e:
        decord_err = e

    try:
        from torchvision.io import read_video  # type: ignore
    except ImportError as e:
        print(f"  [mm_trajq] decord failed ({decord_err}) and torchvision "
              f"fallback unavailable ({e}); cannot decode {video_path}",
              file=sys.stderr, flush=True)
        return []
    try:
        out: List[Tuple[int, str]] = []
        for sec in seconds_abs:
            start = float(sec)
            v, _, _info = read_video(video_path, start_pts=start,
                                     end_pts=start + 0.5, pts_unit="sec")
            if v.shape[0] == 0:
                v, _, _info = read_video(video_path, start_pts=start,
                                         end_pts=start + 1.5, pts_unit="sec")
            if v.shape[0] == 0:
                continue
            out.append(_encode_arr(sec, v[0].numpy()))
        return out
    except Exception as e:  # noqa: BLE001
        print(f"  [mm_trajq] both decoders failed for {video_path} "
              f"(decord={decord_err}, torchvision={e}); skipping",
              file=sys.stderr, flush=True)
        return []
