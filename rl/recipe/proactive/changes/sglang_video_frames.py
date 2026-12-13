#!/usr/bin/env python
"""Patch installed sglang so its Qwen-VL video processor accepts pre-decoded
frames instead of decoding a VideoReader with decord.

The proactive RL rollout is a per-second streaming video task. verl's SGLang
server (async_sglang_server.py) forwards each turn's already sampled and resized
frames as a marker dict
``{"__proactvl_video_frames__": frames[T,C,H,W], "video_metadata": {...}}``;
the streaming evaluator (proactvl/infer/sglang_video_client.py) sends the same
format. Stock sglang's ``preprocess_video`` expects a decord ``VideoReader`` and
would decode the whole clip at a default fps, ignoring the one-second chunk and
re-decoding the video on every turn of a ~50-turn stream. This patch makes
``preprocess_video`` short-circuit on the marker dict and return the given
frames, so the normal ``process_and_combine_mm_data`` -> HF processor path
builds ``pixel_values_videos`` / ``video_grid_thw`` from the same frames verl
used to build ``input_ids`` and that the actor forward re-processes.

The returned metadata carries the ``frames_indices`` / ``fps`` /
``total_num_frames`` of the chunk. In RL these come from the pre-built frame
cache (proactvl/data/video_frame_cache.py), where they were recorded by
``qwen_vl_utils.fetch_video`` when the cache was built. For Qwen3-VL this
matters: its processor renders a per-frame ``<t seconds>`` text marker as
``frames_indices[i] / fps`` (transformers
``processing_qwen3_vl._calculate_timestamps``). Each one-second chunk is
decoded at its absolute start time, so ``frames_indices`` are absolute
source-video frame numbers and the markers increase from turn to turn, as in
the actor forward. Synthesising ``list(range(n))`` per chunk instead would
render the same ``<0.0 seconds>`` marker on every turn; the patch only does
that (with a warning) when the metadata has no usable ``frames_indices``.
Qwen2-VL carries no such text marker (temporal information is in mRoPE), so the
metadata has no effect there.

Written for sglang 0.5.5.post3 (the version pinned by scripts/install_env.sh).
Idempotent: the inserted block is wrapped in BEGIN/END sentinels so re-running
scripts/install_env.sh updates it in place. Optional positional arg: path to a
qwen_vl.py to patch.
"""
import re
import sys

from _sglang_patch import read_source, sglang_file, write_source

_PATCH = '''    # >>> PROACTVL_VIDEO_FRAMES_PATCH >>>
    if isinstance(vr, dict) and "__proactvl_video_frames__" in vr:
        import torch as _torch

        _v = _torch.as_tensor(vr["__proactvl_video_frames__"])
        _m = vr.get("video_metadata", {}) or {}
        _fps = float(_m.get("fps", 2.0))
        _n = int(_v.shape[0])
        _fi = _m.get("frames_indices")
        if not (isinstance(_fi, (list, tuple)) and len(_fi) == _n):
            try:
                _wn = getattr(preprocess_video, "_proactvl_fi_warn", 0)
                if _wn < 8:
                    preprocess_video._proactvl_fi_warn = _wn + 1
                    print(
                        "[proactvl][sglang] WARNING: video_metadata carried no usable "
                        "frames_indices (got %r, n_frames=%d); falling back to "
                        "list(range(n)) -> per-turn <t seconds> markers collapse to "
                        "~0.0s and the rollout diverges from the actor forward and SFT"
                        % (_fi, _n),
                        flush=True,
                    )
            except Exception:
                pass
            _fi = list(range(_n))
        _total = int(_m.get("total_num_frames") or _n)
        return _v, {
            "fps": _fps,
            "duration": (_total / _fps) if _fps else float(_total),
            "total_num_frames": _total,
            "frames_indices": list(_fi),
            "video_backend": _m.get("video_backend", "proactvl_predecoded"),
        }
    # <<< PROACTVL_VIDEO_FRAMES_PATCH <<<
'''


_SENTINEL_RE = re.compile(
    r"[ \t]*# >>> PROACTVL_VIDEO_FRAMES_PATCH >>>.*?"
    r"# <<< PROACTVL_VIDEO_FRAMES_PATCH <<<[ \t]*\n",
    re.S,
)


def patch_file(path: str) -> None:
    src = read_source(path)
    if _SENTINEL_RE.search(src):
        new = _SENTINEL_RE.sub(lambda _m: _PATCH, src)
        if new == src:
            print(f"[sglang_video_frames] already up to date: {path}")
            return
        write_source(path, new)
        print(f"[sglang_video_frames] re-patched (updated block): {path}")
        return
    m = re.search(r"async def preprocess_video\(.*?:\n", src, re.S)
    if not m:
        raise RuntimeError(f"could not locate `preprocess_video` in {path}")
    at = m.end()
    write_source(path, src[:at] + _PATCH + src[at:])
    print(f"[sglang_video_frames] patched {path}")


def main() -> None:
    if len(sys.argv) > 1:
        path = sys.argv[1]
    else:
        path = sglang_file("srt", "multimodal", "processors", "qwen_vl.py")
    patch_file(path)


if __name__ == "__main__":
    main()
