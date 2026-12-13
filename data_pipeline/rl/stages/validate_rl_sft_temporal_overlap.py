"""Fail if an RL train clip overlaps an SFT train clip of the same video.

Intervals are half-open ``[video_begin, video_end)``, so touching clips do not
overlap. Videos are matched by ``canonical_video_uid``. ``synth_slidecast``
rows are exempt, as in the unique-pool stage. Prints a JSON summary.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from data_pipeline.common.files import iter_jsonl
from data_pipeline.rl.stages.build_rl_unique_candidate_pool import (
    build_interval_index,
    canonical_video_uid,
    interval_of,
    resolve_sft_split_paths,
)
from data_pipeline.rl.stages.rl_policy import source_of


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=Path, required=True)
    parser.add_argument("--sft-dir", type=Path, required=True)
    parser.add_argument("--max-samples", type=int, default=20)
    args = parser.parse_args()

    try:
        sft_paths = resolve_sft_split_paths(args.sft_dir)
    except (FileNotFoundError, ValueError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    index = build_interval_index(sft_paths, sft=True)

    collisions = []
    collision_count = 0
    slidecast_exception_count = 0
    checked = 0
    for row in iter_jsonl(args.train):
        checked += 1
        interval = interval_of(row)
        if interval is None:
            continue
        uid = canonical_video_uid(row)
        hit = index.find_overlap(uid, *interval)
        if hit is not None:
            if source_of(row) == "synth_slidecast":
                slidecast_exception_count += 1
                continue
            collision_count += 1
            if len(collisions) < args.max_samples:
                collisions.append({"uid": uid, "rl": list(interval), "sft": list(hit)})

    result = {
        "train": str(args.train),
        "checked": checked,
        "collision_count": collision_count,
        "slidecast_sft_overlap_exception_count": slidecast_exception_count,
        "collision_samples": collisions,
        "sft_videos": index.video_count,
        "sft_merged_intervals": index.interval_count,
        "ok": collision_count == 0,
    }
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0 if result["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
