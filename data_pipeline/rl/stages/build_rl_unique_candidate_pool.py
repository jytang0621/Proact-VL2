"""Filter the prepared RL episodes into a unique candidate pool.

Reads ``<raw-dir>/train.jsonl`` (written by ``prepare_data_standard_format``)
and writes ``--output`` plus a JSON ``--report``. A candidate is dropped if:

- its duration is outside ``DEFAULT_DURATION_POLICY`` (20-50 s);
- any second has more than ``--awps-max`` assistant words;
- it overlaps an SFT train clip of the same video (``synth_slidecast`` is
  exempt from this check);
- it overlaps a clip of the same video in an ``--exclude-jsonl`` file;
- its content duplicates an earlier candidate (``rl_policy.episode_content_key``).

A source outside the in-domain contract is an error. Intervals are half-open
``[video_begin, video_end)``, so touching clips do not overlap. Kept
candidates stay in input order (``finalize_rl_train`` sorts the final train).
"""

from __future__ import annotations

import argparse
import json
from bisect import bisect_left
from collections import Counter, defaultdict
from pathlib import Path

from data_pipeline.common.duration import DEFAULT_DURATION_POLICY
from data_pipeline.common.files import iter_jsonl, staged_outputs, write_jsonl
from data_pipeline.common.text import AWPS_CAP
from data_pipeline.rl.source_contract import IN_DOMAIN_SOURCE_SET
from data_pipeline.rl.stages import rl_policy as policy
from data_pipeline.rl.stages.rl_policy import source_of


def canonical_video_uid(row: dict, *, sft: bool = False) -> str:
    """Return ``source::stem`` (lowercased) identifying a video across SFT, RL, and eval rows.

    ``source`` comes from ``rl_policy.source_of``; the path is ``video_relpath``
    when present, else ``video_path``. Generic file names
    (``video_compress``, ``video``, ``out``) are replaced by the parent
    directory name, or by the grandparent when the parent is ``export_py``,
    ``videos``, or ``videos_orig``. Matching is case-insensitive.
    """
    source = source_of(row, sft=sft)
    video_path = str(row.get("video_relpath") or row.get("video_path", "")).replace("\\", "/")
    path = Path(video_path)
    stem = path.stem
    if stem.lower() in {"video_compress", "video", "out"}:
        parents = path.parents
        if parents and parents[0].name:
            stem = parents[0].name
        if stem.lower() in {"export_py", "videos", "videos_orig"}:
            if len(parents) >= 2 and parents[1].name:
                stem = parents[1].name
    return f"{source}::{stem.lower()}"


def interval_of(row: dict) -> tuple[float, float] | None:
    """Return ``(video_begin, video_end)`` as floats, or ``None`` if invalid or empty."""
    try:
        start = float(row.get("video_begin", 0))
        end = float(row.get("video_end", start))
    except (TypeError, ValueError):
        return None
    if end <= start:
        return None
    return start, end


class IntervalIndex:
    """Merged half-open intervals per video uid, queried for overlap."""

    def __init__(self) -> None:
        self._raw: dict[str, list[tuple[float, float]]] = defaultdict(list)
        self._merged: dict[str, list[tuple[float, float]]] = {}
        self._starts: dict[str, list[float]] = {}

    def add(self, uid: str, start: float, end: float) -> None:
        self._raw[uid].append((start, end))

    def finalize(self) -> None:
        for uid, intervals in self._raw.items():
            merged: list[list[float]] = []
            for start, end in sorted(intervals):
                if not merged or start > merged[-1][1]:
                    merged.append([start, end])
                else:
                    merged[-1][1] = max(merged[-1][1], end)
            values = [(start, end) for start, end in merged]
            self._merged[uid] = values
            self._starts[uid] = [start for start, _ in values]
        self._raw.clear()

    def find_overlap(self, uid: str, start: float, end: float) -> tuple[float, float] | None:
        """Return a merged interval of ``uid`` overlapping ``[start, end)``, or ``None``."""
        intervals = self._merged.get(uid)
        if not intervals:
            return None
        starts = self._starts[uid]
        idx = bisect_left(starts, end)
        for pos in (idx - 1, idx):
            if 0 <= pos < len(intervals):
                other_start, other_end = intervals[pos]
                if other_start < end and start < other_end:
                    return other_start, other_end
        return None

    @property
    def video_count(self) -> int:
        return len(self._merged)

    @property
    def interval_count(self) -> int:
        return sum(len(v) for v in self._merged.values())


def build_interval_index(paths: list[Path], *, sft: bool | None) -> IntervalIndex:
    """Index the clip intervals of every row in ``paths`` by ``canonical_video_uid``.

    ``sft`` selects SFT or RL source resolution for all rows; ``None`` decides
    per row (SFT when the row carries ``_sft`` statistics).
    """
    index = IntervalIndex()
    for path in paths:
        for row in iter_jsonl(path):
            interval = interval_of(row)
            if interval is None:
                continue
            row_sft = isinstance(row.get("_sft"), dict) if sft is None else sft
            index.add(canonical_video_uid(row, sft=row_sft), *interval)
    index.finalize()
    return index


def resolve_sft_split_paths(sft_dir: Path) -> list[Path]:
    """Resolve the single ``sft_train_*.jsonl`` under ``sft_dir`` (as a one-item list)."""
    train_paths = sorted(sft_dir.glob("sft_train_*.jsonl"))
    if len(train_paths) != 1:
        raise ValueError(
            f"Expected exactly one sft_train_*.jsonl under {sft_dir}, "
            f"found {len(train_paths)}: {[path.name for path in train_paths]}"
        )
    if not train_paths[0].is_file():
        raise FileNotFoundError(f"Missing required SFT train file: {train_paths[0]}")
    return train_paths


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir", type=Path, required=True)
    parser.add_argument("--sft-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--awps-max", type=int, default=AWPS_CAP)
    parser.add_argument(
        "--exclude-jsonl",
        type=Path,
        action="append",
        default=[],
        help="JSONL whose temporal intervals must not overlap any candidate "
             "(repeatable).",
    )
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    sft_paths = resolve_sft_split_paths(args.sft_dir)
    exclude_paths = list(args.exclude_jsonl)
    missing = [str(path) for path in sft_paths + exclude_paths if not path.is_file()]
    if missing:
        raise FileNotFoundError("Missing split files: " + ", ".join(missing))

    sft_index = build_interval_index(sft_paths, sft=True)
    exclude_index = build_interval_index(exclude_paths, sft=False)

    candidates = iter_jsonl(args.raw_dir / "train.jsonl")

    counters = Counter()
    drop_by_source: dict[str, Counter] = defaultdict(Counter)
    kept: list[dict] = []
    content_seen: set[tuple] = set()
    collision_samples: list[dict] = []

    for row in candidates:
        counters["input"] += 1
        source = source_of(row)
        if source not in IN_DOMAIN_SOURCE_SET:
            raise ValueError(f"unexpected source in candidate pool: {source!r}")
        interval = interval_of(row)
        if interval is None or not DEFAULT_DURATION_POLICY.accepts_episode(row):
            counters["drop_duration"] += 1
            drop_by_source[source]["duration"] += 1
            continue
        _, bad_seconds = policy.episode_awps_stats(row, args.awps_max)
        if bad_seconds:
            counters["drop_awps"] += 1
            drop_by_source[source]["awps"] += 1
            continue

        uid = canonical_video_uid(row)
        sft_hit = sft_index.find_overlap(uid, *interval)
        if sft_hit is not None:
            if source == "synth_slidecast":
                counters["keep_slidecast_sft_overlap_exception"] += 1
            else:
                counters["drop_sft_overlap"] += 1
                drop_by_source[source]["sft_overlap"] += 1
                if len(collision_samples) < 20:
                    collision_samples.append({
                        "kind": "sft",
                        "uid": uid,
                        "rl": list(interval),
                        "other": list(sft_hit),
                    })
                continue
        exclude_hit = exclude_index.find_overlap(uid, *interval)
        if exclude_hit is not None:
            counters["drop_excluded_overlap"] += 1
            drop_by_source[source]["excluded_overlap"] += 1
            if len(collision_samples) < 20:
                collision_samples.append({
                    "kind": "excluded",
                    "uid": uid,
                    "rl": list(interval),
                    "other": list(exclude_hit),
                })
            continue

        content_key = policy.episode_content_key(row)
        if content_key in content_seen:
            counters["drop_exact_duplicate"] += 1
            drop_by_source[source]["exact_duplicate"] += 1
            continue
        content_seen.add(content_key)
        kept.append(row)
        counters["kept"] += 1

    viable_by_source = Counter(source_of(row) for row in kept)
    viable_by_class = Counter(policy.class_of(row) for row in kept)

    report = {
        "dry_run": args.dry_run,
        "inputs": {
            "raw_dir": str(args.raw_dir),
            "sft_files": [str(path) for path in sft_paths],
            "exclude_files": [str(path) for path in exclude_paths],
        },
        "interval_index": {
            "sft_videos": sft_index.video_count,
            "sft_merged_intervals": sft_index.interval_count,
            "excluded_videos": exclude_index.video_count,
            "excluded_merged_intervals": exclude_index.interval_count,
            "semantics": "half-open [start,end); touching endpoints allowed",
        },
        "counts": dict(counters),
        "drop_by_source": {source: dict(values) for source, values in sorted(drop_by_source.items())},
        "viable_unique_by_class": dict(viable_by_class),
        "viable_unique_by_source": dict(sorted(viable_by_source.items())),
        "slidecast_sft_overlap_exception": (
            "synth_slidecast candidates are kept even if they overlap SFT clips"
        ),
        "collision_samples": collision_samples,
        "output": str(args.output),
        "records_planned": len(kept),
        "publication": {
            "status": "planned" if args.dry_run else "published",
            "artifacts": [str(args.output), str(args.report)],
        },
    }

    if not args.dry_run:
        report["records_written"] = len(kept)
        with staged_outputs(args.output, args.report) as (staged_output, staged_report):
            write_jsonl(staged_output, kept)
            staged_report.write_text(
                json.dumps(report, ensure_ascii=False, indent=2) + "\n",
                encoding="utf-8",
            )

    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
