"""RL train policy helpers and the final train check.

The unique-pool stage uses these helpers for the AWPS cap, exact-content
deduplication, and interaction class. Run as a
module, it checks a finished train JSONL (unique question_ids, 20-50 s
durations, AWPS cap, every in-domain source present) and exits nonzero on
failure; the file is not modified.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

from data_pipeline.common.duration import DEFAULT_DURATION_POLICY
from data_pipeline.common.files import read_jsonl
from data_pipeline.common.text import AWPS_CAP, spread_words, turn_seconds, word_count
from data_pipeline.rl.source_contract import (
    IN_DOMAIN_SOURCE_SET,
    IN_DOMAIN_SOURCES_BY_CLASS,
    SOURCE_CLASSES,
    SOURCE_SPECS,
)
from proactvl.utils.silence import is_silent_text


def source_of(row: dict, *, sft: bool = False) -> str:
    """Return a row's lowercased source name.

    RL rows use ``source``, falling back to ``metadata.dataset_name``. With
    ``sft=True`` the order is ``_sft.dataset``, ``metadata.dataset_name``,
    ``source``, and a mismatch between the first two raises ``ValueError``.
    """
    def normalized(value: object) -> str:
        return str(value or "").strip().lower()

    metadata = row.get("metadata")
    metadata = metadata if isinstance(metadata, dict) else {}
    metadata_source = normalized(metadata.get("dataset_name"))
    if sft:
        sft_metadata = row.get("_sft")
        sft_metadata = sft_metadata if isinstance(sft_metadata, dict) else {}
        sft_source = normalized(sft_metadata.get("dataset"))
        if sft_source and metadata_source and sft_source != metadata_source:
            raise ValueError(
                "SFT source provenance mismatch: "
                f"_sft.dataset={sft_source!r}, metadata.dataset_name={metadata_source!r}"
            )
        return sft_source or metadata_source or normalized(row.get("source"))
    return normalized(row.get("source")) or metadata_source


def class_of(row: dict) -> str:
    """Return the interaction class of an in-domain RL row (``ValueError`` otherwise)."""
    src = source_of(row)
    if src not in IN_DOMAIN_SOURCE_SET:
        raise ValueError(f"unexpected source in RL policy input: {src!r}")
    return SOURCE_SPECS[src].source_class


def episode_awps_stats(rec: dict, awps_cap: int) -> tuple[int, int]:
    """Return ``(max words in any second, seconds above awps_cap)`` for an episode.

    Each non-silent turn's words are spread evenly over its integer seconds.
    """
    try:
        begin = int(float(rec.get("video_begin", 0)))
        end = int(float(rec.get("video_end", begin)))
    except Exception:
        return 0, 0
    if end <= begin:
        return 0, 0

    clip_len = end - begin
    sec_wps = [0] * clip_len

    for t in rec.get("turns", []) or []:
        text = t.get("ground_truth", "")
        if not isinstance(text, str) or is_silent_text(text):
            continue
        try:
            s = float(t.get("start", begin))
            first, duration = turn_seconds(s, t.get("end", s + 1))
        except Exception:
            continue
        words = word_count(text)
        if words > 0:
            spread_words(sec_wps, begin, first, duration, words)

    if not sec_wps:
        return 0, 0
    episode_max = max(sec_wps)
    violation_seconds = sum(1 for v in sec_wps if v > awps_cap)
    return episode_max, violation_seconds


def episode_content_key(rec: dict) -> tuple:
    """Episode content (video, window, source, task, queries, turns) ignoring question_id."""
    turns = tuple(
        (
            int(float(t.get("start", 0))),
            int(float(t.get("end", 0))),
            str(t.get("ground_truth", "")).strip(),
            str(t.get("query", "")).strip(),
        )
        for t in (rec.get("turns") or [])
    )
    queries = tuple(
        (
            int(float(q.get("start_sec", 0))),
            str(q.get("query", "")).strip(),
        )
        for q in (rec.get("queries") or [])
    )
    return (
        str(rec.get("video_path", "")),
        int(float(rec.get("video_begin", 0))),
        int(float(rec.get("video_end", 0))),
        str(rec.get("source", "")),
        str(rec.get("task_type", "")),
        str(rec.get("query", "")).strip(),
        turns,
        queries,
    )


def validate_train(rows: list[dict], awps_cap: int) -> dict[str, bool]:
    """Return the named pass/fail checks of a final train set."""
    sources = {cls: Counter() for cls in SOURCE_CLASSES}
    for row in rows:
        sources[class_of(row)][source_of(row)] += 1
    awps_bad = sum(1 for row in rows if episode_awps_stats(row, awps_cap)[1] > 0)
    return {
        "question_id_unique": len({str(row.get("question_id", "")) for row in rows}) == len(rows),
        "train_duration_within_policy": all(
            DEFAULT_DURATION_POLICY.accepts_episode(row) for row in rows
        ),
        "train_awps_le_cap": awps_bad == 0,
        "source_sets_exact": all(
            set(sources[cls]) == set(IN_DOMAIN_SOURCES_BY_CLASS[cls])
            for cls in SOURCE_CLASSES
        ),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--train", type=Path, required=True)
    ap.add_argument("--awps-max", type=int, default=AWPS_CAP)
    args = ap.parse_args()
    if not args.train.is_file():
        raise FileNotFoundError(args.train)

    checks = validate_train(read_jsonl(args.train), args.awps_max)
    print(json.dumps({"train": str(args.train), "checks": checks}, ensure_ascii=False, indent=2))
    if not all(checks.values()):
        raise SystemExit("RL final policy validation failed")


if __name__ == "__main__":
    main()
