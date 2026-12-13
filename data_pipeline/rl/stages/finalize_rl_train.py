"""Write the final RL train from the cadence-labelled unique candidate pool.

Every candidate is kept exactly once; class balance is applied at training
time by the RL batch sampler (``rl/recipe/proactive/diverse_sampler.py``).
Rows are sorted by ``stable``, and question_ids must be unique. Writes
``--output`` and a JSON ``--report`` (counts, pooled silent rate, talk-level
balance).
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

from data_pipeline.common.files import read_jsonl, staged_outputs, write_jsonl
from data_pipeline.rl.stages.label_talkativeness import TALK_LEVELS
from data_pipeline.rl.stages.rl_policy import class_of
from proactvl.utils.silence import is_silent_text


def stable(row: dict) -> int:
    """md5 ordering key of question_id, video_relpath (else video_path), video_begin,
    video_end, and source."""
    value = "|".join(map(str, [
        row.get("question_id", ""),
        row.get("video_relpath") or row.get("video_path", ""),
        row.get("video_begin", 0),
        row.get("video_end", 0),
        row.get("source", ""),
    ]))
    return int(hashlib.md5(value.encode()).hexdigest(), 16)


def _silent_seconds(rec: dict) -> tuple[int, int]:
    """Return (silent_seconds, total_seconds) for one episode."""
    begin = int(rec.get("video_begin", 0))
    end = int(rec.get("video_end", begin))
    n = end - begin
    if n <= 0:
        return 0, 0
    sil = [True] * n
    for t in rec.get("turns", []):
        gt = t.get("ground_truth", "")
        if not isinstance(gt, str) or is_silent_text(gt):
            continue
        try:
            s = int(float(t.get("start", begin)))
            e = int(float(t.get("end", s + 1)))
        except (TypeError, ValueError):
            continue
        for i in range(s, e):
            if 0 <= i - begin < n:
                sil[i - begin] = False
    return sum(sil), n


def pooled_silent_rate(rows: list[dict]) -> float:
    """Fraction of all episode seconds without a non-silent turn."""
    silent = total = 0
    for row in rows:
        s, n = _silent_seconds(row)
        silent += s
        total += n
    return silent / total if total else 0.0


def finalize(rows: list[dict]) -> list[dict]:
    """Return ``rows`` sorted by ``stable``; raise ``ValueError`` on a repeated question_id."""
    duplicates = sorted(
        question_id
        for question_id, count in Counter(str(row.get("question_id", "")) for row in rows).items()
        if count > 1
    )
    if duplicates:
        raise ValueError(f"repeated question_id(s) in the candidate pool: {duplicates[:5]}")
    return sorted(rows, key=stable)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidates", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)

    try:
        output_rows = finalize(read_jsonl(args.candidates))
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc
    if not output_rows:
        raise SystemExit("final train selection produced no rows")

    talk = Counter(row.get("talk_level") for row in output_rows)
    cadence_values = [talk[level] for level in TALK_LEVELS]
    report = {
        "dry_run": args.dry_run,
        "total": len(output_rows),
        "pooled_silent_rate": pooled_silent_rate(output_rows),
        "talk_level_counts": dict(talk),
        "talk_level_max_over_min": (
            max(cadence_values) / min(cadence_values) if min(cadence_values) else None
        ),
        "class_counts": dict(Counter(class_of(row) for row in output_rows)),
        "source_counts": dict(Counter(row.get("source") for row in output_rows)),
        "publication": {
            "status": "planned" if args.dry_run else "published",
            "artifacts": [str(args.output), str(args.report)],
        },
    }

    if not args.dry_run:
        with staged_outputs(args.output, args.report) as (staged_output, staged_report):
            write_jsonl(staged_output, output_rows)
            staged_report.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
