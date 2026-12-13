"""Validate RL episode JSONL files against the RL episode contract.

The CLI prints per-file counters and exits 1 if any file is missing, empty,
has malformed lines, or has a nonzero ``HARD_FAILURE_KEYS`` counter. Inputs
are never modified.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

from data_pipeline.common.duration import DEFAULT_DURATION_POLICY
from data_pipeline.common.numbers import finite_float, finite_integer
from data_pipeline.common.text import AWPS_CAP, spread_words, turn_seconds, word_count
from proactvl.utils.silence import is_silent_text

MAX_SEC = DEFAULT_DURATION_POLICY.max_seconds
TARGET_MIN_SEC = DEFAULT_DURATION_POLICY.min_seconds

HARD_FAILURE_KEYS = frozenset({
    "record_not_object",
    "question_id_missing",
    "video_path_invalid",
    "duplicate_question_id",
    "dur_invalid_endpoint",
    "dur_violation_high",
    "dur_below_target",
    "dur_fractional",
    "turns_missing",
    "turn_invalid_span",
    "turn_outside_window",
    "gt_span_invalid",
    "gt_outside_window",
    "blank_ground_truth",
    "query_missing",
    "queries_missing",
    "query_invalid_entry",
    "query_invalid_text",
    "query_invalid_timing",
    "queries_first_mismatch",
    "queries_first_text_mismatch",
    "turn_query_missing_guidance",
    "awps_violation_episodes",
    "gt_split_across_episodes",
})


class EpisodeValidationError(ValueError):
    """Raised when a set of episode files does not satisfy the contract."""


def _iter(path: Path, stats: dict):
    """Yield ``(line_number, value)`` per nonblank line; count and skip malformed lines.

    Unlike ``common.files.iter_jsonl`` this never raises, so ``check_file`` can
    report every problem: malformed lines are counted, non-object values are
    yielded (and counted as ``record_not_object``), and ``NaN`` constants are
    left to the numeric checks.
    """
    with path.open("rb") as handle:
        for line_number, raw_line in enumerate(handle, 1):
            if not raw_line.strip():
                continue
            try:
                line = raw_line.decode("utf-8")
                yield line_number, json.loads(line)
            except (json.JSONDecodeError, UnicodeDecodeError) as exc:
                stats["_malformed_lines"] += 1
                print(
                    f"  WARN: skip malformed line {line_number} in {path}: {exc}",
                    file=sys.stderr,
                )


def check_file(
    path: Path,
    awps_cap: int,
    question_ids: dict[object, tuple[Path, int]] | None = None,
    *,
    episodes: list | None = None,
) -> dict:
    """Return rule-violation counters for one episode file.

    ``question_ids`` maps ids already seen (possibly in other files) to their
    location, for cross-file duplicate detection. Parsed records are appended
    to ``episodes`` when given.
    """
    stats = {
        "n": 0,
        "record_not_object": 0,
        "question_id_missing": 0,
        "video_path_invalid": 0,
        "duplicate_question_id": 0,
        "dur_invalid_endpoint": 0,
        "dur_violation_high": 0,
        "dur_below_target": 0,
        "dur_fractional": 0,
        "turns_missing": 0,
        "turn_invalid_span": 0,
        "turn_outside_window": 0,
        "gt_span_invalid": 0,
        "gt_outside_window": 0,
        "blank_ground_truth": 0,
        "query_missing": 0,
        "queries_missing": 0,
        "query_invalid_entry": 0,
        "query_invalid_text": 0,
        "query_invalid_timing": 0,
        "queries_first_mismatch": 0,
        "queries_first_text_mismatch": 0,
        "turn_query_missing_guidance": 0,
        "awps_violation_episodes": 0,
        "awps_violation_seconds": 0,
        "awps_max": 0,
        "_malformed_lines": 0,
    }
    seen = defaultdict(list)
    question_ids = question_ids if question_ids is not None else {}

    for line_number, episode in _iter(path, stats):
        stats["n"] += 1
        if episodes is not None:
            episodes.append(episode)
        if not isinstance(episode, dict):
            stats["record_not_object"] += 1
            continue

        question_id = episode.get("question_id")
        if not isinstance(question_id, str) or not question_id.strip():
            stats["question_id_missing"] += 1
        elif question_id in question_ids:
            first_path, first_line = question_ids[question_id]
            stats["duplicate_question_id"] += 1
            print(
                f"  ERROR: duplicate question_id {question_id!r} at "
                f"{path}:{line_number}; first seen at {first_path}:{first_line}",
                file=sys.stderr,
            )
        else:
            question_ids[question_id] = (path, line_number)

        video_path = episode.get("video_path")
        valid_video_path = isinstance(video_path, str) and bool(video_path.strip())
        if not valid_video_path:
            stats["video_path_invalid"] += 1

        raw_begin = episode.get("video_begin")
        raw_end = episode.get("video_end")
        finite_begin = finite_float(raw_begin, numbers_only=True)
        finite_end = finite_float(raw_end, numbers_only=True)
        video_begin = finite_integer(raw_begin, numbers_only=True)
        video_end = finite_integer(raw_end, numbers_only=True)

        if finite_begin is None or finite_end is None:
            stats["dur_invalid_endpoint"] += 1
        elif video_begin is None or video_end is None:
            stats["dur_fractional"] += 1

        if finite_begin is not None and finite_end is not None:
            duration = finite_end - finite_begin
            if duration > MAX_SEC:
                stats["dur_violation_high"] += 1
            if duration < TARGET_MIN_SEC:
                stats["dur_below_target"] += 1

        canonical_duration = (
            video_begin is not None
            and video_end is not None
            and TARGET_MIN_SEC <= video_end - video_begin <= MAX_SEC
        )
        sec_wps = [0] * (video_end - video_begin) if canonical_duration else []

        turns = episode.get("turns")
        if not isinstance(turns, list) or not turns:
            stats["turns_missing"] += 1
            turns = []

        for turn in turns:
            if not isinstance(turn, dict):
                stats["turn_invalid_span"] += 1
                stats["gt_span_invalid"] += 1
                stats["blank_ground_truth"] += 1
                continue

            text = turn.get("ground_truth")
            if not isinstance(text, str) or not text.strip():
                stats["blank_ground_truth"] += 1

            if episode.get("task_type") == "guidance":
                query = turn.get("query")
                if not isinstance(query, str) or not query.strip():
                    stats["turn_query_missing_guidance"] += 1

            turn_start = finite_float(turn.get("start"), numbers_only=True)
            turn_end = finite_float(turn.get("end"), numbers_only=True)
            valid_turn = (
                turn_start is not None
                and turn_end is not None
                and turn_end > turn_start
            )
            turn_inside = (
                valid_turn
                and finite_begin is not None
                and finite_end is not None
                and turn_start >= finite_begin
                and turn_end <= finite_end
            )
            if not valid_turn:
                stats["turn_invalid_span"] += 1
            elif not turn_inside:
                stats["turn_outside_window"] += 1

            gt_span = turn.get("gt_span")
            valid_gt = False
            gt_start = gt_end = None
            if isinstance(gt_span, (list, tuple)) and len(gt_span) == 2:
                gt_start = finite_float(gt_span[0], numbers_only=True)
                gt_end = finite_float(gt_span[1], numbers_only=True)
                valid_gt = (
                    gt_start is not None
                    and gt_end is not None
                    and gt_end > gt_start
                )
            if not valid_gt:
                stats["gt_span_invalid"] += 1
            elif (
                finite_begin is not None
                and finite_end is not None
                and (gt_start < finite_begin or gt_end > finite_end)
            ):
                stats["gt_outside_window"] += 1

            clean_text = text.strip() if isinstance(text, str) else ""
            if valid_gt and clean_text and valid_video_path:
                key = (video_path, clean_text)
                seen[key].append((question_id, (gt_start, gt_end)))

            if not sec_wps or not turn_inside or not clean_text or is_silent_text(text):
                continue
            words = word_count(text)
            if words > 0:
                spread_words(
                    sec_wps, video_begin, *turn_seconds(turn_start, turn_end), words,
                )

        if sec_wps:
            episode_awps_max = max(sec_wps)
            stats["awps_max"] = max(stats["awps_max"], episode_awps_max)
            bad_seconds = sum(1 for value in sec_wps if value > awps_cap)
            if bad_seconds:
                stats["awps_violation_episodes"] += 1
                stats["awps_violation_seconds"] += bad_seconds

        top_query = episode.get("query")
        if not isinstance(top_query, str) or not top_query.strip():
            stats["query_missing"] += 1

        queries = episode.get("queries")
        if not isinstance(queries, list) or not queries:
            stats["queries_missing"] += 1
        else:
            first_start = None
            first_text = None
            for query_index, query_item in enumerate(queries):
                if not isinstance(query_item, dict):
                    stats["query_invalid_entry"] += 1
                    continue
                query_text = query_item.get("query")
                if not isinstance(query_text, str) or not query_text.strip():
                    stats["query_invalid_text"] += 1
                query_start = finite_integer(query_item.get("start_sec"), numbers_only=True)
                if (
                    query_start is None
                    or video_begin is None
                    or video_end is None
                    or query_start < video_begin
                    or query_start >= video_end
                ):
                    stats["query_invalid_timing"] += 1
                if query_index == 0:
                    first_start = query_start
                    first_text = query_text
            if video_begin is None or first_start != video_begin:
                stats["queries_first_mismatch"] += 1
            if (
                not isinstance(top_query, str)
                or not isinstance(first_text, str)
                or top_query.strip() != first_text.strip()
            ):
                stats["queries_first_text_mismatch"] += 1

    split_count = 0
    examples = []
    for (video_path, text), entries in seen.items():
        if len(entries) < 2:
            continue
        flagged = False
        for first_index in range(len(entries)):
            for second_index in range(first_index + 1, len(entries)):
                if entries[first_index][0] == entries[second_index][0]:
                    continue
                first_span = entries[first_index][1]
                second_span = entries[second_index][1]
                if (
                    first_span[0] < second_span[1]
                    and second_span[0] < first_span[1]
                ):
                    split_count += 1
                    if len(examples) < 5:
                        examples.append(
                            (video_path, text[:80], entries[first_index], entries[second_index])
                        )
                    flagged = True
                    break
            if flagged:
                break
    stats["gt_split_across_episodes"] = split_count
    stats["_split_examples"] = examples
    return stats


def load_validated_episode_files(
    paths: list[Path] | tuple[Path, ...],
    *,
    awps_cap: int = AWPS_CAP,
) -> list[tuple[Path, list[dict]]]:
    """Return ``[(path, episodes)]`` if every file passes ``check_file``.

    All paths must be existing regular files; otherwise, or if any file is
    empty, has malformed lines, or fails a hard check (question_ids must also
    be unique across files), ``EpisodeValidationError`` is raised.
    """
    episode_paths = [Path(path) for path in paths]
    if not episode_paths:
        raise EpisodeValidationError("No episode input files were provided")

    invalid_paths = [path for path in episode_paths if not path.is_file()]
    if invalid_paths:
        details = ", ".join(
            f"{path} ({'not a regular file' if path.exists() else 'missing'})"
            for path in invalid_paths
        )
        raise EpisodeValidationError(f"Invalid episode input files: {details}")

    question_ids: dict[object, tuple[Path, int]] = {}
    loaded: list[tuple[Path, list[dict]]] = []
    failures: list[str] = []
    for path in episode_paths:
        episodes: list[dict] = []
        stats = check_file(
            path,
            awps_cap,
            question_ids,
            episodes=episodes,
        )
        malformed_lines = stats["_malformed_lines"]
        failed_keys = sorted(key for key in HARD_FAILURE_KEYS if stats[key])
        if not stats["n"] or malformed_lines or failed_keys:
            details = []
            if not stats["n"]:
                details.append("empty")
            if malformed_lines:
                details.append(f"malformed_lines={malformed_lines}")
            details.extend(f"{key}={stats[key]}" for key in failed_keys)
            failures.append(f"{path}: " + ", ".join(details))
            continue
        loaded.append((path, episodes))

    if failures:
        raise EpisodeValidationError(
            "Canonical episode validation failed: " + "; ".join(failures)
        )
    return loaded


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", nargs="+", type=Path)
    parser.add_argument("--awps-max", type=int, default=AWPS_CAP)
    args = parser.parse_args()

    failed = False
    question_ids: dict[object, tuple[Path, int]] = {}

    for path in args.paths:
        if not path.is_file():
            print(f"[FAIL] missing: {path}")
            failed = True
            continue
        stats = check_file(path, args.awps_max, question_ids)
        examples = stats.pop("_split_examples", [])
        malformed_lines = stats.pop("_malformed_lines")
        print(f"\n== {path} ==")
        for key, value in stats.items():
            print(f"  {key:38s} {value}")
        print(f"  {'malformed_lines':38s} {malformed_lines}")
        for video_path, text, first, second in examples:
            print(f"   split: {video_path}")
            print(f"     '{text}'  ->  {first}  &  {second}")
        if (
            not stats["n"]
            or malformed_lines
            or any(stats[key] for key in HARD_FAILURE_KEYS)
        ):
            failed = True

    if failed:
        print("\nFAIL")
        sys.exit(1)
    print("\nOK")


if __name__ == "__main__":
    main()
