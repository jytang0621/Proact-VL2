"""Build the episode index (``user_turns_episodes.json``) read by the RL online video provider.

Maps each ``question_id`` to ``video_path``, ``video_begin``, ``video_end``,
``source``, ``task_type``, and ``queries`` (when present).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Iterable

from data_pipeline.common.files import staged_outputs
from data_pipeline.common.text import AWPS_CAP
from data_pipeline.rl.episode_adapter import compact_number
from data_pipeline.rl.stages.validate_rl_episodes import (
    EpisodeValidationError,
    load_validated_episode_files,
)


def build_episode_index(
    jsonl_paths: Iterable[str | Path],
    out_path: str | Path,
    *,
    awps_cap: int = AWPS_CAP,
) -> int:
    """Validate every input, then atomically publish the provider index."""
    paths = [Path(path) for path in jsonl_paths]
    validated = load_validated_episode_files(paths, awps_cap=awps_cap)

    index: dict[str, dict] = {}
    for _, episodes in validated:
        for episode in episodes:
            entry = {
                "video_path": episode["video_path"],
                "video_begin": compact_number(episode["video_begin"]),
                "video_end": compact_number(episode["video_end"]),
                "source": episode.get("source", "unknown"),
                "task_type": episode["task_type"],
            }
            queries = episode.get("queries")
            if queries:
                entry["queries"] = [
                    {"query": query["query"], "start_sec": compact_number(query["start_sec"])}
                    for query in queries
                ]
            index[episode["question_id"]] = entry

    with staged_outputs(Path(out_path)) as (staged,):
        staged.write_text(json.dumps(index, indent=2), encoding="utf-8")
    return len(index)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", nargs="+", required=True)
    parser.add_argument("--episodes-output", required=True)
    parser.add_argument("--awps-max", type=int, default=AWPS_CAP,
                        help="AWPS cap the inputs are validated against (default: %(default)s).")
    args = parser.parse_args(argv)
    try:
        count = build_episode_index(args.inputs, args.episodes_output, awps_cap=args.awps_max)
    except EpisodeValidationError as exc:
        parser.error(str(exc))
    print(f"wrote {args.episodes_output} ({count} question_ids)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
