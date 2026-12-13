"""Convert validated RL episode JSONL files into verl parquet files, one row per episode.

Row schema:
  prompt        : [system message (``system_prompt``),
                   user message ``<history>...</history><query>...</query>``
                   (the history part only when nonblank)]
  reward_model  : {"style": "model", "ground_truth": {question_id, task_type,
                   source, query, queries, persona, system_prompt, turns,
                   video_path, video_begin, video_end, talk_level,
                   talk_target_lo, talk_target_hi}}
  data_source   : "proactvl"
  extra_info    : {"need_tools_kwargs": True, "tools_kwargs":
                   {"online_video_provider": {"execute_kwargs": {"question_id": ...}}}}
  question_id   : str

All ``--pair`` inputs are validated against ``--awps-max`` before any parquet
is written; a source missing from the source contract fails while its parquet
is staged. The parquet files are published together, so a failure publishes
none of them.
"""

import argparse
import sys
from collections import Counter
from pathlib import Path

from data_pipeline.common.files import staged_outputs
from data_pipeline.common.text import AWPS_CAP
from data_pipeline.rl.source_contract import SOURCE_SPECS
from data_pipeline.rl.stages.validate_rl_episodes import (
    EpisodeValidationError,
    load_validated_episode_files,
)


def _category(ep: dict) -> str:
    """Interaction class of ``ep``'s source; raises if the source is unknown."""
    source = (ep.get("source") or "").lower()
    source_spec = SOURCE_SPECS.get(source)
    if source_spec is None:
        raise EpisodeValidationError(
            f"{ep.get('question_id')}: source {source!r} is not in the source contract"
        )
    return source_spec.source_class


def _row_from_episode(ep: dict) -> dict:
    history = (ep.get("history") or "").strip()
    query = ep.get("query", "")
    user_text = ""
    if history:
        user_text += f"<history>{history}</history>"
    user_text += f"<query>{query}</query>"
    return {
        "prompt": [
            {"role": "system", "content": ep["system_prompt"]},
            {"role": "user", "content": user_text},
        ],
        "reward_model": {
            "style": "model",
            "ground_truth": {
                "question_id": ep["question_id"],
                "task_type": ep["task_type"],
                "source": ep.get("source", ""),
                "query": ep.get("query", ""),
                "queries": ep.get("queries", []),
                "persona": ep.get("persona", ""),
                "system_prompt": ep.get("system_prompt", ""),
                "turns": ep["turns"],
                "video_path": ep.get("video_path", ""),
                "video_begin": ep.get("video_begin", 0),
                "video_end": ep.get("video_end", 0),
                "talk_level": ep.get("talk_level", ""),
                "talk_target_lo": ep.get("talk_target_lo", None),
                "talk_target_hi": ep.get("talk_target_hi", None),
            },
        },
        "data_source": "proactvl",
        "extra_info": {
            "need_tools_kwargs": True,
            "tools_kwargs": {
                "online_video_provider": {
                    "execute_kwargs": {"question_id": ep["question_id"]},
                },
            },
        },
        "question_id": ep["question_id"],
    }


def _write_parquet(episodes: list[dict], path: Path) -> None:
    import pandas as pd

    categories = Counter(_category(episode) for episode in episodes)
    print(f"  category split: {dict(sorted(categories.items()))}", file=sys.stderr)
    pd.DataFrame([_row_from_episode(episode) for episode in episodes]).to_parquet(
        path, index=False
    )


def _build_parquet_set(
    pairs: list[tuple[Path, Path]], *, awps_cap: int = AWPS_CAP
) -> list[int]:
    if not pairs:
        raise EpisodeValidationError("No episode/parquet pairs were provided")

    validated = load_validated_episode_files(
        [source for source, _ in pairs], awps_cap=awps_cap
    )
    with staged_outputs(*(destination for _, destination in pairs)) as staged:
        for path, (_, episodes) in zip(staged, validated):
            _write_parquet(episodes, path)
    return [len(episodes) for _, episodes in validated]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--pair",
        nargs=2,
        action="append",
        required=True,
        metavar=("JSONL", "PARQUET"),
        help="Episode JSONL and its parquet destination (repeatable).",
    )
    parser.add_argument("--awps-max", type=int, default=AWPS_CAP,
                        help="AWPS cap the episodes are validated against (default: %(default)s).")
    args = parser.parse_args(argv)
    pairs = [(Path(source), Path(destination)) for source, destination in args.pair]
    try:
        counts = _build_parquet_set(pairs, awps_cap=args.awps_max)
    except EpisodeValidationError as exc:
        parser.error(str(exc))
    for count, (_, destination) in zip(counts, pairs):
        print(f"{count} rows -> {destination}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
