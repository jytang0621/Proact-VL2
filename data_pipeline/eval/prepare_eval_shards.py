"""Convert an SFT-schema eval JSONL into RL-schema shards for the eval runner.

Reads ``--input`` (a ``test_*.jsonl`` from ``data_pipeline.eval.build_sft_eval``),
converts every record (``convert_sft_record``), splits the episodes
round-robin into at most ``--workers`` nonempty shards, validates them with
``validate_rl_episodes``, and publishes ``--shard-dir/shard<i>.jsonl``,
``--selection-summary``, and ``--config-out`` together. Any malformed input
aborts the run.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from collections import Counter
from pathlib import Path
from typing import Iterable, Mapping, Sequence

from data_pipeline.common.duration import DEFAULT_DURATION_POLICY
from data_pipeline.common.files import iter_jsonl, staged_outputs, write_jsonl
from data_pipeline.common.numbers import finite_float
from data_pipeline.common.text import AWPS_CAP
from data_pipeline.rl.episode_adapter import compact_number
from data_pipeline.rl.source_contract import DEFAULT_QUERIES
from data_pipeline.rl.stages import validate_rl_episodes
from proactvl.eval.peer_timing import (
    PROMPT_VISIBLE_TIMING,
    PeerTimingError,
    timing_metadata,
)
from proactvl.utils.conversations import construct_eval_system_prompt, normalize_prompt_tag

TAG_TO_TASK = {
    "Guidance": "guidance",
    "Solo commentators": "commentary",
    "Multiple commentators": "commentary",
    "Slidecast hosts": "slidecast",
}
"""Task of each prompt tag (after ``normalize_prompt_tag``, which maps ``Slidecast``)."""


class PreparationError(ValueError):
    """Raised when an input cannot be prepared without losing information."""


def strict_load_jsonl(path: Path) -> list[dict]:
    """Load a nonempty JSONL file, raising ``PreparationError`` on any blank or
    invalid line, duplicate key, non-finite number, or non-object record."""

    path = Path(path)
    if not path.is_file():
        raise PreparationError(f"input is not a regular file: {path}")
    try:
        records = list(iter_jsonl(path, skip_blank_lines=False, strict=True))
    except (OSError, ValueError) as exc:
        raise PreparationError(str(exc)) from exc
    if not records:
        raise PreparationError(f"input is empty: {path}")
    return records


def _finite_number(value: object, field: str) -> float:
    number = None if isinstance(value, bool) else finite_float(value)
    if number is None:
        raise PreparationError(f"{field} must be a finite number, got {value!r}")
    return number


def _integer(value: object, field: str) -> int:
    number = _finite_number(value, field)
    if not number.is_integer():
        raise PreparationError(f"{field} must be an integer, got {value!r}")
    return int(number)


def _required_text(value: object, field: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise PreparationError(f"{field} must be a nonblank string")
    return value.strip()


def _optional_text(value: object, field: str) -> str:
    if value is None:
        return ""
    if not isinstance(value, str):
        raise PreparationError(f"{field} must be a string when present")
    return value.strip()


def convert_sft_record(
    record: Mapping[str, object],
    record_index: int,
    data_root: Path,
) -> dict:
    """Convert one SFT-schema record into an RL-schema eval episode.

    Assistant annotations become ``turns`` (with the query in effect at each
    turn) and user annotations ``cocaster_turns``; nothing is dropped. The
    duration must be 20-50 s. The ``system_prompt`` is the deterministic eval
    prompt. Raises
    ``PreparationError`` on any invalid field.
    """

    metadata = record.get("metadata")
    annotations = record.get("annotations")
    if not isinstance(metadata, dict):
        raise PreparationError(f"SFT record {record_index}.metadata must be an object")
    if not isinstance(annotations, list) or not annotations:
        raise PreparationError(
            f"SFT record {record_index}.annotations must be a nonempty list"
        )

    tag = _required_text(metadata.get("tag"), f"SFT record {record_index}.metadata.tag")
    source = _required_text(
        metadata.get("dataset_name"),
        f"SFT record {record_index}.metadata.dataset_name",
    )
    task_type = TAG_TO_TASK.get(normalize_prompt_tag(tag))
    if task_type is None:
        raise PreparationError(f"SFT record {record_index} has unsupported tag {tag!r}")

    active = record.get("active_speaker")
    if active is None:
        active = {}
    if not isinstance(active, dict):
        raise PreparationError(f"SFT record {record_index}.active_speaker must be an object")
    persona = _optional_text(active.get("persona"), f"SFT record {record_index}.persona")
    active_name = _optional_text(active.get("name"), f"SFT record {record_index}.name")

    video_path = _required_text(
        record.get("video_path"), f"SFT record {record_index}.video_path"
    )
    if not Path(video_path).is_absolute():
        video_path = str(Path(data_root) / video_path)
    video_begin = _integer(
        record.get("video_begin"), f"SFT record {record_index}.video_begin"
    )
    video_end = _integer(
        record.get("video_end"), f"SFT record {record_index}.video_end"
    )
    duration = video_end - video_begin
    if not (
        DEFAULT_DURATION_POLICY.min_seconds <= duration <= DEFAULT_DURATION_POLICY.max_seconds
    ):
        raise PreparationError(
            f"SFT record {record_index} duration must be "
            f"{DEFAULT_DURATION_POLICY.min_seconds}..{DEFAULT_DURATION_POLICY.max_seconds} "
            f"seconds, got {video_begin}..{video_end}"
        )

    prepared_annotations: list[dict] = []
    for annotation_index, annotation in enumerate(annotations):
        field = f"SFT record {record_index}.annotations[{annotation_index}]"
        if not isinstance(annotation, dict):
            raise PreparationError(f"{field} must be an object")
        role = annotation.get("role")
        if role not in {"assistant", "user"}:
            raise PreparationError(f"{field}.role must be 'assistant' or 'user'")
        start = _finite_number(annotation.get("start"), f"{field}.start")
        end = _finite_number(annotation.get("end"), f"{field}.end")
        if end <= start or start < video_begin or end > video_end:
            raise PreparationError(
                f"{field} span {start}..{end} is invalid or outside "
                f"{video_begin}..{video_end}"
            )
        text = _optional_text(annotation.get("text"), f"{field}.text")
        query = _optional_text(annotation.get("query"), f"{field}.query")
        speaker = _optional_text(annotation.get("speaker"), f"{field}.speaker")
        if role == "assistant" and not text:
            raise PreparationError(f"{field}.text must be nonblank for assistant turns")
        if role == "user" and speaker == "user" and not query:
            raise PreparationError(
                f"{field}.query must be nonblank when speaker='user'"
            )
        if role == "user" and speaker != "user" and not text and not query:
            raise PreparationError(f"{field} must contain nonblank text or query")
        prepared_annotations.append(
            {
                "index": annotation_index,
                "role": role,
                "start": start,
                "end": end,
                "text": text,
                "query": query,
                "speaker": speaker,
            }
        )

    timeline = sorted(prepared_annotations, key=lambda item: (item["start"], item["index"]))
    default_query = DEFAULT_QUERIES[task_type]
    effective_query = default_query
    queries: list[dict] = []
    effective_by_index: dict[int, str] = {}
    for annotation in timeline:
        explicit_query = annotation["query"]
        if task_type == "guidance" and explicit_query:
            effective_query = explicit_query
        effective_by_index[annotation["index"]] = effective_query
        if not queries:
            queries.append({"query": effective_query, "start_sec": video_begin})
        elif explicit_query and effective_query != queries[-1]["query"]:
            queries.append({
                "query": effective_query,
                "start_sec": int(math.floor(annotation["start"])),
            })

    turns: list[dict] = []
    cocaster_turns: list[dict] = []
    for annotation in prepared_annotations:
        start = compact_number(annotation["start"])
        end = compact_number(annotation["end"])
        if annotation["role"] == "assistant":
            turn = {
                "turn_id": annotation["index"],
                "ground_truth": annotation["text"],
                "start": start,
                "end": end,
                "gt_span": [start, end],
                "speaker": annotation["speaker"],
                "query": effective_by_index[annotation["index"]],
            }
            turns.append(turn)
        else:
            cocaster_turns.append(
                {
                    "start": start,
                    "end": end,
                    "speaker": annotation["speaker"],
                    "text": annotation["text"],
                    "query": annotation["query"],
                }
            )
    if not turns:
        raise PreparationError(f"SFT record {record_index} has no assistant turns")

    try:
        system_prompt = construct_eval_system_prompt(source, tag, persona)
    except (KeyError, TypeError, ValueError) as exc:
        raise PreparationError(
            f"cannot build system prompt for SFT record {record_index}: {exc}"
        ) from exc

    episode = {
        "question_id": f"test_{record_index}",
        "task_type": task_type,
        "tag": tag,
        "source": source,
        "active_speaker": active_name,
        "system_prompt": system_prompt,
        "query": queries[0]["query"],
        "queries": queries,
        "history": _optional_text(
            record.get("history"), f"SFT record {record_index}.history"
        ),
        "persona": persona,
        "video_path": video_path,
        "video_begin": video_begin,
        "video_end": video_end,
        "turns": turns,
        "cocaster_turns": cocaster_turns,
        "peer_timing": dict(record.get("peer_timing") or PROMPT_VISIBLE_TIMING),
    }
    try:
        timing_metadata(episode)
    except PeerTimingError as exc:
        raise PreparationError(f"SFT record {record_index}: {exc}") from exc
    return episode


def validate_rl_paths(paths: Iterable[Path]) -> None:
    """Run ``validate_rl_episodes.load_validated_episode_files`` on ``paths``."""

    paths = [Path(path) for path in paths]
    if not paths:
        raise PreparationError("no RL JSONL paths were provided for validation")
    try:
        validate_rl_episodes.load_validated_episode_files(paths, awps_cap=AWPS_CAP)
    except validate_rl_episodes.EpisodeValidationError as exc:
        raise PreparationError(f"canonical RL validation failed: {exc}") from exc


def _write_json(path: Path, value: object) -> None:
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def build_config(
    *,
    input_path: Path,
    ckpt: str,
    base_model: str | None,
    n_requested: int,
    seed: int,
    max_new_tokens: int,
    repetition_penalty: float,
) -> dict:
    """Return the eval config written to ``--config-out``."""
    if n_requested <= 0:
        raise PreparationError(f"n_requested must be positive, got {n_requested}")
    if max_new_tokens <= 0:
        raise PreparationError(
            f"max_new_tokens must be positive, got {max_new_tokens}"
        )
    _finite_number(repetition_penalty, "repetition_penalty")
    if not isinstance(base_model, str) or not base_model.strip():
        raise PreparationError("eval config requires a nonblank base_model")
    return {
        "jsonl": str(input_path),
        "lora": ckpt,
        "base_model": base_model,
        "n_requested": n_requested,
        "seed": seed,
        "max_new_tokens": max_new_tokens,
        "repetition_penalty": repetition_penalty,
    }


def prepare_eval_shards(
    *,
    input_path: Path,
    records: Sequence[Mapping[str, object]],
    shard_dir: Path,
    selection_summary_path: Path,
    config_path: Path,
    data_root: Path,
    workers: int,
    config: Mapping[str, object],
) -> int:
    """Convert ``records`` (loaded from ``input_path``), validate, and publish the shards.

    Returns the number of shards.
    """

    if workers <= 0:
        raise PreparationError(f"workers must be positive, got {workers}")
    episodes = [
        convert_sft_record(record, index, Path(data_root))
        for index, record in enumerate(records)
    ]

    shard_count = min(workers, len(episodes))
    shards: list[list[dict]] = [[] for _ in range(shard_count)]
    for index, episode in enumerate(episodes):
        shards[index % shard_count].append(episode)

    with staged_outputs(shard_dir, selection_summary_path, config_path) as (
        staged_shard_dir,
        staged_selection,
        staged_config,
    ):
        staged_shard_dir.mkdir()
        staged_paths: list[Path] = []
        for shard_index, shard in enumerate(shards):
            path = staged_shard_dir / f"shard{shard_index}.jsonl"
            write_jsonl(path, shard, allow_nan=False)
            staged_paths.append(path)
        validate_rl_paths(staged_paths)

        domain_counts = Counter(
            (str(record["metadata"]["dataset_name"]), str(record["metadata"]["tag"]))
            for record in records
        )
        summary = {
            "jsonl": str(input_path),
            "total_records": len(records),
            "shard_count": shard_count,
            "domain_counts": [
                [source, tag, count]
                for (source, tag), count in domain_counts.items()
            ],
        }
        _write_json(staged_selection, summary)
        _write_json(staged_config, dict(config))

    return shard_count


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--shard-dir", required=True, type=Path)
    parser.add_argument("--selection-summary", required=True, type=Path)
    parser.add_argument("--config-out", required=True, type=Path)
    parser.add_argument("--data-root", required=True, type=Path)
    parser.add_argument("--workers", required=True, type=int)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--ckpt", default="")
    parser.add_argument("--base-model", required=True)
    parser.add_argument("--max-new-tokens", required=True, type=int)
    parser.add_argument("--repetition-penalty", required=True, type=float)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    try:
        records = strict_load_jsonl(args.input)
        config = build_config(
            input_path=args.input,
            ckpt=args.ckpt,
            base_model=args.base_model,
            n_requested=len(records),
            seed=args.seed,
            max_new_tokens=args.max_new_tokens,
            repetition_penalty=args.repetition_penalty,
        )
        shard_count = prepare_eval_shards(
            input_path=args.input,
            records=records,
            shard_dir=args.shard_dir,
            selection_summary_path=args.selection_summary,
            config_path=args.config_out,
            data_root=args.data_root,
            workers=args.workers,
            config=config,
        )
    except (OSError, ValueError) as exc:
        print(f"[prep] ERROR: {exc}", file=sys.stderr)
        return 1
    print(f"[prep] published {shard_count} nonempty shard(s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
