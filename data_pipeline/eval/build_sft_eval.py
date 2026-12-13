"""Build the SFT-schema evaluation splits from the standard-format sources.

Outputs in ``--eval-output-dir``, published together:

  * ``test_in_domain.jsonl`` (OpenProact-ID): ``--in-domain-total`` clips split
    equally over the four interaction classes and evenly over each class's
    sources.
  * ``test_ood.jsonl`` (OpenProact-OOD): up to ``--ood-per-source`` clips per
    OOD source.
  * ``eval_manifest.json``: settings, per-source selection reports, and
    output statistics.

Clips are cut with the RL episode builder (20-50 s), converted to per-second
SFT records, cadence-labelled, filtered by ``--awps-max``, and selected by a
seeded hash rank balanced over talk levels. Clips whose time window overlaps
any ``--exclude-jsonl`` clip of the same video are excluded. That is the only separation from training: windows of the same
video that touch or lie next to a train clip are kept, and a train clip's
``history`` may contain text from an eval window.
"""

from __future__ import annotations

import argparse
import hashlib
import heapq
import json
from collections import defaultdict
from pathlib import Path
from typing import Iterable

from data_pipeline.common.duration import DEFAULT_DURATION_POLICY
from data_pipeline.common.files import iter_jsonl, staged_outputs, write_jsonl
from data_pipeline.common.text import AWPS_CAP, check_awps_max
from data_pipeline.eval.build_cocaster import (
    AWPSCapacityError,
    build_cocaster_turns,
    clean_text,
    is_silent,
    repair_boundary_history,
    slice_gt_turns,
    speaker_utterances,
)
from data_pipeline.rl.episode_adapter import to_rl_episode
from data_pipeline.rl.source_contract import (
    IN_DOMAIN_SOURCE_SPECS,
    IN_DOMAIN_SOURCES_BY_CLASS,
    OOD_SOURCE_SPECS,
    SOURCE_CLASSES,
    SOURCE_SPECS,
    SourceSpec,
    require_source_files,
)
from data_pipeline.rl.stages.build_rl_unique_candidate_pool import (
    IntervalIndex,
    build_interval_index,
    canonical_video_uid,
    interval_of,
)
from data_pipeline.rl.stages.label_talkativeness import (
    TALK_LEVELS,
    label_rl_record,
)
from data_pipeline.rl.stages.prepare_data_standard_format import (
    build_episodes,
    default_tag,
    episode_task,
    pick_primary_speaker,
)
from data_pipeline.sft.build_subset import compute_stats, serialize_clip
from proactvl.data.preprocess.talkativeness import STRUCT_FIELDS
from proactvl.eval.peer_timing import CAUSAL_DELAY_SECONDS, SOURCE
from proactvl.utils.constants import DEFAULT_SILENCE_TEXT

# Co-host annotations are written at the second they were spoken; at
# inference they become visible one second later, as in SFT and RL training.
SOURCE_PEER_TIMING = {
    "stored_time_basis": SOURCE,
    "causal_delay_seconds": CAUSAL_DELAY_SECONDS,
}


def _stable_rank(question_id: str, seed: int) -> int:
    digest = hashlib.sha256(f"{seed}|{question_id}".encode("utf-8")).digest()
    return int.from_bytes(digest, "big")


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def summarize_awps(records: Iterable[dict], awps_cap: int) -> dict[str, int]:
    """Return the cap, the maximum words in any second, and the number of records above the cap."""
    maximum = violating_records = 0
    for record in records:
        metadata = record.get("metadata") or {}
        dataset = metadata.get("dataset_name")
        stats = compute_stats(record, dataset)
        if stats is None:
            raise ValueError(f"cannot compute SFT stats for {record.get('question_id')}")
        maximum = max(maximum, stats.max_wps)
        violating_records += stats.max_wps > awps_cap
    return {
        "cap": awps_cap,
        "max_wps": maximum,
        "violation_records": violating_records,
    }


def _tag_for(spec: SourceSpec, source_record: dict) -> str:
    """``Slidecast`` for synth_slidecast, else ``metadata.tag``, else ``default_tag``."""
    if spec.source == "synth_slidecast":
        return "Slidecast"
    metadata = source_record.get("metadata") or {}
    tag = metadata.get("tag")
    if isinstance(tag, str) and tag.strip():
        return tag.strip()
    return default_tag(spec.task)


def _speaker_map(source_record: dict) -> tuple[str, dict[str, list[tuple[float, float, str]]]]:
    """Return the active speaker (``SPEAKER_00`` for records without a ``speakers``
    map) and every speaker's utterances in the record."""
    active, _ = pick_primary_speaker(source_record)
    return active or "SPEAKER_00", speaker_utterances(source_record)


def episode_to_sft(
    episode: dict,
    source_record: dict,
    spec: SourceSpec,
    active_speaker: str,
    speaker_utterances: dict[str, list[tuple[float, float, str]]],
    *,
    awps_cap: int = AWPS_CAP,
) -> dict:
    """Convert one cadence-labelled RL episode into a per-second SFT-schema eval record.

    The record has one assistant annotation per second (``DEFAULT_SILENCE_TEXT``
    when silent), one-second user ``query`` annotations, co-host annotations,
    the episode ``history`` (with boundary repair), the talk-level fields,
    and ``_sft`` statistics. Raises ``AWPSCapacityError`` if a turn cannot be
    sliced within ``awps_cap``.
    """

    begin = int(episode["video_begin"])
    end = int(episode["video_end"])
    if end <= begin:
        raise ValueError(f"{episode.get('question_id')} has an empty window")

    sliced_turns = slice_gt_turns(episode.get("turns") or [], max_words=awps_cap)
    assistant_by_second: dict[int, list[str]] = defaultdict(list)
    for turn in sliced_turns:
        second = int(turn["start"])
        if begin <= second < end:
            text = clean_text(turn.get("ground_truth") or "")
            if text and not is_silent(text):
                assistant_by_second[second].append(text)

    working = dict(episode)
    working["turns"] = sliced_turns
    # Guidance episodes supervise every speaker's annotations (see
    # ``build_episodes``), so no speaker is a co-host there; feeding them back
    # as co-host input would show the model its own targets.
    if episode.get("task_type") == "guidance":
        cohosts = []
    else:
        cohosts = sorted(speaker for speaker in speaker_utterances if speaker != active_speaker)
    cocaster_turns = []
    if cohosts:
        cocaster_turns = build_cocaster_turns(working, cohosts, speaker_utterances)
        repair_boundary_history(working, cohosts, speaker_utterances)

    annotations: list[dict] = []
    for query in episode.get("queries") or []:
        text = clean_text(query.get("query") or "")
        try:
            second = int(query["start_sec"])
        except (KeyError, TypeError, ValueError):
            continue
        if text and begin <= second < end:
            annotations.append({
                "query": text,
                "speaker": "user",
                "role": "user",
                "start": second,
                "end": second + 1,
            })
    if not any("query" in annotation for annotation in annotations):
        query = clean_text(episode.get("query") or "")
        if query:
            annotations.append({
                "query": query,
                "speaker": "user",
                "role": "user",
                "start": begin,
                "end": begin + 1,
            })

    for turn in cocaster_turns:
        second = int(turn["start"])
        if begin <= second < end:
            annotations.append({
                "role": "user",
                "speaker": turn["speaker"],
                "start": second,
                "end": second + 1,
                "text": turn["text"],
            })

    for second in range(begin, end):
        text = " ".join(assistant_by_second.get(second, ())).strip()
        annotations.append({
            "role": "assistant",
            "speaker": active_speaker,
            "start": second,
            "end": second + 1,
            "text": text or DEFAULT_SILENCE_TEXT,
        })

    annotations.sort(
        key=lambda annotation: (
            annotation["start"],
            annotation["end"],
            1 if annotation.get("role") == "assistant" else 0,
            annotation.get("speaker", ""),
        )
    )
    metadata = {
        "tag": _tag_for(spec, source_record),
        "dataset_name": spec.source,
        "imported_question_id": episode["question_id"],
    }
    output = {
        "question_id": episode["question_id"],
        "video_path": episode["video_path"],
        "video_begin": begin,
        "video_end": end,
        "active_speaker": {
            "name": active_speaker,
            "persona": episode.get("persona") or "",
        },
        "metadata": metadata,
        "annotations": annotations,
        "history": working.get("history") or "",
        "peer_timing": dict(SOURCE_PEER_TIMING),
    }
    for key in STRUCT_FIELDS:
        output[key] = episode[key]

    stats = compute_stats(output, spec.source)
    if stats is None:
        raise ValueError(f"cannot compute SFT stats for {episode['question_id']}")
    return serialize_clip(stats, spec.source)


class RankedBuckets:
    """Keep the ``capacity_per_level`` lowest-ranked records of each talk level."""

    def __init__(self, capacity_per_level: int):
        self.capacity = capacity_per_level
        self._heaps: dict[str, list[tuple[int, int, dict]]] = defaultdict(list)
        self._sequence = 0

    def add(self, record: dict, rank: int) -> None:
        level = record["talk_level"]
        entry = (-rank, self._sequence, record)
        self._sequence += 1
        heap = self._heaps[level]
        heapq.heappush(heap, entry)
        if len(heap) > self.capacity:
            heapq.heappop(heap)

    def records(self) -> dict[str, list[tuple[int, dict]]]:
        return {
            level: sorted((-negative_rank, record) for negative_rank, _, record in heap)
            for level, heap in self._heaps.items()
        }

    def __len__(self) -> int:
        return sum(len(heap) for heap in self._heaps.values())


def _allocate(total: int, keys: tuple[str, ...]) -> dict[str, int]:
    """Split ``total`` evenly over ``keys``; earlier keys get the remainder."""
    if total < 0:
        raise ValueError("allocation total must be nonnegative")
    if not keys:
        raise ValueError("allocation requires at least one key")
    base, remainder = divmod(total, len(keys))
    return {
        key: base + int(index < remainder)
        for index, key in enumerate(keys)
    }


def in_domain_quotas(total: int) -> tuple[dict[str, int], dict[str, int]]:
    """Allocate an exact 1:1:1:1 class total, then balance within each class."""

    if total <= 0:
        raise ValueError("--in-domain-total must be positive")
    if total % len(SOURCE_CLASSES):
        raise ValueError(
            f"--in-domain-total must be divisible by {len(SOURCE_CLASSES)} source classes"
        )
    class_quotas = _allocate(total, SOURCE_CLASSES)
    source_quotas: dict[str, int] = {}
    for source_class in SOURCE_CLASSES:
        source_quotas.update(
            _allocate(
                class_quotas[source_class],
                IN_DOMAIN_SOURCES_BY_CLASS[source_class],
            )
        )
    return class_quotas, source_quotas


def select_stratified(buckets: RankedBuckets, target: int) -> list[dict]:
    """Take an even share of ``target`` from each talk level by rank, fill any
    shortfall with the best remaining ranks, and return the records sorted by rank."""
    by_level = buckets.records()
    quotas = _allocate(target, TALK_LEVELS)
    selected: list[tuple[int, dict]] = []
    leftovers: list[tuple[int, dict]] = []
    for level in TALK_LEVELS:
        rows = by_level.get(level, [])
        selected.extend(rows[: quotas[level]])
        leftovers.extend(rows[quotas[level] :])
    if len(selected) < target:
        leftovers.sort(key=lambda item: item[0])
        selected.extend(leftovers[: target - len(selected)])
    selected.sort(key=lambda item: item[0])
    return [record for _, record in selected[:target]]


def _build_source_pool(
    spec: SourceSpec,
    *,
    source_root: Path,
    data_root: Path,
    target: int,
    seed: int,
    train_index: IntervalIndex,
    awps_cap: int,
    allow_short: bool = False,
    capacity: int | None = None,
) -> tuple[list[dict], dict, RankedBuckets]:
    """Select ``target`` eval clips of one source and return them with a summary
    and the ranked candidate buckets.

    The buckets keep up to ``capacity`` (default ``target``) candidates per talk
    level, so :func:`select_stratified` can later take up to ``capacity`` clips
    from them; a larger capacity does not change the clips chosen for
    ``target``. Raises ``ValueError`` when fewer are eligible, unless
    ``allow_short``.
    """
    path = require_source_files(source_root, sources=[spec.source])[spec.source]

    buckets = RankedBuckets(max(1, target, capacity or 0))
    source_records = episodes_seen = eligible_episodes = 0
    capacity_rejected = aggregate_rejected = 0
    observed_max_wps = 0
    for record_index, source_record in enumerate(iter_jsonl(path)):
        active_speaker, speaker_utterances = _speaker_map(source_record)
        episodes = build_episodes(
            source_record,
            episode_task(spec),
            spec.source_dir,
            data_root=data_root,
        )
        source_records += 1
        for local_index, raw_episode in enumerate(episodes):
            query_index = record_index * 1000 + local_index
            episode = to_rl_episode(raw_episode, query_idx=query_index)
            if episode.get("source") != spec.source:
                raise ValueError(
                    f"{path} emitted source={episode.get('source')!r}; expected {spec.source!r}"
                )
            interval = interval_of(episode)
            if interval is None:
                continue
            uid = canonical_video_uid(episode)
            if train_index.find_overlap(uid, *interval) is not None:
                continue
            label_rl_record(episode)
            episodes_seen += 1
            try:
                projected = episode_to_sft(
                    episode,
                    source_record,
                    spec,
                    active_speaker,
                    speaker_utterances,
                    awps_cap=awps_cap,
                )
            except AWPSCapacityError:
                capacity_rejected += 1
                continue
            stats = compute_stats(projected, spec.source)
            if stats is None:
                raise ValueError(
                    f"cannot compute SFT stats for {projected.get('question_id')}"
                )
            observed_max_wps = max(observed_max_wps, stats.max_wps)
            if stats.max_wps > awps_cap:
                aggregate_rejected += 1
                continue
            eligible_episodes += 1
            rank = _stable_rank(projected["question_id"], seed)
            buckets.add(projected, rank)

    selected = select_stratified(buckets, target)
    if len(selected) < target and not allow_short:
        raise ValueError(
            f"source {spec.source} has only {len(selected)} eligible episodes; target={target}"
        )
    summary = {
        "source": spec.source,
        "task": spec.task,
        "source_records": source_records,
        "episodes_available": episodes_seen,
        "awps_eligible": eligible_episodes,
        "awps_capacity_rejected": capacity_rejected,
        "awps_aggregate_rejected": aggregate_rejected,
        "awps_rejected": capacity_rejected + aggregate_rejected,
        "awps_observed_max": observed_max_wps,
        "retained_candidates": len(buckets),
        "selected": len(selected),
        "selected_awps": summarize_awps(selected, awps_cap),
        "selected_talk_levels": _counts(selected, lambda record: record["talk_level"]),
        "paths": [str(path)],
    }
    return selected, summary, buckets


def rebalance_class(
    quotas: dict[str, int],
    available: dict[str, int],
) -> dict[str, int]:
    """Move the shortfall of sources with fewer than ``quotas`` available clips
    onto the other sources of the same class, in source order.

    Returns the per-source targets; they equal ``quotas`` when no source is
    short. Raises ``ValueError`` when the class as a whole is short.
    """
    targets = {source: min(quota, available[source]) for source, quota in quotas.items()}
    deficit = sum(quotas.values()) - sum(targets.values())
    for source in quotas:
        if deficit <= 0:
            break
        extra = min(deficit, available[source] - targets[source])
        targets[source] += extra
        deficit -= extra
    if deficit > 0:
        raise ValueError(
            "in-domain eval class is short of eligible episodes "
            f"(missing {deficit}): quotas={quotas} available={available}. "
            "Lower --in-domain-total, or leave more episodes out of RL train."
        )
    return targets


def _counts(records: Iterable[dict], key) -> dict[str, int]:
    """Count ``str(key(record))`` values, sorted by key."""
    counts: dict[str, int] = defaultdict(int)
    for record in records:
        counts[str(key(record))] += 1
    return dict(sorted(counts.items()))


def validate_records(
    records: list[dict],
    *,
    label: str,
    expected_sources: set[str],
    awps_cap: int = AWPS_CAP,
) -> None:
    """Raise ``ValueError`` unless every clip record meets the eval clip schema."""
    if not records:
        raise ValueError(f"{label} is empty")
    seen: set[str] = set()
    actual_sources: set[str] = set()
    for index, record in enumerate(records):
        prefix = f"{label}[{index}]"
        question_id = record.get("question_id")
        if not isinstance(question_id, str) or not question_id:
            raise ValueError(f"{prefix} has no question_id")
        if question_id in seen:
            raise ValueError(f"{prefix} duplicates question_id={question_id}")
        seen.add(question_id)
        metadata = record.get("metadata")
        if not isinstance(metadata, dict):
            raise ValueError(f"{prefix} has no metadata")
        source = metadata.get("dataset_name")
        actual_sources.add(source)
        begin, end = record.get("video_begin"), record.get("video_end")
        if (
            not isinstance(begin, int)
            or not isinstance(end, int)
            or not DEFAULT_DURATION_POLICY.accepts_episode(record)
        ):
            raise ValueError(
                f"{prefix} violates the {DEFAULT_DURATION_POLICY.min_seconds}-"
                f"{DEFAULT_DURATION_POLICY.max_seconds} second duration contract"
            )
        active = record.get("active_speaker")
        if not isinstance(active, dict) or not active.get("name"):
            raise ValueError(f"{prefix} has no active speaker")
        annotations = record.get("annotations")
        if not isinstance(annotations, list) or not annotations:
            raise ValueError(f"{prefix} has no annotations")
        assistant_seconds = set()
        previous = None
        for annotation in annotations:
            start, stop = annotation.get("start"), annotation.get("end")
            if not isinstance(start, int) or not isinstance(stop, int):
                raise ValueError(f"{prefix} has non-integer annotation time")
            if start < begin or stop != start + 1 or stop > end:
                raise ValueError(f"{prefix} has annotation outside the window")
            order = (start, stop, 1 if annotation.get("role") == "assistant" else 0)
            if previous is not None and order < previous:
                raise ValueError(f"{prefix} annotations are not chronological")
            previous = order
            if annotation.get("role") == "assistant":
                assistant_seconds.add(start)
        if assistant_seconds != set(range(begin, end)):
            raise ValueError(f"{prefix} lacks one assistant annotation per second")
        if record.get("talk_level") not in TALK_LEVELS:
            raise ValueError(f"{prefix} has invalid talk_level")
        stored_stats = record.get("_sft")
        if not isinstance(stored_stats, dict):
            raise ValueError(f"{prefix} has no _sft statistics")
        recomputed = compute_stats(record, source)
        if recomputed is None:
            raise ValueError(f"{prefix} has invalid SFT statistics")
        expected_stats = serialize_clip(recomputed, source)["_sft"]
        if stored_stats != expected_stats:
            raise ValueError(f"{prefix} has stale _sft statistics")
        if recomputed.max_wps > awps_cap:
            raise ValueError(
                f"{prefix} max_wps={recomputed.max_wps} exceeds cap={awps_cap}"
            )
    if actual_sources != expected_sources:
        raise ValueError(
            f"{label} source mismatch: expected={sorted(expected_sources)} actual={sorted(actual_sources)}"
        )


def build(args: argparse.Namespace) -> dict:
    source_root = args.source_root.resolve()
    data_root = args.data_root.resolve()
    in_class_quotas, in_source_quotas = in_domain_quotas(args.in_domain_total)
    exclude_paths = [path.resolve() for path in args.exclude_jsonl]
    for path in exclude_paths:
        if not path.is_file() or path.stat().st_size == 0:
            raise FileNotFoundError(f"missing or empty training JSONL to exclude: {path}")
    train_index = build_interval_index(exclude_paths, sft=None)

    in_domain: list[dict] = []
    in_summary = []
    selected_quotas: dict[str, int] = {}
    for source_class in SOURCE_CLASSES:
        class_specs = [
            spec for spec in IN_DOMAIN_SOURCE_SPECS if spec.source_class == source_class
        ]
        pools = {}
        for spec in class_specs:
            _, summary, buckets = _build_source_pool(
                spec,
                source_root=source_root,
                data_root=data_root,
                target=in_source_quotas[spec.source],
                seed=args.seed,
                train_index=train_index,
                awps_cap=args.awps_max,
                allow_short=True,
                capacity=in_class_quotas[source_class],
            )
            pools[spec.source] = (spec, summary, buckets)
        quotas = {spec.source: in_source_quotas[spec.source] for spec in class_specs}
        available = {
            source: len(select_stratified(buckets, in_class_quotas[source_class]))
            for source, (_, _, buckets) in pools.items()
        }
        targets = rebalance_class(quotas, available)
        for source, (spec, summary, buckets) in pools.items():
            selected = select_stratified(buckets, targets[source])
            summary["source_class"] = spec.source_class
            summary["quota"] = quotas[source]
            summary["selected"] = len(selected)
            summary["selected_awps"] = summarize_awps(selected, args.awps_max)
            summary["selected_talk_levels"] = _counts(
                selected, lambda record: record["talk_level"]
            )
            selected_quotas[source] = targets[source]
            in_domain.extend(selected)
            in_summary.append(summary)
            note = "" if targets[source] == quotas[source] else f" (quota {quotas[source]})"
            print(
                f"[in-domain] {spec.source:16s} available={summary['episodes_available']:5d} "
                f"selected={len(selected):3d}{note} levels={summary['selected_talk_levels']}"
            )

    ood: list[dict] = []
    ood_summary = []
    for spec in OOD_SOURCE_SPECS:
        selected, summary, _ = _build_source_pool(
            spec,
            source_root=source_root,
            data_root=data_root,
            target=args.ood_per_source,
            seed=args.seed,
            train_index=train_index,
            awps_cap=args.awps_max,
            allow_short=True,
        )
        ood.extend(selected)
        ood_summary.append(summary)
        print(
            f"[ood]       {spec.source:16s} available={summary['episodes_available']:5d} "
            f"selected={len(selected):3d} levels={summary['selected_talk_levels']}"
        )

    in_domain.sort(key=lambda record: _stable_rank(record["question_id"], args.seed + 1))
    ood.sort(key=lambda record: _stable_rank(record["question_id"], args.seed + 1))

    ood_names = {spec.source for spec in OOD_SOURCE_SPECS}
    validate_records(
        in_domain,
        label="test_in_domain",
        expected_sources={source for source, target in selected_quotas.items() if target > 0},
        awps_cap=args.awps_max,
    )
    validate_records(
        ood,
        label="test_ood",
        expected_sources=ood_names,
        awps_cap=args.awps_max,
    )
    source_counts = _counts(
        in_domain, lambda record: record["metadata"]["dataset_name"]
    )
    expected_counts = {source: n for source, n in sorted(selected_quotas.items()) if n > 0}
    if source_counts != expected_counts:
        raise ValueError(
            f"in-domain source counts mismatch: actual={source_counts} "
            f"expected={expected_counts}"
        )
    class_counts = _counts(
        in_domain,
        lambda record: SOURCE_SPECS[
            record["metadata"]["dataset_name"]
        ].source_class,
    )
    if class_counts != dict(sorted(in_class_quotas.items())):
        raise ValueError(
            f"in-domain class counts mismatch: actual={class_counts} "
            f"expected={dict(sorted(in_class_quotas.items()))}"
        )

    manifest = {
        "schema": "proactvl_sft_eval",
        "source_root": str(source_root),
        "excluded_train": [
            {"path": str(path), "sha256": _sha256_file(path)}
            for path in exclude_paths
        ],
        "excluded_train_videos": train_index.video_count,
        "excluded_train_intervals": train_index.interval_count,
        "seed": args.seed,
        "settings": {
            "in_domain_total": args.in_domain_total,
            "in_domain_class_quotas": in_class_quotas,
            "in_domain_source_quotas": in_source_quotas,
            "in_domain_source_targets": selected_quotas,
            "ood_per_source_cap": args.ood_per_source,
            "awps_max": args.awps_max,
            "awps_policy": {
                "clip_records": "filter_before_selection",
            },
            "duration_seconds": {
                "clip_minimum": DEFAULT_DURATION_POLICY.min_seconds,
                "clip_maximum": DEFAULT_DURATION_POLICY.max_seconds,
            },
        },
        "outputs": {
            "test_in_domain": {
                "rows": len(in_domain),
                "source_classes": class_counts,
                "sources": source_counts,
                "talk_levels": _counts(in_domain, lambda record: record["talk_level"]),
                "awps": summarize_awps(in_domain, args.awps_max),
            },
            "test_ood": {
                "rows": len(ood),
                "sources": _counts(ood, lambda record: record["metadata"]["dataset_name"]),
                "talk_levels": _counts(ood, lambda record: record["talk_level"]),
                "awps": summarize_awps(ood, args.awps_max),
            },
        },
        "in_domain_sources": in_summary,
        "ood_sources": ood_summary,
    }
    if args.dry_run:
        print(json.dumps(manifest["outputs"], ensure_ascii=False, indent=2))
        return manifest

    outputs = [
        args.eval_output_dir / name
        for name in (
            "test_in_domain.jsonl",
            "test_ood.jsonl",
            "eval_manifest.json",
        )
    ]
    with staged_outputs(
        *outputs, stage_dir=args.workspace_root or args.eval_output_dir.parent
    ) as (staged_in, staged_ood, staged_manifest):
        write_jsonl(staged_in, in_domain, allow_nan=False)
        write_jsonl(staged_ood, ood, allow_nan=False)
        staged_manifest.write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
            encoding="utf-8",
        )
    print(f"[published] {args.eval_output_dir}")
    return manifest


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument(
        "--data-root", type=Path, required=True,
        help="Video root; record video_path values are resolved as "
             "<data-root>/<video_path> unless already absolute.",
    )
    parser.add_argument(
        "--exclude-jsonl",
        dest="exclude_jsonl",
        type=Path,
        action="append",
        required=True,
        help="Training JSONL whose temporal intervals must not overlap any eval "
             "clip (repeatable; pass the SFT and RL train files). RL- and "
             "SFT-schema rows are both accepted.",
    )
    parser.add_argument("--eval-output-dir", type=Path, required=True)
    parser.add_argument(
        "--workspace-root",
        type=Path,
        help="Directory for the staged outputs before they are published; must be "
             "on the same filesystem as --eval-output-dir (default: its parent).",
    )
    parser.add_argument(
        "--in-domain-total", type=int, required=True,
        help="Total in-domain clips, split 1:1:1:1 across the four interaction "
             "classes (so it must be divisible by 4) and evenly across sources "
             "within a class.",
    )
    parser.add_argument(
        "--ood-per-source", type=int, required=True,
        help="Maximum OOD clips per OOD source.",
    )
    parser.add_argument(
        "--awps-max", type=int, default=AWPS_CAP,
        help=f"Maximum assistant words in any one second of a clip (1 to {AWPS_CAP}; "
             "default: %(default)s).",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--dry-run", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        in_domain_quotas(args.in_domain_total)
    except ValueError as exc:
        parser.error(str(exc))
    if args.ood_per_source <= 0:
        parser.error("--ood-per-source must be positive")
    try:
        check_awps_max(args.awps_max)
    except ValueError as exc:
        parser.error(str(exc))
    build(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
