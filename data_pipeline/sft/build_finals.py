"""Cut every in-domain standard-format source into ``<output-dir>/<source>_final_train.jsonl`` clips.

Each source's records must name the source in ``metadata.dataset_name``. They
are put on an integer timeline (``clip_builder.normalize_standard_record_timing``,
which also drops ``active: false`` annotations),
cut into clips by ``clip_builder``, and every clip is validated. All files
are published together once every source succeeds.
"""

from __future__ import annotations

import argparse
import tempfile
from pathlib import Path
from typing import Any, Mapping, Sequence

from data_pipeline.common.files import read_jsonl, staged_outputs, write_jsonl
from data_pipeline.rl.source_contract import IN_DOMAIN_SOURCES, require_source_files
from data_pipeline.sft.clip_builder import (
    PEER_TIMING,
    normalize_standard_record_timing,
    split_clips,
    split_speakers_user_query,
    split_text_into_seconds,
)
from proactvl.utils.constants import DEFAULT_SILENCE_TEXT

DEFAULT_CLIP_DURATION = 36
DEFAULT_CLIP_OVERLAP = 18


def parse_clip_override(value: str) -> tuple[str, tuple[int, int]]:
    """Parse ``DATASET=SECONDS[:OVERLAP]``; overlap defaults to half the clip."""
    if "=" not in value:
        raise argparse.ArgumentTypeError(
            "--clip-duration-for expects DATASET=SECONDS[:OVERLAP]"
        )
    dataset, raw = value.split("=", 1)
    dataset = dataset.strip()
    if not dataset:
        raise argparse.ArgumentTypeError(f"missing dataset name in {value!r}")
    duration_text, _, overlap_text = raw.partition(":")
    try:
        duration = int(duration_text)
        overlap = int(overlap_text) if overlap_text else duration // 2
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"invalid clip setting {value!r}") from exc
    if duration <= 0 or not 0 <= overlap < duration:
        raise argparse.ArgumentTypeError(
            f"{dataset}: clip settings require 0 <= overlap < duration"
        )
    return dataset, (duration, overlap)


def add_clip_arguments(parser: argparse.ArgumentParser) -> None:
    """Add ``--clip-duration``, ``--clip-overlap``, and ``--clip-duration-for``."""
    parser.add_argument(
        "--clip-duration", type=int, default=DEFAULT_CLIP_DURATION,
        help="Clip window in seconds for every source without a "
             "--clip-duration-for entry (default: %(default)s).",
    )
    parser.add_argument(
        "--clip-overlap", type=int, default=DEFAULT_CLIP_OVERLAP,
        help="Overlap in seconds between consecutive default clips "
             "(default: %(default)s).",
    )
    parser.add_argument(
        "--clip-duration-for", type=parse_clip_override, action="append",
        default=[], metavar="DATASET=SECONDS[:OVERLAP]",
        help="Per-source clip window overriding --clip-duration (repeatable). "
             "OVERLAP defaults to SECONDS // 2.",
    )


def clip_overrides_from_args(
    parser: argparse.ArgumentParser, args: argparse.Namespace
) -> dict[str, tuple[int, int]]:
    """Validate the clip arguments and return ``{source: (duration, overlap)}``."""
    if args.clip_duration <= 0 or not 0 <= args.clip_overlap < args.clip_duration:
        parser.error("clip settings require 0 <= overlap < duration")
    overrides = dict(args.clip_duration_for)
    if len(overrides) != len(args.clip_duration_for):
        parser.error("--clip-duration-for dataset names must be unique")
    unknown = sorted(set(overrides) - set(IN_DOMAIN_SOURCES))
    if unknown:
        parser.error("--clip-duration-for names unknown sources: " + ", ".join(unknown))
    return overrides


def _is_integer(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _validate_clip(record: dict[str, Any], *, label: str) -> None:
    """Raise ``ValueError`` unless the clip has integer bounds, chronological
    in-clip annotations, the expected ``peer_timing``, and no second where the
    active speaker is both silent and speaking."""
    video_path = record.get("video_path")
    annotations = record.get("annotations")
    active_speaker = record.get("active_speaker")
    begin = record.get("video_begin")
    end = record.get("video_end")
    duration = record.get("video_duration")
    if not all(_is_integer(value) for value in (begin, end, duration)):
        raise ValueError(f"{label} has non-integer clip boundaries")
    if not isinstance(video_path, str) or not video_path.strip():
        raise ValueError(f"{label} has no video_path")
    if end <= begin or duration != end - begin:
        raise ValueError(f"{label} has an invalid clip span")
    if not isinstance(annotations, list) or not annotations:
        raise ValueError(f"{label} has no annotations")
    if not isinstance(active_speaker, dict):
        raise ValueError(f"{label} has no active_speaker object")
    if record.get("peer_timing") != PEER_TIMING:
        raise ValueError(
            f"{label} has invalid peer_timing; expected {PEER_TIMING!r}"
        )

    active_name = active_speaker.get("name")
    active_slot_texts: dict[int, set[str]] = {}
    previous_key = None
    for index, annotation in enumerate(annotations):
        if not isinstance(annotation, dict):
            raise ValueError(f"{label} annotation {index} is not an object")
        start = annotation.get("start")
        stop = annotation.get("end")
        if not _is_integer(start) or not _is_integer(stop):
            raise ValueError(f"{label} annotation {index} has non-integer timestamps")
        if start < begin or stop <= start or stop > end:
            raise ValueError(f"{label} annotation {index} is outside the clip")
        key = (start, stop, 1 if annotation.get("role") == "assistant" else 0)
        if previous_key is not None and key < previous_key:
            raise ValueError(f"{label} annotations are not chronological at {index}")
        previous_key = key

        if (
            annotation.get("role") == "assistant"
            and annotation.get("speaker") == active_name
        ):
            active_slot_texts.setdefault(start, set()).add(annotation.get("text", ""))

    for slot, texts in active_slot_texts.items():
        if DEFAULT_SILENCE_TEXT in texts and any(
            text != DEFAULT_SILENCE_TEXT for text in texts
        ):
            raise ValueError(
                f"{label} active assistant is both spoken and silent at slot {slot}"
            )


def _validate_record_provenance(
    record: dict[str, Any],
    *,
    dataset: str,
    label: str,
) -> None:
    metadata = record.get("metadata")
    if not isinstance(metadata, dict):
        raise ValueError(f"{label} has no metadata object")
    dataset_name = metadata.get("dataset_name")
    if dataset_name != dataset:
        raise ValueError(
            f"{label} metadata.dataset_name must be {dataset!r}, got {dataset_name!r}"
        )


def build_one_split(
    *,
    dataset: str,
    source: Path,
    workspace: Path,
    clip_duration: int,
    clip_overlap: int,
    min_duration: int,
    history_duration: int,
) -> list[dict[str, Any]]:
    """Return the validated clips of one source, using ``workspace`` for intermediate files."""
    canonical = workspace / f"{dataset}_standard_format.jsonl"
    normalized_records = []
    source_records = read_jsonl(source)
    if not source_records:
        raise ValueError(f"input is empty: {source}")
    for index, record in enumerate(source_records, start=1):
        label = f"{source}:{index}"
        _validate_record_provenance(record, dataset=dataset, label=label)
        try:
            normalized_records.append(normalize_standard_record_timing(record))
        except ValueError as exc:
            raise ValueError(f"invalid timing at {label}: {exc}") from exc
    write_jsonl(canonical, normalized_records, allow_nan=False)
    split_speakers = canonical.with_name(canonical.name.replace("standard_format", "split_speakers"))
    split_text = split_speakers.with_name(split_speakers.name.replace("split_speakers", "split_text"))
    split_speakers_user_query(str(canonical), str(split_speakers))
    split_text_into_seconds(str(split_speakers), str(split_text))

    clips = split_text.with_name(
        split_text.name.replace(
            "split_text", f"split_clips_{clip_duration}s_overlap{clip_overlap}s"
        )
    )
    split_clips(
        str(split_text),
        str(clips),
        clip_duration,
        clip_overlap,
        min_duration,
        history_duration,
    )
    records = read_jsonl(clips)
    for index, record in enumerate(records):
        _validate_clip(record, label=f"{dataset}:{source.name}:{index}")
    if not records:
        raise ValueError(f"clip generation produced no records for {source}")
    return records


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--output-dir", required=True, type=Path)
    add_clip_arguments(parser)
    parser.add_argument("--min-duration", type=int, default=18,
                        help="Skip clips shorter than this many seconds.")
    parser.add_argument("--history-duration", type=int, default=60,
                        help="Seconds before a clip rendered into its history.")
    parser.add_argument("--dry-run", action="store_true")
    return parser


SourceJob = tuple[str, Path, Path]


def generate_finals(
    *,
    sources: Sequence[SourceJob],
    output_dir: Path,
    clip_duration: int,
    clip_overlap: int,
    min_duration: int,
    history_duration: int,
    clip_overrides: Mapping[str, tuple[int, int]] | None = None,
) -> int:
    """Build every source in a staging directory, then publish all finals together.

    ``sources`` must cover exactly the in-domain sources; ``clip_overrides``
    maps a source to its own ``(clip_duration, clip_overlap)``.
    """

    prepared = sorted(dataset for dataset, _, _ in sources)
    if prepared != sorted(IN_DOMAIN_SOURCES):
        raise ValueError(
            f"finals generation must cover exactly the {len(IN_DOMAIN_SOURCES)} "
            "in-domain train sources"
        )
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(
        prefix=f".{output_dir.name}.finals.", dir=output_dir.parent
    ) as work_root, staged_outputs(
        *(destination for _, _, destination in sources)
    ) as staged_paths:
        for (dataset, source, _), staged in zip(sources, staged_paths):
            workspace = Path(work_root) / dataset
            workspace.mkdir()
            duration, overlap = (clip_overrides or {}).get(
                dataset, (clip_duration, clip_overlap)
            )
            records = build_one_split(
                dataset=dataset,
                source=source,
                workspace=workspace,
                clip_duration=duration,
                clip_overlap=overlap,
                min_duration=min_duration,
                history_duration=history_duration,
            )
            write_jsonl(staged, records, allow_nan=False)
            print(
                f"[prepared] {dataset}:train clips={len(records)} "
                f"clip={duration}s overlap={overlap}s"
            )
    return len(sources)


def _source_jobs(source_root: Path, output_dir: Path) -> list[SourceJob]:
    jobs: list[SourceJob] = []
    for dataset, source in require_source_files(source_root).items():
        destination = output_dir / f"{dataset}_final_train.jsonl"
        if source.resolve() == destination.resolve():
            raise ValueError(f"source and destination alias: {source}")
        jobs.append((dataset, source, destination))
    return jobs


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    clip_overrides = clip_overrides_from_args(parser, args)
    if args.min_duration <= 0 or args.history_duration < 0:
        parser.error("duration settings must be non-negative and min-duration positive")

    try:
        sources = _source_jobs(args.source_root, args.output_dir)
    except (FileNotFoundError, ValueError) as exc:
        parser.error(str(exc))

    for dataset, source, destination in sources:
        prefix = "[dry-run] " if args.dry_run else ""
        duration, overlap = clip_overrides.get(
            dataset, (args.clip_duration, args.clip_overlap)
        )
        print(
            f"{prefix}{dataset}:train clip={duration}s overlap={overlap}s "
            f"{source} -> {destination}"
        )
    if args.dry_run:
        return 0

    published = generate_finals(
        sources=sources,
        output_dir=args.output_dir,
        clip_duration=args.clip_duration,
        clip_overlap=args.clip_overlap,
        min_duration=args.min_duration,
        history_duration=args.history_duration,
        clip_overrides=clip_overrides,
    )
    print(f"[published] {published} final files -> {args.output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
