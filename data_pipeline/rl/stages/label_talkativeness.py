"""Label records with their speaking cadence (talkativeness).

The RL pipeline runs this on the candidate pool; ``build_sft_eval`` calls the
two labelers directly for eval clips. For every record:
  1. ``compute_density`` over the turns (RL schema) or annotations (SFT schema),
  2. map the density to a talk level and its [lo, hi] band,
  3. append the level's cadence description to the persona, and
  4. set top-level talk_level / talk_target_lo / talk_target_hi / talk_density_gt.

In RL records the ``[[ Persona ]]`` block of ``system_prompt`` is updated
too (when absent, a block holding only the cadence is appended);
SFT-schema records only get ``active_speaker.persona`` updated. A record
without ``active_speaker`` is treated as RL schema.

Transcripts are never modified. The CLI rewrites the given files in place as
one transaction; re-running replaces the cadence rather than stacking it.
"""

from __future__ import annotations

import argparse
import collections
import json
from pathlib import Path

from data_pipeline.common.files import iter_jsonl, staged_outputs
from proactvl.data.preprocess.talkativeness import (
    LEVELS,
    STRUCT_FIELDS,
    cadence_text,
    compute_density,
    label_for,
    persona_with_cadence,
)
from proactvl.utils.conversations import PERSONA_HEADER

TALK_LEVELS = tuple(name for name, _, _ in LEVELS)


def _is_rl(rec: dict) -> bool:
    return "active_speaker" not in rec


def label_rl_record(rec: dict):
    """Label one RL-schema episode in place; return ``(talk_level, source)``."""
    src = rec.get("source", "") or ""
    task_type = rec.get("task_type", "commentary") or "commentary"
    cadence_task = (
        "slidecast"
        if "slidecast" in src.lower() or task_type == "slidecast"
        else task_type
    )
    seed = rec.get("question_id", "") or ""
    density = compute_density(
        rec.get("turns", []), rec.get("video_begin", 0), rec.get("video_end", 0)
    )
    label = label_for(density, cadence_task, seed)
    persona = rec.get("persona") or ""
    labelled_persona = persona_with_cadence(
        persona, label["talk_level"], cadence_task, seed
    )
    system_prompt = rec.get("system_prompt") or ""
    persona_block = PERSONA_HEADER + persona.strip()
    if persona.strip() and persona_block in system_prompt:
        system_prompt = system_prompt.replace(
            persona_block, PERSONA_HEADER + labelled_persona, 1
        )
    elif labelled_persona:
        cadence = "Speaking cadence: " + cadence_text(
            label["talk_level"], cadence_task, seed
        )
        system_prompt = system_prompt.rstrip() + "\n\n" + PERSONA_HEADER + cadence
    rec["persona"] = labelled_persona
    rec["system_prompt"] = system_prompt
    for key in STRUCT_FIELDS:
        rec[key] = label[key]
    return label["talk_level"], src


def label_sft_record(rec: dict):
    """Label one SFT-schema record in place; return ``(talk_level, source)``."""
    metadata = rec.get("metadata", {}) or {}
    src = metadata.get("dataset_name", "") or ""
    tag = metadata.get("tag", "") or src
    cadence_task = "slidecast" if "slidecast" in (src + " " + tag).lower() else tag
    seed = "%s|%s|%s" % (
        rec.get("video_path", ""),
        rec.get("video_begin", 0),
        rec.get("video_end", 0),
    )
    density = compute_density(
        rec.get("annotations", []), rec.get("video_begin", 0), rec.get("video_end", 0)
    )
    label = label_for(density, cadence_task, seed)
    active_speaker = rec.get("active_speaker", {}) or {}
    active_speaker["persona"] = persona_with_cadence(
        active_speaker.get("persona") or "",
        label["talk_level"],
        cadence_task,
        seed,
    )
    rec["active_speaker"] = active_speaker
    for key in STRUCT_FIELDS:
        rec[key] = label[key]
    return label["talk_level"], src


def _label_file(path: Path, per_src: dict, output: Path | None = None) -> collections.Counter:
    """Label every record of ``path``, writing them to ``output`` unless it is ``None``.

    Returns the talk-level counts and adds them to ``per_src[source]``.
    """
    levels = collections.Counter()
    handle = None if output is None else output.open("x", encoding="utf-8")
    try:
        for record in iter_jsonl(path):
            labeler = label_rl_record if _is_rl(record) else label_sft_record
            level, source = labeler(record)
            levels[level] += 1
            per_src[source][level] += 1
            if handle is not None:
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")
    finally:
        if handle is not None:
            handle.close()
    return levels


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--files", nargs="+", required=True, help="explicit files to label")
    args = parser.parse_args(argv)

    paths = [Path(value) for value in args.files]
    for path in paths:
        if not path.is_file():
            raise FileNotFoundError(f"input file not found: {path}")

    per_src = collections.defaultdict(collections.Counter)
    print(f"[label_talkativeness] dry={args.dry_run}")
    if args.dry_run:
        results = [_label_file(path, per_src) for path in paths]
    else:
        with staged_outputs(*paths) as staged:
            results = [
                _label_file(path, per_src, output) for path, output in zip(paths, staged)
            ]

    status = "planned" if args.dry_run else "published"
    note = "  (dry-run, not written)" if args.dry_run else ""
    print(f"[label_talkativeness] publication={status} files={len(paths)}")
    for path, levels in zip(paths, results):
        print(f"  {path.name:28s} n={sum(levels.values()):6d} {dict(levels)}{note}")

    print("\n=== talk_level distribution by source (across processed files) ===")
    for source in sorted(per_src):
        counts = per_src[source]
        total = sum(counts.values())
        mix = "  ".join(
            f"{level[:4]}={100 * counts[level] / total:4.1f}%" for level in TALK_LEVELS
        )
        print(f"  {source:22s} n={total:6d}  {mix}")


if __name__ == "__main__":
    main()
