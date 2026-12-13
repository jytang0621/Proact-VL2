"""Build the SFT train split from standard-format annotations."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from data_pipeline.common.pipeline import execute_plan
from data_pipeline.sft.build_finals import add_clip_arguments, clip_overrides_from_args
from data_pipeline.sft.pipeline import DEFAULT_TARGET_TRAIN, build_plan


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument(
        "--exclude-jsonl", type=Path, action="append", default=[],
        help="JSONL whose videos must not appear in SFT, e.g. externally held-out "
             "data (repeatable). Nothing is excluded implicitly.",
    )
    parser.add_argument("--python", default=sys.executable)
    parser.add_argument("--target-train", type=int, default=DEFAULT_TARGET_TRAIN)
    add_clip_arguments(parser)
    parser.add_argument("--dry-run", action="store_true", help="Print the plan without running it.")
    parser.add_argument("--no-publish", action="store_true",
                        help="Leave the outputs in the staging directory.")
    parser.add_argument("--keep-staging", action="store_true",
                        help="Keep the staging directory if a stage fails (it is always "
                             "kept once at least one stage has completed).")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    clip_overrides = clip_overrides_from_args(parser, args)
    try:
        plan = build_plan(
            repo_root=Path(__file__).resolve().parents[2],
            source_root=args.source_root,
            output_root=args.output_root,
            exclude_jsonl=args.exclude_jsonl,
            python=args.python,
            target_train=args.target_train,
            clip_duration=args.clip_duration,
            clip_overlap=args.clip_overlap,
            clip_overrides=clip_overrides,
            publish=not args.no_publish,
        )
    except (FileNotFoundError, ValueError) as exc:
        raise SystemExit(str(exc)) from exc
    manifest = execute_plan(plan, dry_run=args.dry_run, keep_staging=args.keep_staging)
    print(json.dumps(manifest, indent=2, sort_keys=True))
    if not args.dry_run and not plan.publish:
        print(f"[sft] not published; outputs are in {plan.staging_root}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
