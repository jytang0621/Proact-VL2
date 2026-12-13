"""Build the RL train split (and optionally the eval splits) from standard-format annotations."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from data_pipeline.common.pipeline import execute_plan
from data_pipeline.common.text import AWPS_CAP
from data_pipeline.rl.pipeline import STAGE_NAMES, build_plan


def _stage_list(value: str) -> list[str]:
    return [item.strip() for item in value.split(",") if item.strip()]


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument(
        "--standard-root",
        type=Path,
        required=True,
        help="Root containing the canonical standard-format source paths.",
    )
    parser.add_argument("--sft-root", type=Path, required=True,
                        help="Directory containing the SFT train output sft_train_*.jsonl.")
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument(
        "--eval-output-dir",
        type=Path,
        help="Where the final `eval` stage writes test_{in_domain,ood}.jsonl and eval_manifest.json "
             "(default: <output-root>/eval, published together with train).",
    )
    parser.add_argument(
        "--workspace-root",
        type=Path,
        help="Directory for the staging tree (default: the parent of --output-root). "
             "If it is on another filesystem, the finished tree is copied next to "
             "--output-root before publication.",
    )
    parser.add_argument(
        "--exclude-jsonl",
        type=Path,
        action="append",
        default=[],
        help="Extra JSONL file whose clips must not appear in RL train, e.g. an "
             "externally built eval set (repeatable). Clips overlapping SFT "
             "train under --sft-root are always excluded (synth_slidecast exempt).",
    )
    parser.add_argument("--python", default=sys.executable)
    parser.add_argument(
        "--stages", type=_stage_list,
        help="Comma-separated stages to run. A partial run (--stages, "
             "--from-stage, --to-stage) starts from a copy of --output-root and "
             "is not published; its outputs stay in the staging directory.",
    )
    parser.add_argument("--from-stage", choices=STAGE_NAMES)
    parser.add_argument("--to-stage", choices=STAGE_NAMES)
    parser.add_argument("--dry-run", action="store_true", help="Print the plan without running it.")
    parser.add_argument("--no-publish", action="store_true",
                        help="Leave the outputs in the staging directory.")
    parser.add_argument("--keep-staging", action="store_true",
                        help="Keep the staging directory if a stage fails (it is always "
                             "kept once at least one stage has completed).")
    parser.add_argument(
        "--eval-in-domain-total", type=int, default=None,
        help="In-domain eval size for the final `eval` stage (split 1:1:1:1 across "
             "classes, so it must be divisible by 4). Give together with "
             "--eval-ood-per-source; omit both to skip the eval stage.",
    )
    parser.add_argument(
        "--eval-ood-per-source", type=int, default=None,
        help="Maximum OOD eval clips per OOD source for the final `eval` stage.",
    )
    parser.add_argument(
        "--awps-max", type=int, default=AWPS_CAP,
        help=f"Maximum assistant words in any one second (1 to {AWPS_CAP}). "
             "unique-pool filters by it; partner, user-turns, parquet and validators "
             "check it again; eval applies it to eval clips (default: %(default)s).",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    repo_root = Path(__file__).resolve().parents[2]
    try:
        plan = build_plan(
            repo_root=repo_root,
            data_root=args.data_root,
            standard_root=args.standard_root,
            sft_root=args.sft_root,
            output_root=args.output_root,
            eval_output_dir=args.eval_output_dir,
            workspace_root=args.workspace_root,
            exclude_jsonl=args.exclude_jsonl,
            python=args.python,
            selected=args.stages,
            from_stage=args.from_stage,
            to_stage=args.to_stage,
            eval_in_domain_total=args.eval_in_domain_total,
            eval_ood_per_source=args.eval_ood_per_source,
            awps_max=args.awps_max,
            publish=not args.no_publish,
        )
    except (FileNotFoundError, ValueError) as exc:
        raise SystemExit(str(exc)) from exc

    manifest = execute_plan(plan, dry_run=args.dry_run, keep_staging=args.keep_staging)
    print(json.dumps(manifest, indent=2, sort_keys=True))
    if not args.dry_run and not plan.publish:
        print(
            f"[rl] not published; outputs are in {plan.staging_root}",
            file=sys.stderr,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
