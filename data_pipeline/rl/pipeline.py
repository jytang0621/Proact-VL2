"""Stage registry and plan for the standard-format to RL pipeline.

Stages run in ``STAGE_NAMES`` order; ``eval`` is included only when both eval
sizes are given. Every stage writes below the staging directory, which is
published as ``--output-root`` only when the full stage list runs.
``unique-pool`` filters episodes by ``--awps-max``; ``partner``, ``user-turns``,
``parquet`` and ``validators`` check the same cap again, and ``eval`` applies it
to the eval clips.
"""

from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path

from data_pipeline.common.pipeline import (
    Command,
    PipelinePlan,
    Stage,
    module_argv,
    repo_command,
    select_stages,
    staging_path,
    validate_execution_roots,
)
from data_pipeline.common.text import AWPS_CAP, check_awps_max
from data_pipeline.rl.source_contract import ALL_SOURCES, IN_DOMAIN_SOURCES, require_source_files
from data_pipeline.rl.stages.build_rl_unique_candidate_pool import resolve_sft_split_paths


STAGE_NAMES = (
    "prepare",
    "unique-pool",
    "cadence",
    "finalize",
    "partner",
    "user-turns",
    "parquet",
    "validators",
    "eval",
)


@dataclass(frozen=True)
class RLConfig:
    repo_root: Path
    data_root: Path
    standard_root: Path
    sft_root: Path
    output_root: Path
    eval_output_dir: Path
    workspace_root: Path
    staging_root: Path
    sft_split_paths: tuple[Path, ...] = ()
    exclude_jsonl: tuple[Path, ...] = ()
    python: str = sys.executable
    eval_in_domain_total: int | None = None
    eval_ood_per_source: int | None = None
    awps_max: int = AWPS_CAP

    @property
    def artifacts(self) -> Path:
        return self.staging_root / ".pipeline"


def _command(argv: tuple[str, ...], cfg: RLConfig) -> Command:
    return repo_command(argv, cfg.repo_root)


def _module(cfg: RLConfig, module: str, *args: object) -> tuple[str, ...]:
    return module_argv(cfg.python, module, *args)


def _repeat(flag: str, values: tuple[Path, ...]) -> tuple[object, ...]:
    out: list[object] = []
    for value in values:
        out.extend((flag, value))
    return tuple(out)


def build_registry(cfg: RLConfig) -> tuple[Stage, ...]:
    work = cfg.staging_root
    artifacts = cfg.artifacts
    raw_pool = artifacts / "prepare_raw"
    candidate = artifacts / "unique_candidates.jsonl"
    candidate_report = artifacts / "unique_candidates.report.json"
    train = work / "train.jsonl"
    partner = work / "partner_text_per_episode.json"
    partner_source = work / "partner_text_source_per_episode.json"
    partner_manifest = work / "partner_text_timing_manifest.json"

    stages = (
        Stage("prepare", "Cut every in-domain source into 20-50 s RL episodes", (
            _command(_module(
                cfg,
                "data_pipeline.rl.stages.prepare_data_standard_format",
                "--standard-root", cfg.standard_root,
                "--data-root", cfg.data_root,
                "--tasks", "commentary", "guidance",
                "--output-dir", raw_pool,
            ), cfg),
        )),
        Stage("unique-pool", "Gate, drop clips overlapping SFT, and exact-dedupe the pool", (
            _command(_module(
                cfg,
                "data_pipeline.rl.stages.build_rl_unique_candidate_pool",
                "--raw-dir", raw_pool,
                "--sft-dir", cfg.sft_root,
                "--output", candidate,
                "--report", candidate_report,
                "--awps-max", cfg.awps_max,
                *_repeat("--exclude-jsonl", cfg.exclude_jsonl),
            ), cfg),
        )),
        Stage("cadence", "Apply cadence labels to the candidate pool", (
            _command(_module(
                cfg,
                "data_pipeline.rl.stages.label_talkativeness",
                "--files", candidate,
            ), cfg),
        )),
        Stage("finalize", "Write the final train from the labelled candidate pool", (
            _command(_module(
                cfg,
                "data_pipeline.rl.stages.finalize_rl_train",
                "--candidates", candidate,
                "--output", train,
                "--report", artifacts / "finalize.report.json",
            ), cfg),
        )),
        Stage("partner", "Build train partner/co-host text from standard format", (
            _command(_module(
                cfg,
                "data_pipeline.rl.stages.build_partner_text",
                "--data-root", cfg.data_root,
                "--annotation-root", cfg.standard_root,
                "--rl-files", train,
                "--out", partner,
                "--source-out", partner_source,
                "--manifest-out", partner_manifest,
                "--awps-max", cfg.awps_max,
            ), cfg),
        )),
        Stage("user-turns", "Build the train online-provider episode index", (
            _command(_module(
                cfg,
                "data_pipeline.rl.build_user_turns_for_provider",
                "--inputs", train,
                "--episodes-output", work / "user_turns_episodes.json",
                "--awps-max", cfg.awps_max,
            ), cfg),
        )),
        Stage("parquet", "Build the verl-compatible train parquet", (
            _command(_module(
                cfg,
                "data_pipeline.rl.build_parquet",
                "--pair", train, train.with_suffix(".parquet"),
                "--awps-max", cfg.awps_max,
            ), cfg),
        )),
        Stage("validators", "Validate the final train before eval selection", (
            _command(_module(
                cfg,
                "data_pipeline.rl.stages.rl_policy",
                "--train", train,
                "--awps-max", cfg.awps_max,
            ), cfg),
            _command(_module(
                cfg,
                "data_pipeline.rl.stages.validate_rl_episodes",
                train,
                "--awps-max", cfg.awps_max,
            ), cfg),
            _command(_module(
                cfg,
                "data_pipeline.rl.stages.validate_rl_sft_temporal_overlap",
                "--train", train,
                "--sft-dir", cfg.sft_root,
            ), cfg),
        )),
        Stage("eval", "Build SFT-schema eval splits excluding windows that overlap RL or SFT train", (
            _command(_module(
                cfg,
                "data_pipeline.eval.build_sft_eval",
                "--source-root", cfg.standard_root,
                "--data-root", cfg.data_root,
                *_repeat("--exclude-jsonl", (train, *cfg.sft_split_paths)),
                "--eval-output-dir", cfg.eval_output_dir,
                "--in-domain-total", cfg.eval_in_domain_total,
                "--ood-per-source", cfg.eval_ood_per_source,
                "--awps-max", cfg.awps_max,
            ), cfg),
        )),
    )
    if cfg.eval_in_domain_total is None:
        return stages[:-1]
    return stages


def _validate_roots(
    *,
    data_root: Path,
    standard_root: Path,
    sft_root: Path,
    output_root: Path,
    staging_root: Path,
    eval_output_dir: Path | None,
) -> None:
    """Keep publication (which replaces ``output_root``) away from every input root.

    The video root may contain the outputs but not lie inside one. An explicit
    ``eval_output_dir`` must also stay clear of the output and input roots.
    """

    outputs = [("output root", output_root), ("staging root", staging_root)]
    if eval_output_dir is not None:
        outputs.append(("eval output dir", eval_output_dir))
    validate_execution_roots(
        (("standard root", standard_root), ("SFT root", sft_root)), outputs
    )
    for label, root in outputs:
        if root == data_root or root in data_root.parents:
            raise ValueError(f"{label} must not contain data root: {root} and {data_root}")


def build_plan(
    *,
    repo_root: Path,
    data_root: Path,
    standard_root: Path,
    sft_root: Path,
    output_root: Path,
    eval_output_dir: Path | None = None,
    workspace_root: Path | None = None,
    exclude_jsonl: list[Path] | tuple[Path, ...] = (),
    python: str = sys.executable,
    selected: list[str] | None = None,
    from_stage: str | None = None,
    to_stage: str | None = None,
    eval_in_domain_total: int | None = None,
    eval_ood_per_source: int | None = None,
    awps_max: int = AWPS_CAP,
    publish: bool = True,
) -> PipelinePlan:
    output_root = output_root.resolve()
    workspace_root = (workspace_root or output_root.parent).resolve()
    resolved_staging = (workspace_root / staging_path(output_root).name).resolve()
    resolved_eval = (eval_output_dir or (resolved_staging / "eval")).resolve()
    resolved_data_root = data_root.resolve()
    resolved_standard_root = standard_root.resolve()
    resolved_sft_root = sft_root.resolve()
    _validate_roots(
        data_root=resolved_data_root,
        standard_root=resolved_standard_root,
        sft_root=resolved_sft_root,
        output_root=output_root,
        staging_root=resolved_staging,
        eval_output_dir=resolved_eval if eval_output_dir is not None else None,
    )
    for name, value in (
        ("--eval-in-domain-total", eval_in_domain_total),
        ("--eval-ood-per-source", eval_ood_per_source),
    ):
        if value is not None and value <= 0:
            raise ValueError(f"{name} must be positive when given")
    if (eval_in_domain_total is None) != (eval_ood_per_source is None):
        raise ValueError(
            "--eval-in-domain-total and --eval-ood-per-source must be given together "
            "(omit both to skip the eval stage)"
        )
    check_awps_max(awps_max)
    require_source_files(
        standard_root, sources=IN_DOMAIN_SOURCES if eval_in_domain_total is None else ALL_SOURCES
    )
    resolved_excludes = tuple(path.resolve() for path in exclude_jsonl)
    missing_excludes = [str(path) for path in resolved_excludes if not path.is_file()]
    if missing_excludes:
        raise ValueError("--exclude-jsonl file(s) not found: " + ", ".join(missing_excludes))
    cfg = RLConfig(
        repo_root=repo_root.resolve(),
        data_root=resolved_data_root,
        standard_root=resolved_standard_root,
        sft_root=resolved_sft_root,
        output_root=output_root,
        eval_output_dir=resolved_eval,
        workspace_root=workspace_root,
        staging_root=resolved_staging,
        sft_split_paths=tuple(resolve_sft_split_paths(resolved_sft_root)),
        exclude_jsonl=resolved_excludes,
        python=python,
        eval_in_domain_total=eval_in_domain_total,
        eval_ood_per_source=eval_ood_per_source,
        awps_max=awps_max,
    )
    registry = build_registry(cfg)
    if "eval" not in {stage.name for stage in registry} and "eval" in (
        *(selected or ()), from_stage, to_stage
    ):
        raise ValueError(
            "the eval stage requires --eval-in-domain-total and --eval-ood-per-source"
        )
    stages = select_stages(
        registry, selected=selected, from_stage=from_stage, to_stage=to_stage
    )
    partial = tuple(stage.name for stage in stages) != tuple(stage.name for stage in registry)
    return PipelinePlan(
        pipeline="standard-to-rl",
        data_root=cfg.data_root,
        output_root=cfg.output_root,
        staging_root=cfg.staging_root,
        stages=stages,
        publish=publish and not partial,
        seed_from_output=partial,
    )
