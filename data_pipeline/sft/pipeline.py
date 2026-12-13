"""Stage registry and plan for the standard-format to SFT pipeline.

``finals`` cuts every in-domain source into clips in a scratch workspace
(removed after the run); ``subset`` selects the train subset
(``build_subset``) into the staging directory, which is then published as
``--output-root``.
"""

from __future__ import annotations

import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping

from data_pipeline.common.pipeline import (
    Command,
    PipelinePlan,
    Stage,
    module_argv,
    repo_command,
    staging_path,
    validate_execution_roots,
)
from data_pipeline.rl.source_contract import IN_DOMAIN_SOURCES, require_source_files
from data_pipeline.sft.build_finals import DEFAULT_CLIP_DURATION, DEFAULT_CLIP_OVERLAP


SFT_TRAIN_QUOTAS = {
    "csgo": 2500,
    "delta_force": 2500,
    "kpl": 2500,
    "lol": 2500,
    "pgc": 2500,
    "street_fighter": 3000,
    "vct": 2500,
    "mlb": 2111,
    "soccer": 2111,
    "ego4d": 3334,
    "epic_kitchens": 3333,
    "holoassist": 3333,
    "minecraft": 3334,
    "synth_slidecast": 3600,
}
"""Per-source SFT train quotas; they sum to 39,156 clips."""
DEFAULT_TARGET_TRAIN = sum(SFT_TRAIN_QUOTAS.values())


@dataclass(frozen=True)
class SFTConfig:
    repo_root: Path
    source_root: Path
    output_root: Path
    staging_root: Path
    transient_root: Path
    finals_root: Path
    exclude_jsonl: tuple[Path, ...]
    python: str = sys.executable
    target_train: int = DEFAULT_TARGET_TRAIN
    clip_duration: int = DEFAULT_CLIP_DURATION
    clip_overlap: int = DEFAULT_CLIP_OVERLAP
    clip_overrides: tuple[tuple[str, int, int], ...] = ()


def _command(argv: tuple[str, ...], cfg: SFTConfig) -> Command:
    return repo_command(argv, cfg.repo_root)


def _validate_train_quotas(quotas: Mapping[str, int]) -> None:
    quota_sources = set(quotas)
    contract_sources = set(IN_DOMAIN_SOURCES)
    if quota_sources == contract_sources:
        return

    details = []
    missing = sorted(contract_sources - quota_sources)
    extra = sorted(quota_sources - contract_sources)
    if missing:
        details.append("missing: " + ", ".join(missing))
    if extra:
        details.append("extra: " + ", ".join(extra))
    raise ValueError(
        "SFT train quota sources must exactly match the in-domain source contract ("
        + "; ".join(details)
        + ")"
    )


def build_registry(cfg: SFTConfig) -> tuple[Stage, ...]:
    clip_args: list[object] = [
        "--clip-duration", cfg.clip_duration,
        "--clip-overlap", cfg.clip_overlap,
    ]
    for dataset, duration, overlap in cfg.clip_overrides:
        clip_args.extend(("--clip-duration-for", f"{dataset}={duration}:{overlap}"))
    finals = Stage(
        "finals",
        "Cut every in-domain source into per-second SFT clips",
        (_command(module_argv(
            cfg.python,
            "data_pipeline.sft.build_finals",
            "--source-root", cfg.source_root,
            "--output-dir", cfg.finals_root,
            *clip_args,
        ), cfg),),
    )

    exclude_args: list[object] = []
    for path in cfg.exclude_jsonl:
        exclude_args.extend(("--exclude-jsonl", path))
    subset_command = _command(module_argv(
        cfg.python,
        "data_pipeline.sft.build_subset",
        "--ann-dir", cfg.finals_root,
        "--out-dir", cfg.staging_root,
        *exclude_args,
        "--target-train", cfg.target_train,
        "--quota", json.dumps(SFT_TRAIN_QUOTAS, sort_keys=True),
        "--require-all-train-sources",
    ), cfg)
    subset = Stage(
        "subset",
        "Select the SFT train subset from the clips",
        (subset_command,),
    )
    return finals, subset


def build_plan(
    *,
    repo_root: Path,
    source_root: Path,
    output_root: Path,
    python: str = sys.executable,
    exclude_jsonl: list[Path] | tuple[Path, ...] = (),
    target_train: int = DEFAULT_TARGET_TRAIN,
    clip_duration: int = DEFAULT_CLIP_DURATION,
    clip_overlap: int = DEFAULT_CLIP_OVERLAP,
    clip_overrides: Mapping[str, tuple[int, int]] | None = None,
    publish: bool = True,
) -> PipelinePlan:
    resolved_source = source_root.resolve()
    resolved_output = output_root.resolve()
    resolved_staging = staging_path(resolved_output).resolve()
    validate_execution_roots(
        (("source root", resolved_source),),
        (("output root", resolved_output), ("staging root", resolved_staging)),
    )
    transient_root = resolved_staging.with_name(f"{resolved_staging.name}.workspace")

    _validate_train_quotas(SFT_TRAIN_QUOTAS)
    require_source_files(resolved_source)
    resolved_excludes = tuple(path.resolve() for path in exclude_jsonl)
    missing_excludes = [str(path) for path in resolved_excludes if not path.is_file()]
    if missing_excludes:
        raise FileNotFoundError(
            "--exclude-jsonl file(s) not found: " + ", ".join(missing_excludes)
        )
    cfg = SFTConfig(
        repo_root=repo_root.resolve(),
        source_root=resolved_source,
        output_root=resolved_output,
        staging_root=resolved_staging,
        transient_root=transient_root,
        finals_root=transient_root / "finals",
        exclude_jsonl=resolved_excludes,
        python=python,
        target_train=target_train,
        clip_duration=clip_duration,
        clip_overlap=clip_overlap,
        clip_overrides=tuple(
            (dataset, duration, overlap)
            for dataset, (duration, overlap) in sorted((clip_overrides or {}).items())
        ),
    )
    return PipelinePlan(
        pipeline="standard-to-sft",
        data_root=cfg.source_root,
        output_root=cfg.output_root,
        staging_root=cfg.staging_root,
        stages=build_registry(cfg),
        publish=publish,
        transient_roots=(cfg.transient_root,),
    )
