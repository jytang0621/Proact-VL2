"""Stage planning and execution for the SFT and RL pipelines.

A plan runs every stage inside a staging directory and, when ``publish`` is
set, replaces the output directory with it only after all stages succeed.
"""

from __future__ import annotations

import datetime as dt
import json
import logging
import os
import shutil
import subprocess
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Mapping, Sequence

from data_pipeline.common.files import remove_path, staged_outputs


LOGGER = logging.getLogger(__name__)


def module_argv(python: str, module: str, *args: object) -> tuple[str, ...]:
    """Build one normalized ``python -m`` command tuple."""

    return (str(python), "-m", module, *(str(arg) for arg in args))


@dataclass(frozen=True)
class Command:
    argv: tuple[str, ...]
    env: Mapping[str, str] = field(default_factory=dict)
    cwd: Path | None = None

    def to_dict(self) -> dict:
        return {
            "argv": list(self.argv),
            "env": dict(sorted(self.env.items())),
            "cwd": str(self.cwd) if self.cwd else None,
        }


def repo_command(argv: tuple[str, ...], repo_root: Path) -> Command:
    """Run ``argv`` from ``repo_root`` with it prepended to ``PYTHONPATH``."""

    pythonpath = os.pathsep.join(
        part for part in (str(repo_root), os.environ.get("PYTHONPATH", "")) if part
    )
    return Command(argv=argv, env={"PYTHONPATH": pythonpath}, cwd=repo_root)


@dataclass(frozen=True)
class Stage:
    name: str
    description: str
    commands: tuple[Command, ...]

    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "description": self.description,
            "commands": [command.to_dict() for command in self.commands],
        }


@dataclass(frozen=True)
class PipelinePlan:
    """Stages to run plus the directories they use.

    ``seed_from_output`` copies the existing ``output_root`` into the staging
    directory first (used by partial runs, which read earlier stages' outputs).
    ``transient_roots`` are scratch directories removed after the run.
    """

    pipeline: str
    data_root: Path
    output_root: Path
    staging_root: Path
    stages: tuple[Stage, ...]
    publish: bool = True
    transient_roots: tuple[Path, ...] = ()
    seed_from_output: bool = False

    def to_dict(self) -> dict:
        return {
            "pipeline": self.pipeline,
            "data_root": str(self.data_root),
            "output_root": str(self.output_root),
            "staging_root": str(self.staging_root),
            "transient_roots": [str(root) for root in self.transient_roots],
            "publish": self.publish,
            "stages": [stage.to_dict() for stage in self.stages],
        }


def select_stages(
    registry: Sequence[Stage],
    *,
    selected: Iterable[str] | None = None,
    from_stage: str | None = None,
    to_stage: str | None = None,
) -> tuple[Stage, ...]:
    """Select explicit stages or an inclusive contiguous range."""

    names = [stage.name for stage in registry]
    if selected and (from_stage or to_stage):
        raise ValueError("--stages cannot be combined with --from-stage/--to-stage")
    if len(names) != len(set(names)):
        raise ValueError("stage registry contains duplicate names")

    if selected:
        requested = list(selected)
        unknown = [name for name in requested if name not in names]
        if unknown:
            raise ValueError(f"unknown stage(s): {', '.join(unknown)}")
        wanted = set(requested)
        return tuple(stage for stage in registry if stage.name in wanted)

    if from_stage and from_stage not in names:
        raise ValueError(f"unknown --from-stage: {from_stage}")
    if to_stage and to_stage not in names:
        raise ValueError(f"unknown --to-stage: {to_stage}")
    start = names.index(from_stage) if from_stage else 0
    end = names.index(to_stage) if to_stage else len(names) - 1
    if start > end:
        raise ValueError("--from-stage must not follow --to-stage")
    return tuple(registry[start : end + 1])


def staging_path(output_root: Path) -> Path:
    """Return a unique ``.<name>.staging-<id>`` sibling of ``output_root``."""

    return output_root.parent / f".{output_root.name}.staging-{uuid.uuid4().hex[:12]}"


def _write_manifest(path: Path, manifest: dict) -> None:
    with staged_outputs(path) as (staged,):
        staged.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _same_filesystem_source(staging_root: Path, output_root: Path) -> Path:
    """Return a directory next to ``output_root`` holding the staged outputs.

    That is ``staging_root`` itself when a rename into ``output_root`` works;
    when the staging root is on another filesystem (``--workspace-root`` on a
    different disk), it is first copied next to ``output_root``.
    """

    probe = output_root.parent / f".{output_root.name}.probe-{uuid.uuid4().hex[:12]}"
    probe.mkdir()
    try:
        if os.stat(staging_root).st_dev == os.stat(probe).st_dev:
            return staging_root
    finally:
        probe.rmdir()
    incoming = output_root.parent / f".{output_root.name}.incoming-{uuid.uuid4().hex[:12]}"
    LOGGER.info("copying %s to %s (different filesystem)", staging_root, incoming)
    try:
        shutil.copytree(staging_root, incoming, symlinks=True)
    except BaseException:
        shutil.rmtree(incoming, ignore_errors=True)
        raise
    return incoming


def _publish(staging_root: Path, output_root: Path) -> None:
    output_root.parent.mkdir(parents=True, exist_ok=True)
    source = _same_filesystem_source(staging_root, output_root)
    backup = output_root.parent / f".{output_root.name}.backup-{uuid.uuid4().hex[:12]}"
    had_output = output_root.exists()
    if had_output:
        os.replace(output_root, backup)
    try:
        os.replace(source, output_root)
    except BaseException:
        if had_output and backup.exists():
            os.replace(backup, output_root)
        if source != staging_root:
            shutil.rmtree(source, ignore_errors=True)
        raise
    if source != staging_root:
        try:
            shutil.rmtree(staging_root)
        except OSError as exc:
            LOGGER.warning(
                "published %s, but could not remove staging %s: %s",
                output_root,
                staging_root,
                exc,
            )
    try:
        remove_path(backup)
    except OSError as exc:
        LOGGER.warning(
            "published %s, but could not remove backup %s: %s",
            output_root,
            backup,
            exc,
        )


def paths_overlap(first: Path, second: Path) -> bool:
    """Whether two resolved paths are equal or one contains the other."""

    return first == second or first in second.parents or second in first.parents


def validate_execution_roots(
    inputs: Sequence[tuple[str, Path]],
    outputs: Sequence[tuple[str, Path]],
) -> None:
    """Reject resolved input roots overlapping an output root, and overlapping outputs.

    Publication replaces the output root, so any overlap could delete inputs or
    earlier outputs.
    """

    pairs = [(i, o) for i in inputs for o in outputs]
    pairs += [
        (first, second)
        for index, first in enumerate(outputs)
        for second in outputs[index + 1:]
    ]
    for (first_label, first), (second_label, second) in pairs:
        if paths_overlap(first, second):
            raise ValueError(
                f"{first_label} must not overlap {second_label}: {first} and {second}"
            )


def _validated_transient_roots(plan: PipelinePlan) -> tuple[Path, ...]:
    protected_roots = (
        ("data root", plan.data_root.resolve()),
        ("staging root", plan.staging_root.resolve()),
        ("output root", plan.output_root.resolve()),
    )
    resolved_transient_roots = tuple(Path(root).resolve() for root in plan.transient_roots)

    for root in resolved_transient_roots:
        for label, protected in protected_roots:
            if paths_overlap(root, protected):
                raise ValueError(
                    f"transient root must not overlap {label}: {root} and {protected}"
                )
    for index, root in enumerate(resolved_transient_roots):
        for other in resolved_transient_roots[index + 1:]:
            if paths_overlap(root, other):
                raise ValueError(
                    f"transient roots must not overlap: {root} and {other}"
                )
    return resolved_transient_roots


def _remove_transient_roots(roots: Sequence[Path]) -> None:
    failures = []
    for root in reversed(roots):
        try:
            if root.is_dir() and not root.is_symlink():
                shutil.rmtree(root)
        except OSError as exc:
            failures.append(f"{root}: {type(exc).__name__}: {exc}")
    if failures:
        raise RuntimeError("failed to clean transient root(s): " + "; ".join(failures))


def execute_plan(
    plan: PipelinePlan,
    *,
    dry_run: bool = False,
    keep_staging: bool = False,
) -> dict:
    """Run every stage, then publish the staging directory if ``plan.publish``.

    Returns the run manifest, which is also written to
    ``<staging_root>/pipeline_manifest.json``. Without ``publish`` the staging
    directory is left in place. On failure it is kept (and its path logged)
    when ``keep_staging`` is set or at least one stage completed, so finished
    stages are not lost; otherwise it is deleted. The exception is re-raised.
    """

    started = dt.datetime.now(dt.timezone.utc)
    manifest = plan.to_dict()
    manifest.update({
        "dry_run": dry_run,
        "status": "planned" if dry_run else "running",
        "published": False,
        "started_at": started.isoformat(),
        "completed_stages": [],
    })
    transient_roots = _validated_transient_roots(plan)
    if dry_run:
        return manifest

    execution_roots = (plan.staging_root, *transient_roots)
    existing_roots = [
        root for root in execution_roots if root.exists() or root.is_symlink()
    ]
    if existing_roots:
        raise FileExistsError(
            "pipeline execution root(s) already exist: "
            + ", ".join(str(root) for root in existing_roots)
        )

    manifest_path = plan.staging_root / "pipeline_manifest.json"
    staging_created = False
    created_transient_roots: list[Path] = []
    try:
        if plan.seed_from_output:
            if not plan.output_root.is_dir():
                raise FileNotFoundError(
                    f"partial pipeline requires existing output directory: {plan.output_root}"
                )
            shutil.copytree(plan.output_root, plan.staging_root)
        else:
            plan.staging_root.mkdir(parents=True)
        staging_created = True

        for root in transient_roots:
            root.mkdir(parents=True)
            created_transient_roots.append(root)

        _write_manifest(manifest_path, manifest)
        for stage in plan.stages:
            for command in stage.commands:
                env = dict(os.environ)
                env.update(command.env)
                subprocess.run(
                    list(command.argv),
                    cwd=str(command.cwd) if command.cwd else None,
                    env=env,
                    check=True,
                )
            manifest["completed_stages"].append(stage.name)
            _write_manifest(manifest_path, manifest)

        _remove_transient_roots(created_transient_roots)
        manifest["status"] = "succeeded"
        manifest["finished_at"] = dt.datetime.now(dt.timezone.utc).isoformat()
        if plan.publish:
            manifest["published"] = True
        _write_manifest(manifest_path, manifest)
        if plan.publish:
            _publish(plan.staging_root, plan.output_root)
    except BaseException as exc:
        cleanup_error = None
        try:
            _remove_transient_roots(created_transient_roots)
        except BaseException as transient_exc:
            cleanup_error = transient_exc

        manifest["status"] = "failed"
        manifest["published"] = False
        manifest["error"] = f"{type(exc).__name__}: {exc}"
        if cleanup_error is not None:
            manifest["error"] += (
                f"; {type(cleanup_error).__name__}: {cleanup_error}"
            )
        manifest["finished_at"] = dt.datetime.now(dt.timezone.utc).isoformat()
        if staging_created and plan.staging_root.is_dir():
            _write_manifest(manifest_path, manifest)
            if keep_staging or manifest["completed_stages"]:
                LOGGER.error(
                    "pipeline failed after stage(s) %s; their outputs are kept in %s",
                    ", ".join(manifest["completed_stages"]) or "<none>",
                    plan.staging_root,
                )
            else:
                shutil.rmtree(plan.staging_root, ignore_errors=True)
        if cleanup_error is not None:
            raise cleanup_error from exc
        raise
    return manifest
