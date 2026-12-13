"""JSONL I/O and rollback-capable publication primitives for offline pipelines."""

from __future__ import annotations

import json
import math
import os
import shutil
import uuid
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterable, Iterator, Sequence


def reject_json_constant(value: str) -> None:
    raise ValueError(f"non-standard JSON numeric constant: {value}")


def _reject_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict:
    result: dict = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key {key!r}")
        result[key] = value
    return result


def _require_finite_numbers(value: Any) -> None:
    """Reject floats that overflowed to infinity while decoding (e.g. ``1e999``)."""

    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError("non-finite JSON number")
    elif isinstance(value, dict):
        for item in value.values():
            _require_finite_numbers(item)
    elif isinstance(value, list):
        for item in value:
            _require_finite_numbers(item)


def iter_jsonl(
    path: Path,
    *,
    skip_blank_lines: bool = True,
    strict: bool = False,
) -> Iterator[dict[str, Any]]:
    """Yield the JSON objects of a UTF-8 JSONL file.

    Malformed lines, ``NaN``/``Infinity`` constants, and non-object records
    raise ``ValueError`` naming the offending line. Blank lines are skipped,
    or rejected with ``skip_blank_lines=False``. ``strict=True`` also rejects
    duplicate object keys and numbers that overflow to infinity.
    """

    with Path(path).open("rb") as handle:
        for line_number, raw in enumerate(handle, start=1):
            if not raw.strip():
                if skip_blank_lines:
                    continue
                raise ValueError(f"blank line at {path}:{line_number}")
            try:
                record = json.loads(
                    raw.decode("utf-8"),
                    parse_constant=reject_json_constant,
                    object_pairs_hook=_reject_duplicate_keys if strict else None,
                )
                if strict:
                    _require_finite_numbers(record)
            except (UnicodeDecodeError, ValueError) as exc:
                raise ValueError(f"invalid JSON at {path}:{line_number}: {exc}") from exc
            if not isinstance(record, dict):
                raise ValueError(f"record at {path}:{line_number} is not an object")
            yield record


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    """Return ``iter_jsonl(path)`` as a list."""

    return list(iter_jsonl(path))


def write_jsonl(path: Path, records: Iterable[dict], **dumps_kwargs: Any) -> int:
    """Write one ``ensure_ascii=False`` JSON object per line (UTF-8); return the count.

    Extra keyword arguments are passed to ``json.dumps``.
    """

    count = 0
    with Path(path).open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False, **dumps_kwargs) + "\n")
            count += 1
    return count


def remove_path(path: Path) -> None:
    if path.is_dir() and not path.is_symlink():
        shutil.rmtree(path)
    elif path.exists() or path.is_symlink():
        path.unlink()


def transactional_publish(
    replacements: Sequence[tuple[Path, Path]],
    *,
    obsolete: Sequence[Path] = (),
) -> None:
    """Move each staged path onto its destination, restoring the prior artifacts on failure.

    Existing destinations and ``obsolete`` paths are first renamed aside and
    are deleted only after every staged path is installed.
    """

    if not replacements:
        raise ValueError("publication transaction has no artifacts")
    normalized = [(Path(staged), Path(destination)) for staged, destination in replacements]
    destinations = [destination for _, destination in normalized]
    if len(set(destinations)) != len(destinations):
        raise ValueError("publication destinations must be unique")
    for staged, _ in normalized:
        if staged.is_symlink() or not (staged.is_file() or staged.is_dir()):
            raise FileNotFoundError(f"staged output is not a regular file or directory: {staged}")

    obsolete_paths = [Path(path) for path in obsolete if Path(path) not in destinations]
    managed = destinations + obsolete_paths
    if len(set(managed)) != len(managed):
        raise ValueError("managed publication paths must be unique")

    token = uuid.uuid4().hex
    entries = [
        (destination, destination.with_name(f".{destination.name}.rollback-{token}"))
        for destination in managed
    ]
    for _, rollback in entries:
        if rollback.exists() or rollback.is_symlink():
            raise FileExistsError(rollback)

    displaced: list[tuple[Path, Path]] = []
    published: list[Path] = []
    try:
        for destination, rollback in entries:
            if destination.exists() or destination.is_symlink():
                os.replace(destination, rollback)
                displaced.append((destination, rollback))
        for staged, destination in normalized:
            destination.parent.mkdir(parents=True, exist_ok=True)
            os.replace(staged, destination)
            published.append(destination)
    except BaseException:
        for destination in reversed(published):
            remove_path(destination)
        for destination, rollback in reversed(displaced):
            if rollback.exists() or rollback.is_symlink():
                os.replace(rollback, destination)
        raise
    else:
        for _, rollback in displaced:
            remove_path(rollback)


@contextmanager
def staged_outputs(
    *destinations: Path,
    obsolete: Sequence[Path] = (),
    stage_dir: Path | None = None,
) -> Iterator[list[Path]]:
    """Yield staging paths, then publish them together if the block succeeds.

    Staging paths are siblings of their destinations, or live in
    ``stage_dir`` (which must be on the same filesystem), so publication is a
    rename. ``obsolete`` paths are removed on publication (see
    ``transactional_publish``). Leftover staged paths are removed on any exit.
    """

    token = uuid.uuid4().hex
    targets = [Path(destination) for destination in destinations]
    staged = [
        (Path(stage_dir) if stage_dir is not None else target.parent)
        / f".{target.name}.stage-{token}"
        for target in targets
    ]
    for path in {*(target.parent for target in targets), *(path.parent for path in staged)}:
        path.mkdir(parents=True, exist_ok=True)
    try:
        yield staged
        transactional_publish(list(zip(staged, targets)), obsolete=obsolete)
    finally:
        for path in staged:
            remove_path(path)
