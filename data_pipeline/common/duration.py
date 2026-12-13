"""Shared train/eval episode-duration policy and annotation normalization.

Normalization always returns copies; it never rewrites standard-format source files.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Iterable, Mapping

from data_pipeline.common.numbers import finite_integer, require_finite


class DurationNormalizationError(ValueError):
    """Raised when an annotation cannot be recut without losing semantics."""


def _is_integer_number(value: object) -> bool:
    """Whether ``value`` is a finite, non-boolean integer-valued number."""

    return finite_integer(value, numbers_only=True) is not None


@dataclass(frozen=True)
class DurationPolicy:
    """Inclusive episode-duration limits (seconds) shared by the RL and eval splits."""

    min_seconds: int = 20
    max_seconds: int = 50

    def __post_init__(self) -> None:
        if not _is_integer_number(self.min_seconds) or self.min_seconds <= 0:
            raise ValueError("min_seconds must be a positive integer")
        if not _is_integer_number(self.max_seconds):
            raise ValueError("max_seconds must be an integer")
        if self.max_seconds < self.min_seconds:
            raise ValueError("max_seconds must be >= min_seconds")

    def emitted_duration(self, start: float, end: float) -> int:
        """Return ``ceil(end) - floor(start)``, the duration of the emitted integer window."""

        finite_start = require_finite(start, "start")
        finite_end = require_finite(end, "end")
        return math.ceil(finite_end) - math.floor(finite_start)

    def accepts_episode(self, episode: Mapping[str, object]) -> bool:
        """Whether ``video_begin``/``video_end`` are integer-valued numbers whose
        difference lies within the inclusive limits."""

        try:
            start = episode["video_begin"]
            end = episode["video_end"]
        except (KeyError, TypeError):
            return False
        if not _is_integer_number(start) or not _is_integer_number(end):
            return False
        return self.min_seconds <= int(end) - int(start) <= self.max_seconds

    def require_episode(self, episode: Mapping[str, object]) -> None:
        if not self.accepts_episode(episode):
            start = episode.get("video_begin")
            end = episode.get("video_end")
            raise ValueError(
                f"episode must have finite integer endpoints and duration in "
                f"[{self.min_seconds}, {self.max_seconds}] seconds, got "
                f"video_begin={start!r}, video_end={end!r}"
            )


DEFAULT_DURATION_POLICY = DurationPolicy()


def _text_chunks(text: str, count: int) -> list[str]:
    """Split text into exactly ``count`` nonblank ordered fragments.

    Words are divided as evenly as possible, earlier fragments taking the
    remainder; with fewer words than ``count`` the split is by character.
    Raises ``DurationNormalizationError`` if a fragment would be blank.
    """

    if count <= 0:
        raise ValueError("count must be positive")
    clean = text.strip()
    words = clean.split()
    units = words if len(words) >= count else list(clean)
    if len(units) < count:
        raise DurationNormalizationError(
            f"cannot split {len(units)} text units into {count} nonblank fragments"
        )

    quotient, remainder = divmod(len(units), count)
    chunks: list[str] = []
    offset = 0
    for idx in range(count):
        size = quotient + (idx < remainder)
        piece = units[offset : offset + size]
        offset += size
        chunk = (" ".join(piece) if units is words else "".join(piece)).strip()
        if not chunk:
            raise DurationNormalizationError(
                f"text split would create blank fragment {idx + 1}/{count}"
            )
        chunks.append(chunk)
    return chunks


def _boundaries(
    start: float,
    end: float,
    policy: DurationPolicy,
) -> list[tuple[float, float]]:
    """Partition a span into balanced, floor/ceil-aligned policy spans.

    The emitted duration is split into ``ceil(total / max_seconds)`` parts whose
    integer sizes differ by at most one, so no fragment falls below
    ``min_seconds`` (as a greedy ``max_seconds`` cut could). Inner boundaries
    are integers; the first part starts at ``start`` and the last ends at ``end``.
    """

    emitted_start = math.floor(start)
    total = policy.emitted_duration(start, end)
    part_count = math.ceil(total / policy.max_seconds)
    quotient, remainder = divmod(total, part_count)
    sizes = [quotient + (idx < remainder) for idx in range(part_count)]
    if any(size < policy.min_seconds or size > policy.max_seconds for size in sizes):
        raise DurationNormalizationError(
            f"cannot partition emitted duration {total} into "
            f"[{policy.min_seconds}, {policy.max_seconds}] second fragments"
        )

    parts: list[tuple[float, float]] = []
    cursor = start
    emitted_cursor = emitted_start
    for idx, size in enumerate(sizes):
        emitted_cursor += size
        boundary = end if idx == len(sizes) - 1 else float(emitted_cursor)
        if boundary <= cursor:
            raise DurationNormalizationError(
                f"non-increasing duration boundary {cursor!r}..{boundary!r}"
            )
        parts.append((cursor, boundary))
        cursor = boundary
    return parts


def normalize_annotation(
    annotation: Mapping[str, object],
    policy: DurationPolicy = DEFAULT_DURATION_POLICY,
) -> list[dict]:
    """Return copies of ``annotation`` that fit the duration policy.

    Annotations with non-finite timing or blank text return ``[]``. A
    zero-length or reversed span gets ``end = start + 1``. An annotation whose
    emitted duration exceeds ``max_seconds`` is split into balanced spans
    (see ``_boundaries``) with its text divided between them; each fragment
    carries ``duration_normalization`` and only the first keeps ``query``
    text, ``guidance``, and ``action``. If any fragment would be blank,
    ``DurationNormalizationError`` is raised and nothing is returned.
    """

    copied = dict(annotation)
    try:
        start = require_finite(copied.get("start", 0), "start")
        end = require_finite(copied.get("end", start), "end")
    except ValueError:
        return []

    text = str(copied.get("text") or "").strip()
    if not text:
        return []

    if end <= start:
        end = start + 1.0
        copied["end"] = end

    duration = policy.emitted_duration(start, end)
    if duration <= policy.max_seconds:
        return [copied]

    spans = _boundaries(start, end, policy)
    chunks = _text_chunks(text, len(spans))

    result: list[dict] = []
    for idx, ((chunk_start, chunk_end), chunk_text) in enumerate(zip(spans, chunks)):
        item = dict(copied)
        item["start"] = chunk_start
        item["end"] = chunk_end
        item["text"] = chunk_text
        if idx:
            if "query" in item:
                item["query"] = ""
            item.pop("guidance", None)
            item.pop("action", None)
        item["duration_normalization"] = {
            "part": idx + 1,
            "parts": len(spans),
            "original_span": [start, end],
        }
        result.append(item)
    return result


def normalize_annotations(
    annotations: Iterable[Mapping[str, object]],
    policy: DurationPolicy = DEFAULT_DURATION_POLICY,
) -> list[dict]:
    """Concatenate ``normalize_annotation`` over ``annotations`` (inputs are not mutated)."""

    normalized: list[dict] = []
    for annotation in annotations:
        normalized.extend(normalize_annotation(annotation, policy))
    return normalized
