"""Text helpers shared by the SFT, RL, and evaluation builders."""

from __future__ import annotations

import math
import re
from collections import defaultdict
from typing import MutableSequence

PROSODY_RE = re.compile(r"<\|[^|]+?\|>")
WORD_RE = re.compile(r"[A-Za-z0-9]+(?:['-][A-Za-z0-9]+)?|[\u4e00-\u9fff]")
AWPS_CAP = 6
"""Default maximum assistant words in any one second (AWPS) of a training or eval clip."""


def check_awps_max(value: int) -> None:
    """Raise ``ValueError`` unless ``1 <= value <= AWPS_CAP``."""

    if not 1 <= value <= AWPS_CAP:
        raise ValueError(f"--awps-max must be between 1 and {AWPS_CAP}")


def strip_prosody(text: str | None, *, collapse_spaces: bool = True) -> str:
    """Remove ``<|...|>`` prosody tags and strip.

    By default runs of spaces/tabs are also collapsed; the evaluation
    co-caster helpers pass ``collapse_spaces=False`` to keep inner whitespace.
    The SFT clip builder uses its own cleaner
    (:func:`data_pipeline.sft.clip_builder.clean_annotation_text`), which
    replaces only the four known tags with a space and collapses all
    whitespace.
    """

    if not text:
        return ""
    text = PROSODY_RE.sub("", text)
    if collapse_spaces:
        text = re.sub(r"[ \t]{2,}", " ", text)
    return text.strip()


def word_count(text: object) -> int:
    """Number of AWPS words (ASCII alphanumeric runs or single CJK characters)."""

    return len(WORD_RE.findall(text)) if isinstance(text, str) else 0


def turn_seconds(start: float, end: float) -> tuple[int, int]:
    """Return ``(first second, number of seconds)`` a turn's AWPS words cover.

    Both endpoints are floored, so a turn covers seconds
    ``floor(start) .. floor(end) - 1`` (at least one second). Every AWPS
    computation (SFT, RL selection, RL validation, eval) uses this span so
    that an episode kept by one stage is not rejected by another.
    """

    first = math.floor(float(start))
    return first, max(1, math.floor(float(end)) - first)


def spread_words(
    per_second: MutableSequence[int],
    first_second: int,
    start: int,
    duration: int,
    words: int,
) -> None:
    """Add ``words`` evenly over ``duration`` seconds beginning at ``start``.

    ``per_second[i]`` counts second ``first_second + i``; seconds outside the
    sequence are ignored. Remainder words go to the earliest seconds.
    """

    base, remainder = divmod(words, duration)
    for offset in range(duration):
        index = start + offset - first_second
        if 0 <= index < len(per_second):
            per_second[index] += base + (1 if offset < remainder else 0)


def slice_utterance_per_second(start: float, end: float, text: str) -> list[tuple[int, str]]:
    """Assign each word of an utterance to the integer second of its midpoint.

    Word ``i`` of ``N`` lands in ``floor(start + (i + 0.5) / N * (end - start))``.
    Returns ``[(second, joined_words), ...]`` in ascending order, skipping
    seconds without words. A non-positive span returns the whole text at
    ``int(start)``.
    """

    words = text.split()
    if not words:
        return []
    count = len(words)
    duration = end - start
    if duration <= 0:
        return [(int(start), text)]
    buckets: dict[int, list[str]] = defaultdict(list)
    for index, word in enumerate(words):
        buckets[int(math.floor(start + (index + 0.5) / count * duration))].append(word)
    return [(second, " ".join(buckets[second])) for second in sorted(buckets)]
