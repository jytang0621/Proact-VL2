"""Helpers shared by the MM-TrajQ evaluation judge and the RL reward judge.

Both sides use the same system prompts (``mm_trajq_prompts``), the same
frame selection, frame encoding and transcript clipping, the same multimodal
message layout, the same JSON score parsing, and the same reference-GT,
cocaster and per-rollout blocks of the user message. Each side frames its own
user message around those blocks:
``mm_trajq_eval_prompts.build_mm_trajq_user_text`` (one output, scored as
rollout R1) and ``rl/recipe/proactive/reward_function.py`` (one GRPO group,
scored as R1..Rn).
"""
from __future__ import annotations

import base64
import io
import json
import re
from typing import Optional

from proactvl.metrics.task_type import (
    TASK_GUIDANCE,
    TASK_SLIDECAST,
    normalize_task_type,
)
from proactvl.metrics.mm_trajq_prompts import (
    MM_TRAJQ_SYSTEM_COMMENTARY,
    MM_TRAJQ_SYSTEM_GUIDANCE,
    MM_TRAJQ_SYSTEM_SLIDECAST,
)

MM_TRAJQ_SCORE_KEY = "MM-TrajQ score"
DEFAULT_MAX_FRAMES = 50
DEFAULT_FRAME_MAX_SIDE = 512


def mm_trajq_system_for(task_type: str) -> str:
    """System prompt for a task type (raw RL ``task_type`` or normalized eval type)."""
    kind = normalize_task_type(tag=task_type)
    if kind == TASK_GUIDANCE:
        return MM_TRAJQ_SYSTEM_GUIDANCE
    if kind == TASK_SLIDECAST:
        return MM_TRAJQ_SYSTEM_SLIDECAST
    return MM_TRAJQ_SYSTEM_COMMENTARY


def clip_for_judge(text: str, limit: int = 500) -> str:
    """Collapse whitespace and truncate to ``limit`` characters."""
    normalized = re.sub(r"\s+", " ", str(text or "")).strip()
    if len(normalized) <= limit:
        return normalized
    return normalized[:max(0, limit - 3)].rstrip() + "..."


def persona_for_mm_trajq(text: str, limit: int = 1200) -> str:
    """Clip persona prose without dropping its appended speaking cadence."""
    value = str(text or "").strip()
    if len(value) <= limit:
        return value
    marker = "Speaking cadence:"
    cadence_at = value.rfind(marker)
    if cadence_at < 0:
        return value[:max(0, limit - 3)].rstrip() + "..."
    cadence = value[cadence_at:].strip()
    if len(cadence) >= limit:
        return cadence[:max(0, limit - 3)].rstrip() + "..."
    head_budget = limit - len(cadence) - len("\n...\n")
    return value[:head_budget].rstrip() + "\n...\n" + cadence


def subsample_seconds(seconds: list[int], max_frames: int) -> list[int]:
    """Uniformly subsample ``seconds`` to at most ``max_frames`` entries."""
    if len(seconds) <= max_frames:
        return seconds
    step = len(seconds) / max_frames
    return [seconds[int(i * step)] for i in range(max_frames)]


def png_data_url(arr, max_side: int) -> str:
    """Downscale an HxWx3 uint8 frame to ``max_side`` and return a PNG data URL."""
    from PIL import Image

    img = Image.fromarray(arr)
    img.thumbnail((max_side, max_side))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/png;base64,{b64}"


def _timeline(seconds, texts, label_offset: int) -> str:
    """One ``  <clip second>s: <text>`` line per second; empty text is ``(silent)``."""
    return "".join(
        f"  {sec - label_offset:>4d}s: {text if text else '(silent)'}\n"
        for sec, text in zip(seconds, texts)
    )


def reference_gt_block(seconds, gt_texts, label_offset: int, reader: str) -> str:
    """Reference GT track of the user message; ``reader`` names who need not
    match it ("R1" in evaluation, "rollouts" in the RL reward)."""
    return (
        "\nReference GT (one valid track; not the only correct answer; "
        f"{reader} need not match it word-for-word):\n"
        + _timeline(seconds, gt_texts, label_offset)
    )


# Wording of the cocaster block for one evaluated output (presented as R1)
# and for a GRPO group of rollouts.
_COCASTER_WORDING = {
    "single": {
        "owner": "R1's",
        "subject": "R1",
        "overlap": "If R1 opens its own turn in that same second, it is "
                   "talking over the partner — a timing defect; lower the score.",
        "handoff": "If R1 picks up, builds on, or responds to what the partner "
                   "just said there, that has GOOD timing.",
    },
    "group": {
        "owner": "each rollout's",
        "subject": "the rollout",
        "overlap": "A rollout that opens its own turn in that same second is "
                   "talking over the partner — a timing defect; lower it.",
        "handoff": "A rollout that picks up, builds on, or responds to what the "
                   "partner just said there has GOOD timing.",
    },
}


def cocaster_source_block(seconds, cocaster_texts, label_offset: int,
                          *, single: bool) -> str:
    """Cocaster SOURCE track with the turn-taking instructions, or '' when the
    partner says nothing in ``seconds``. ``single`` selects the wording for one
    evaluated output (R1) instead of a group of rollouts."""
    texts = list(cocaster_texts)
    if not any(texts):
        return ""
    w = _COCASTER_WORDING["single" if single else "group"]
    return (
        "\nCocaster SOURCE track (when the OTHER speaker physically spoke, "
        "second-by-second). The model receives each line on the following "
        f"assistant turn. Part of {w['owner']} score is its TURN-TAKING and "
        "physical overlap relative to this partner. Do NOT require "
        f"{w['subject']} to reproduce the partner's words — judge only WHEN and "
        "HOW appropriately it speaks relative to them:\n"
        "  - A cocaster line ending in '...' means the partner is still "
        f"mid-utterance (still speaking). {w['overlap']}\n"
        "  - A line ending in '.', '!' or '?', or a '(silent)' second right "
        f"after the partner's line, is a natural handoff. {w['handoff']}\n"
        "  - Staying silent while the partner is carrying the moment is correct "
        "and must NOT be penalized.\n"
        + _timeline(seconds, texts, label_offset)
    )


def rollout_block(rollout_id: str, track_name: str, seconds, pred_texts,
                  label_offset: int) -> str:
    """Per-second block of one candidate; each text is clipped to 500 characters."""
    return f"\n=== [{rollout_id}] per-second {track_name} ===\n" + "".join(
        f"  {sec - label_offset:>4d}s: {clip_for_judge(text, 500)}\n"
        for sec, text in zip(seconds, pred_texts)
    )


def vision_user_content(text: str, frames_b64: list[tuple[int, str]],
                        frame_label_offset: int = 0) -> list[dict]:
    """User content: the text block, then a ``[frame @ Ns]`` caption and image per frame.

    ``frame_label_offset`` is subtracted from each frame's absolute second so
    captions use the same clip-relative seconds as the transcript.
    """
    content: list[dict] = [{"type": "text", "text": text}]
    for sec, url in frames_b64:
        content.append({"type": "text", "text": f"[frame @ {sec - frame_label_offset}s]"})
        content.append({"type": "image_url", "image_url": {"url": url, "detail": "low"}})
    return content


_RE_FIX_STR_STR = re.compile(r'("\s*)\n(\s*")')
_RE_FIX_STR_KEY = re.compile(r'("\s*)\n(\s*"[^"\n]+"\s*:)')
_RE_FIX_ARR_KEY = re.compile(r'(\]\s*)\n(\s*"[^"\n]+"\s*:)')
_RE_FIX_OBJ_KEY = re.compile(r'(\}\s*)\n(\s*"[^"\n]+"\s*:)')
_RE_FIX_NUM_KEY = re.compile(r'(\d\s*)\n(\s*"[^"\n]+"\s*:)')


def _repair_json_commas(s: str) -> str:
    """Insert commas missing at line breaks in judge JSON.

    JSON strings cannot span lines, so a line ending in ``"``, ``]``, ``}`` or
    a digit followed by a line starting with a string or ``"key":`` is treated
    as a missing comma.
    """
    s = _RE_FIX_STR_STR.sub(r'\1,\n\2', s)
    s = _RE_FIX_STR_KEY.sub(r'\1,\n\2', s)
    s = _RE_FIX_ARR_KEY.sub(r'\1,\n\2', s)
    s = _RE_FIX_OBJ_KEY.sub(r'\1,\n\2', s)
    s = _RE_FIX_NUM_KEY.sub(r'\1,\n\2', s)
    return s


def parse_json_obj(text: Optional[str]) -> Optional[dict]:
    """Parse the judge's JSON object reply, tolerating minor format drift.

    Tried in order: the whole reply; the outermost ``{...}`` span (markdown
    fences or surrounding prose); that span after ``_repair_json_commas``.
    Returns ``None`` when all three fail.
    """
    if not text:
        return None
    s = text.strip()
    try:
        obj = json.loads(s)
        if isinstance(obj, dict):
            return obj
    except json.JSONDecodeError:
        pass
    m = re.search(r"\{.*\}", s, flags=re.DOTALL)
    if not m:
        return None
    candidate = m.group(0)
    try:
        obj = json.loads(candidate)
        if isinstance(obj, dict):
            return obj
    except json.JSONDecodeError:
        pass
    try:
        obj = json.loads(_repair_json_commas(candidate))
        if isinstance(obj, dict):
            return obj
    except json.JSONDecodeError:
        return None
    return None


def mm_trajq_score_value(item: dict):
    """Raw MM-TrajQ score of one parsed ``scores`` entry, or None."""
    return item.get(MM_TRAJQ_SCORE_KEY)


def score_int(value, lo: int = 1, hi: int = 10) -> Optional[int]:
    """Integer score in ``[lo, hi]``; None if there is none.

    A numeric value must be a whole number inside the range (``7`` or ``7.0``);
    fractional or out-of-range values give None so the caller retries, as for
    LiveU/FinalQ. A string without a number uses its first standalone 1-10
    (e.g. ``"7/10"``)."""
    if isinstance(value, bool):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        m = re.search(r"\b(10|[1-9])\b", str(value or ""))
        if not m:
            return None
        number = float(m.group(1))
    if not number.is_integer() or not lo <= number <= hi:
        return None
    return int(number)
