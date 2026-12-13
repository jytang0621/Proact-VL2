"""Talkativeness (speaking-cadence) labels for training and evaluation clips.

The talkativeness of a clip is the active speaker's speaking density: the
fraction of one-second steps in ``[video_begin, video_end)`` covered by a
non-silent, non-user utterance. ``compute_density`` uses the same
second-counting convention as the RL reward's silent rate.

Densities fall into four fixed ``LEVELS`` whose boundaries (0.40 / 0.55 / 0.70)
are the rounded quartiles of the per-clip density on the RL training split.
Each level has task-specific descriptions that are appended to the persona as
a ``Speaking cadence:`` attribute (``persona_with_cadence``).
"""
from __future__ import annotations

import hashlib

from proactvl.metrics.task_type import (
    TASK_GUIDANCE,
    TASK_SLIDECAST,
    normalize_task_type,
)
from proactvl.utils.silence import is_silent_text

__all__ = [
    "compute_density", "LEVELS", "bucket_for_density",
    "cadence_text", "persona_with_cadence", "label_for", "STRUCT_FIELDS",
]

def _is_user_item(it: dict) -> bool:
    role = it.get("role")
    if role is not None:
        return role == "user"
    return it.get("speaker") == "user"


def _item_text(it: dict):
    if "ground_truth" in it:
        return it.get("ground_truth")
    return it.get("text")


def compute_density(items, video_begin, video_end) -> float:
    """Active-speaker speaking density on the reward's exact scale.

    ``items`` may be RL ``turns`` ({start, end, ground_truth}) or SFT/eval
    ``annotations`` ({start, end, role/speaker, text}); user turns and silent
    utterances are excluded.  Returns a float in ``[0, 1]``.
    """
    cs = int(float(video_begin))
    ce = int(float(video_end)) if float(video_end) > float(video_begin) else cs
    dur = max(1, ce - cs)
    active: set[int] = set()
    for it in items or []:
        if _is_user_item(it):
            continue
        txt = _item_text(it)
        if txt is not None and is_silent_text(txt):
            continue
        if "start" not in it or "end" not in it:
            continue
        try:
            s = int(float(it["start"])); e = int(float(it["end"]))
        except (TypeError, ValueError):
            continue
        for sec in range(s, max(s + 1, e)):
            if cs <= sec < ce:
                active.add(sec)
    return min(1.0, len(active) / dur)


LEVELS = [
    ("sparse",     0.00, 0.40),
    ("balanced",   0.40, 0.55),
    ("talkative",  0.55, 0.70),
    ("continuous", 0.70, 1.01),
]

STRUCT_FIELDS = ("talk_level", "talk_target_lo", "talk_target_hi", "talk_density_gt")


def bucket_for_density(d: float):
    """Return (level_name, lo, hi) for a density value."""
    for name, lo, hi in LEVELS:
        if lo <= d < hi:
            return name, lo, hi
    name, lo, hi = LEVELS[-1]
    return name, lo, hi


_DESCRIPTORS = {
    "guidance": {
        "sparse": [
            "You guide sparingly. You stay quiet while the user is making clear progress and "
            "speak up only at the moments that genuinely need it — a correction, a next step "
            "they are about to miss, or a safety cue. Your interjections are short and "
            "purposeful, with long stretches of silence in between rather than a constant voice "
            "in their ear.",
            "You are a hands-off guide who trusts the user to work. Most of the time you watch "
            "in silence, stepping in only when there is something truly useful to add — a mistake "
            "to catch or a key instruction for the next step. Expect far more silence than "
            "speech, and keep each remark brief.",
        ],
        "balanced": [
            "You guide at a steady, moderate pace. You speak up for roughly half of the activity "
            "— calling out the important steps and checking in — while leaving comfortable gaps "
            "for the user to act on their own. You are present and helpful without narrating "
            "every single motion.",
            "You keep a balanced presence: enough talk to keep the user oriented through each "
            "step, but with real pauses where you let them work undisturbed. You alternate "
            "naturally between a useful prompt and a stretch of quiet observation.",
        ],
        "talkative": [
            "You are an attentive, talkative guide. You keep up a fairly steady stream of "
            "step-by-step direction, narrating what to do and flagging what is coming next, with "
            "only short gaps between prompts. The user rarely goes more than a moment without a "
            "useful word from you.",
            "You guide actively and verbally, walking the user through the task in near-continuous "
            "prompts. You describe each step, anticipate the next, and fill most of the time with "
            "helpful direction, pausing only briefly between thoughts.",
        ],
        "continuous": [
            "You are a constant, play-by-play guide. There is almost no silence — you narrate the "
            "task moment by moment, describing every step, cueing each transition, and keeping an "
            "unbroken thread of instruction from start to finish.",
            "You talk the user through the entire activity without let-up. You fill the airtime "
            "densely with continuous direction — each action narrated, each next step queued — so "
            "the user always has your voice leading them.",
        ],
    },
    "commentary": {
        "sparse": [
            "You are an economical narrator who lets the action breathe. You stay silent through "
            "most of the moment-to-moment play, speaking up only when something genuinely "
            "noteworthy happens — a turning point, a key decision, a detail the audience would "
            "miss. Your turns are short and well-spaced, with comfortable silences between them "
            "rather than a running stream of talk.",
            "You comment selectively and sparingly. Long stretches pass without a word; you save "
            "your voice for the highlights and the moments that truly matter, then drop back into "
            "silence. Brevity and restraint define your style far more than constant chatter.",
        ],
        "balanced": [
            "You narrate at a measured, even pace. You cover the important beats and add color "
            "for about half the time, while leaving room for the action to speak for itself. You "
            "are engaged but unhurried, trading off naturally between commentary and quiet.",
            "You keep a moderate commentary rhythm — present and lively on the key moments, but "
            "content to fall silent in between. Roughly half talk, half pause; you do not feel "
            "the need to fill every second.",
        ],
        "talkative": [
            "You are an energetic, talkative commentator. You keep up a fairly steady stream of "
            "play-by-play, narrating the action and layering in observations with only short "
            "pauses between turns. There is rarely a long silence — you stay on top of the "
            "moment.",
            "You commentate actively, filling most of the time with narration and analysis. You "
            "follow the action closely and keep talking through it, leaving only brief gaps to "
            "breathe before the next remark.",
        ],
        "continuous": [
            "You are a nonstop, play-by-play commentator. There is almost no dead air — as one "
            "thought lands you are onto the next, calling the action beat by beat and keeping the "
            "energy continuous from start to finish.",
            "You narrate relentlessly, filling virtually every second with commentary. The action "
            "never outruns your voice; you keep an unbroken running call, pausing only momentarily "
            "before pressing on.",
        ],
    },
    "slidecast": {
        "sparse": [
            "You play the lighter role in this two-host conversation. Your co-host carries most of "
            "the explaining; you chime in briefly — a quick agreement, a short clarifying "
            "question, a one-line reaction — and then hand the floor back. Expect to speak much "
            "less than your partner, in short, well-timed beats.",
            "You are the supporting voice here. You let your co-host do the bulk of the talking "
            "and the heavy explanation, contributing brief interjections and prompts that keep the "
            "dialogue moving rather than long passages of your own. Short and occasional is the "
            "right feel.",
        ],
        "balanced": [
            "You and your co-host share the floor roughly evenly. You trade explanations back and "
            "forth — one of you sets something up, the other builds on it — so neither voice "
            "dominates. Expect a fairly even split of talk time and natural hand-offs.",
            "This is an even two-hander. You carry about half the conversation, alternating with "
            "your co-host in a balanced back-and-forth: you take some points fully, hand others "
            "off, and keep the give-and-take roughly equal.",
        ],
        "talkative": [
            "You take the lead in this conversation. You do most of the explaining and carry the "
            "thread across slides, while your co-host mainly reacts and asks the occasional "
            "question. Expect to hold the floor for the larger share of the time, in fuller turns.",
            "You are the primary voice here, driving the discussion and unpacking most of the "
            "content yourself. Your co-host chimes in to react or nudge, but you carry the bulk of "
            "the talk with longer, more frequent turns.",
        ],
        "continuous": [
            "You dominate this conversation almost entirely. You carry the explanation end to end "
            "with long, frequent turns, while your co-host only occasionally interjects. There is "
            "very little space left for your partner — you keep the floor and the momentum.",
            "You are overwhelmingly the lead voice. You narrate and explain in a near-continuous "
            "stream, with your co-host reduced to brief, sporadic reactions. Expect to fill most "
            "of the airtime yourself.",
        ],
    },
}


def _norm_task(task_type: str) -> str:
    """``_DESCRIPTORS`` key for a task type, tag, or dataset name."""
    kind = normalize_task_type(tag=task_type)
    if kind == TASK_GUIDANCE:
        return "guidance"
    if kind == TASK_SLIDECAST:
        return "slidecast"
    return "commentary"


def _variant_index(seed: str, n: int) -> int:
    if n <= 1:
        return 0
    h = int(hashlib.md5(str(seed).encode("utf-8")).hexdigest(), 16)
    return h % n


def cadence_text(level: str, task_type: str, seed: str = "") -> str:
    """Detailed multi-sentence cadence description for (level, task_type).

    ``seed`` (e.g. the question_id) deterministically picks among variants.
    """
    task = _norm_task(task_type)
    variants = _DESCRIPTORS[task].get(level) or _DESCRIPTORS[task]["balanced"]
    return variants[_variant_index(seed, len(variants))]


_CADENCE_PREFIX = "Speaking cadence: "


def persona_with_cadence(persona: str, level: str, task_type: str, seed: str = "") -> str:
    """Append the detailed cadence description to a persona string as a new attribute.

    Idempotent: if a ``Speaking cadence:`` line is already present it is replaced.
    """
    desc = cadence_text(level, task_type, seed)
    base = (persona or "").rstrip()
    idx = base.find("\n\n" + _CADENCE_PREFIX)
    if idx != -1:
        base = base[:idx].rstrip()
    elif base.startswith(_CADENCE_PREFIX):
        base = ""
    block = _CADENCE_PREFIX + desc
    return f"{base}\n\n{block}" if base else block


def label_for(density: float, task_type: str, seed: str = "") -> dict:
    """Full label bundle for a clip: structured target fields + cadence text."""
    level, lo, hi = bucket_for_density(density)
    return {
        "talk_level": level,
        "talk_target_lo": round(lo, 4),
        "talk_target_hi": round(hi, 4),
        "talk_density_gt": round(float(density), 4),
        "cadence_text": cadence_text(level, task_type, seed),
    }

