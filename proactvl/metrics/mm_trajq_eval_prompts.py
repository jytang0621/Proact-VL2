"""MM-TrajQ evaluation user prompt (one model output, scored as rollout R1).

The system prompts, frame layout and JSON response contract are shared with the
RL reward through ``mm_trajq_judge`` and ``mm_trajq_prompts``, and so are the
reference-GT, cocaster and per-rollout blocks of the user message
(``mm_trajq_judge.reference_gt_block`` / ``cocaster_source_block`` /
``rollout_block``). The task framing and reminders here differ from the
reward's user message
(``rl/recipe/proactive/reward_function.py::_score_mm_trajq_cross_rollout``),
which frames a group of n rollouts and uses longer per-task reminders.

The shared system prompt asks for one ``scores`` entry per rollout and calls
returning only R1 a protocol violation; evaluation shows a single rollout, so
the user message asks for exactly one object, for R1. Both texts are kept as
used for the reported results.
"""

from proactvl.metrics.task_type import (
    TASK_GUIDANCE,
    TASK_SLIDECAST,
    normalize_task_type,
)
from proactvl.metrics.mm_trajq_judge import (
    cocaster_source_block,
    parse_json_obj,
    persona_for_mm_trajq,
    reference_gt_block,
    rollout_block,
)


def parse_mm_trajq_result(text):
    """Return the first entry for rollout R1 in the judge's ``scores`` list."""
    obj = parse_json_obj(text)
    if obj is None:
        return None
    scores = obj.get("scores")
    if not isinstance(scores, list):
        return None
    for item in scores:
        if isinstance(item, dict) and str(item.get("id", "")).strip() == "R1":
            return item
    return None


def _task_framing(task_type: str, query: str, persona: str):
    kind = normalize_task_type(tag=task_type)
    persona = (persona or "").strip()
    persona_block = (
        "Persona (binding evaluation condition):\n"
        + persona_for_mm_trajq(persona)
        if persona else ""
    )

    if kind == TASK_GUIDANCE:
        header = (
            "Task: GUIDANCE (egocentric, step-by-step assistance).\n"
            f"User query: {query}\n"
            f"{persona_block}\n\n"
            "The frames are provided once. The reference GT script is shown "
            "first, then rollout R1's per-second guidance is presented in its "
            "own block. Read R1 end-to-end as one continuous track before "
            "scoring.\n"
        )
        reminder = (
            "\nReminder: score R1 independently against the frames and persona "
            "using the system rubric exactly. Enforce the actionability and "
            "action-onset gates, missed-opportunity caps, persona cadence, and "
            "hallucinated-state rules. Later action proves correspondence, not "
            "that an after-onset instruction was proactive."
        )
        track_name = "guidance"
    elif kind == TASK_SLIDECAST:
        header = (
            "Task: SLIDECAST (two-host podcast over slides).\n"
            f"Query / episode framing: {query}\n"
            f"{persona_block}\n\n"
            "The frames are provided once. The reference GT host track is "
            "shown first, then rollout R1's per-second host turns are presented "
            "in its own block. Read R1 end-to-end as one continuous hosting "
            "track before scoring.\n"
        )
        reminder = (
            "\nReminder: score R1 independently against the frames, persona, "
            "and co-host context using the system rubric exactly. Require all "
            "three dimensions, apply the slide-anchor and information-gain "
            "gates clause-locally, and enforce the stated hard caps."
        )
        track_name = "host turns"
    else:
        header = (
            "Task: COMMENTARY (live play-by-play).\n"
            f"Query: {query}\n"
            f"{persona_block}\n\n"
            "The frames are provided once. The reference GT script is shown "
            "first, then rollout R1's per-second commentary is presented in "
            "its own block. Use the complete frame sequence to establish what "
            "happened and when, then follow R1 chronologically and align every "
            "line with that event timeline.\n"
        )
        reminder = (
            "\nReminder: score R1 independently against the frames using the "
            "system rubric exactly. Enforce live-beat coverage, the strict "
            "discriminative-cue test, stage-boundary latency, setup/commitment "
            "coverage caps, and the safe-generic and analysis-dominance gates."
        )
        track_name = "commentary"
    return header, reminder, track_name


def build_mm_trajq_user_text(task_type: str, query: str, persona: str,
                           seconds, label_offset: int, pred_by_sec,
                           gt_by_sec, cocaster_by_sec) -> str:
    """Build the one-rollout counterpart of the RL cross-rollout MM-TrajQ user prompt.

    The GT, cocaster and R1 tracks list only ``seconds`` (the decoded frame
    seconds); lines at other seconds are omitted."""
    header, reminder, track_name = _task_framing(task_type, query, persona)
    seconds = list(seconds)
    lines = [
        header,
        reference_gt_block(seconds, [gt_by_sec.get(str(sec), "") for sec in seconds],
                           label_offset, reader="R1"),
        cocaster_source_block(seconds,
                              [cocaster_by_sec.get(str(sec), "") for sec in seconds],
                              label_offset, single=True),
        rollout_block("R1", track_name, seconds,
                      [pred_by_sec.get(str(sec), "(silent)") for sec in seconds],
                      label_offset),
    ]
    lines.append(reminder)
    lines.append(
        "\nReturn JSON only with exactly 1 score object for rollout R1. "
        "Do NOT omit it."
    )
    return "".join(lines)

