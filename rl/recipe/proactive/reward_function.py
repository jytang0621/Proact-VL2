"""MM-TrajQ reward for Proact-VL2 RL (paper Eq. 3-5).

For each GRPO rollout group, one multimodal judge call scores every rollout's
complete trajectory on a 1-10 MM-TrajQ scale, given sampled video frames, the
reference track, the partner track, and the persona. The reward is

    reward = w_mm_trajq * MM-TrajQ / 10 - P_len

where P_len is the length penalty. Judge requests are retried; a rollout the
judge still could not score (request failures, replies missing its score, or no
video/frames) is handled as in TRL's GRPOTrainer: it gets ``reward_valid = 0``,
is left out of its group's GRPO mean / std, gets advantage 0, and a warning is
logged (the patched verl reads ``reward_valid``; see rl/changes/verl_patch.diff).
Authentication, permission and unknown-model errors still stop training, as
does a judge that scores no rollout in ``REWARD_JUDGE_MAX_FAILED_GROUPS``
consecutive groups (e.g. an endpoint that rejects JSON mode or image input).
F1, onset timing, and co-host compliance are
logged as diagnostics only. The MM-TrajQ system prompts and judge helpers are
shared with the evaluation code through ``proactvl.metrics.mm_trajq_judge``.

The judge is any OpenAI-compatible chat endpoint; see
``proactvl.metrics.gpt_client_utils`` for the configuration.

Environment variables (default):
    REWARD_W_MM_TRAJQ (2.0)                  weight of MM-TrajQ / 10
    REWARD_W_LENGTH_PENALTY (1.0)            maximum length penalty; 0 disables it
    REWARD_LENGTH_MAX_WORDS (6)              words per second before the penalty
    REWARD_LENGTH_PENALTY_SCALE_WORDS (6)    overshoot words per penalty unit
    REWARD_LENGTH_PENALTY_NORM_REF (10.0)    units at which the penalty saturates
    REWARD_LENGTH_PENALTY_ELLIPSIS_WORDS (6) words charged per mid-turn ellipsis
    REWARD_JUDGE_MAX_FRAMES (50)             frames sent to the judge
    REWARD_JUDGE_FRAME_PX (512)              longer side of each judge frame
    REWARD_JUDGE_MAX_RETRIES (5)             attempts per judge request
    REWARD_JUDGE_PARSE_RETRIES (3)           judge calls per group while its
                                             reply misses rollout scores
    REWARD_JUDGE_MAX_FAILED_GROUPS (16)      stop training after this many
                                             consecutive groups the judge scored
                                             no rollout of (0 disables the check)
    JUDGE_RESPONSE_LOG_LIMIT (0)             log the first N judge prompts and
                                             responses (-1: all)
"""
from __future__ import annotations

import json as _json
import logging
import os
import re
import threading
import time
from typing import List, Optional

from rl.recipe.proactive.partner_timing import (
    TRACK_SOURCE,
    load_partner_track,
    sibling_manifest,
    sibling_source,
)
# Importing rl.verl_ext also registers the proactvl_cross_rollout reward
# manager in the reward worker.
from rl.verl_ext.proactvl_reward_manager import TURN_DELIM
from proactvl.data.video_frame_cache import get_frame_cache_reader
from proactvl.metrics.gpt_client_utils import (
    LLMError,
    chat_completion,
    default_model,
    is_fatal_judge_error,
    raise_judge_unavailable,
)
from proactvl.metrics.task_type import (
    TASK_GUIDANCE,
    TASK_SLIDECAST,
    normalize_task_type,
)
from proactvl.metrics.mm_trajq_judge import (
    DEFAULT_FRAME_MAX_SIDE,
    DEFAULT_MAX_FRAMES,
    cocaster_source_block,
    mm_trajq_score_value,
    parse_json_obj,
    persona_for_mm_trajq,
    png_data_url,
    reference_gt_block,
    rollout_block,
    score_int,
    subsample_seconds,
    vision_user_content,
    mm_trajq_system_for,
)
from proactvl.utils.silence import is_silent_text as is_silent

logger = logging.getLogger(__name__)



_PARTNER_TEXT_PATH = os.environ.get("PROACTVL_PARTNER_TEXT_INDEX", "")
_PARTNER_SOURCE_TEXT_PATH = os.environ.get(
    "PROACTVL_PARTNER_SOURCE_TEXT_INDEX",
    str(sibling_source(_PARTNER_TEXT_PATH)) if _PARTNER_TEXT_PATH else "",
)
_PARTNER_TIMING_MANIFEST_PATH = os.environ.get(
    "PROACTVL_PARTNER_TIMING_MANIFEST",
    str(sibling_manifest(_PARTNER_TEXT_PATH)) if _PARTNER_TEXT_PATH else "",
)
_PARTNER_HISTORY_RE = re.compile(r"<history>(.*?)</history>", flags=re.DOTALL)


def _clean_partner_text(raw: str) -> str:
    if not raw:
        return ""
    match = _PARTNER_HISTORY_RE.search(raw)
    return (match.group(1) if match else raw).strip()


def _source_partner_text_for(qid: str, turn_id: int) -> str:
    if not qid:
        return ""
    track = load_partner_track(
        _PARTNER_SOURCE_TEXT_PATH, TRACK_SOURCE, _PARTNER_TIMING_MANIFEST_PATH
    )
    episode = track.get(qid) or {}
    return _clean_partner_text(episode.get(str(turn_id)) or "")


_JUDGE_RESPONSE_LIMIT = int(os.environ.get("JUDGE_RESPONSE_LOG_LIMIT", "0"))
_judge_response_counts: dict[str, int] = {}
_judge_response_lock = threading.Lock()


def _log_judge_response(judge_name: str, response: Optional[str],
                         extra: str = "",
                         system_prompt: Optional[str] = None,
                         user_prompt: Optional[str] = None) -> None:
    """Dump a judge model call (prompt + response) to the logger.

    Disabled by default; set ``JUDGE_RESPONSE_LOG_LIMIT=N`` to log the first N
    calls per judge (``-1`` = all). Output is bracketed with sentinels so it's
    grep-able in train.log:
        [JUDGE_PROMPT name=... call=...]
        --- system ---
        ...
        --- user ---
        ...
        [/JUDGE_PROMPT]
        [JUDGE_RESPONSE name=... call=...] ... [/JUDGE_RESPONSE]

    ``system_prompt`` / ``user_prompt`` are optional. For the MM-TrajQ judge,
    callers pass only the text portion of the user prompt (image data URLs
    would flood the log). Prompt and response are emitted as a single
    ``logger.warning`` so the multi-line record stays contiguous.
    """
    if _JUDGE_RESPONSE_LIMIT == 0:
        return
    with _judge_response_lock:
        n = _judge_response_counts.get(judge_name, 0)
        if _JUDGE_RESPONSE_LIMIT > 0 and n >= _JUDGE_RESPONSE_LIMIT:
            return
        _judge_response_counts[judge_name] = n + 1
        call_idx = n + 1
    extra_suffix = f" {extra}" if extra else ""
    prompt_block = ""
    if system_prompt is not None or user_prompt is not None:
        prompt_block = (
            f"\n[JUDGE_PROMPT name={judge_name} call={call_idx}]{extra_suffix}\n"
            f"--- system ---\n"
            f"{system_prompt if system_prompt is not None else '<None>'}\n"
            f"--- user ---\n"
            f"{user_prompt if user_prompt is not None else '<None>'}\n"
            f"[/JUDGE_PROMPT]"
        )
    response_block = (
        f"\n[JUDGE_RESPONSE name={judge_name} call={call_idx}]{extra_suffix}\n"
        f"{response if response is not None else '<None>'}\n"
        f"[/JUDGE_RESPONSE]"
    )
    logger.warning("%s%s", prompt_block, response_block)


def _cocaster_compliance(qid: str, video_begin: int,
                          pred_per_frame: list) -> dict:
    """Count cocaster-active seconds and how many of them the model stayed
    silent on. Returns a flat dict ready for the reward `diag`:

      cocaster_n_active     int      # of seconds with non-empty partner text
      cocaster_n_compliant  int      # of those where is_silent(pred) is True
      cocaster_n_interrupt  int      # = n_active - n_compliant
      cocaster_compliance   float|None  # n_compliant/n_active; None if no cocaster
      cocaster_turns        list[dict]  # [{sec, cc, pr, ok}] for each active sec

    The cocaster index is keyed by ``turn_id = sec - video_begin``.
    Episodes without a partner track (single-speaker clips) have no entry in
    it, so they yield all-zero counts and ``cocaster_compliance=None``.
    """
    n_active = 0
    n_compliant = 0
    turns: list[dict] = []
    if qid:
        for sec, pred in pred_per_frame:
            sec_int = int(sec)
            turn_id = sec_int - int(video_begin)
            if turn_id < 0:
                continue
            cc = _source_partner_text_for(qid, turn_id)
            if not cc:
                continue
            n_active += 1
            ok = is_silent(pred or "")
            if ok:
                n_compliant += 1
            turns.append({
                "sec": sec_int,
                "cc": str(cc),
                "pr": str(pred or ""),
                "ok": bool(ok),
            })
    compliance = (float(n_compliant) / n_active) if n_active > 0 else None
    return {
        "cocaster_n_active": int(n_active),
        "cocaster_n_compliant": int(n_compliant),
        "cocaster_n_interrupt": int(n_active - n_compliant),
        "cocaster_compliance": compliance,
        "cocaster_turns": turns,
    }


def parse_solution_str(solution_str: str) -> List[str]:
    """Split a rollout into one assistant turn per second.

    The ``proactvl_cross_rollout`` reward manager joins the (already stripped)
    assistant turns with ``TURN_DELIM``.
    """
    return solution_str.split(TURN_DELIM)


def _align_pred_per_frame(solution_str, timestamps):
    preds = parse_solution_str(solution_str)
    n = min(len(preds), len(timestamps))
    if len(preds) != len(timestamps):
        logger.warning(
            "preds/timestamps length mismatch (%d vs %d); truncating to %d",
            len(preds), len(timestamps), n,
        )
    return [(int(timestamps[i]), preds[i]) for i in range(n)]


def _gt_active_seconds(turns: list[dict]) -> set[int]:
    """Seconds covered by a non-silent GT turn ({start, end, ground_truth})."""
    out: set[int] = set()
    for t in turns:
        gt = t.get("ground_truth", "")
        if not isinstance(gt, str) or is_silent(gt):
            continue
        try:
            s = int(float(t["start"])); e = int(float(t["end"]))
        except (KeyError, TypeError, ValueError):
            continue
        for sec in range(s, max(s + 1, e)):
            out.add(sec)
    return out


def _gt_turns_for_judge(turns: list[dict]) -> list[dict]:
    """Compact representation of GT for LLM-judge prompts."""
    rows = []
    for t in turns:
        gt = t.get("ground_truth", "")
        if not isinstance(gt, str) or is_silent(gt):
            continue
        try:
            sec = int(float(t.get("start") or 0))
        except (TypeError, ValueError):
            continue
        rows.append({"second": sec, "text": gt.strip()})
    rows.sort(key=lambda x: x["second"])
    return rows


def _f1_active(gt_set: set[int], pred_set: set[int]) -> dict:
    if not gt_set and not pred_set:
        return {"precision": 1.0, "recall": 1.0, "f1": 1.0,
                "tp": 0, "fp": 0, "fn": 0}
    tp = len(gt_set & pred_set)
    fp = len(pred_set - gt_set)
    fn = len(gt_set - pred_set)
    p = tp / (tp + fp) if (tp + fp) else 0.0
    r = tp / (tp + fn) if (tp + fn) else 0.0
    f = 2 * p * r / (p + r) if (p + r) else 0.0
    return {"precision": p, "recall": r, "f1": f, "tp": tp, "fp": fp, "fn": fn}


TIMEDIFF_TOL = 5
TIMEDIFF_PENALTY = float(TIMEDIFF_TOL)


def _detect_onsets(seconds_active: set[int]) -> list[int]:
    s = sorted(seconds_active)
    if not s:
        return []
    onsets = [s[0]]
    for prev, cur in zip(s, s[1:]):
        if cur != prev + 1:
            onsets.append(cur)
    return onsets


def _time_diff(gt_active: set[int], pred_active: set[int],
               tol: int = TIMEDIFF_TOL,
               penalty: float = TIMEDIFF_PENALTY) -> float:
    g = _detect_onsets(gt_active)
    p = _detect_onsets(pred_active)
    if not g and not p:
        return 0.0
    diffs: list[float] = []
    for x in p:
        if not g:
            diffs.append(penalty); continue
        d = min(abs(x - y) for y in g)
        diffs.append(d if d <= tol else penalty)
    for y in g:
        if not p:
            diffs.append(penalty); continue
        d = min(abs(y - x) for x in p)
        diffs.append(d if d <= tol else penalty)
    return float(sum(diffs) / len(diffs)) if diffs else 0.0


def _time_diff_score(gt_active, pred_active) -> float:
    """Map TimeDiff (sec) into [0,1]: 1 = perfect onset alignment."""
    td = _time_diff(gt_active, pred_active)
    return max(0.0, 1.0 - min(1.0, td / TIMEDIFF_PENALTY))


# Attempts per judge request (exponential backoff between failures).
JUDGE_MAX_RETRIES = max(1, int(os.getenv("REWARD_JUDGE_MAX_RETRIES", "5")))
MAX_JUDGE_FRAMES = int(os.getenv("REWARD_JUDGE_MAX_FRAMES", str(DEFAULT_MAX_FRAMES)))
JUDGE_FRAME_MAX_SIDE = int(os.getenv("REWARD_JUDGE_FRAME_PX", str(DEFAULT_FRAME_MAX_SIDE)))
# Judge calls per group (first call included) while its JSON does not score
# every rollout.
JUDGE_PARSE_RETRIES = max(1, int(os.getenv("REWARD_JUDGE_PARSE_RETRIES", "3")))
# Consecutive judged groups without a single score before training stops; a
# misconfigured endpoint would otherwise leave every advantage at 0 silently.
JUDGE_MAX_FAILED_GROUPS = max(0, int(os.getenv("REWARD_JUDGE_MAX_FAILED_GROUPS", "16")))
_failed_groups = 0
_failed_groups_lock = threading.Lock()


def _track_judge_outcome(n_scored: int, status: str) -> None:
    """Count consecutive judged groups with no score; raise past the limit."""
    global _failed_groups
    with _failed_groups_lock:
        if n_scored > 0:
            _failed_groups = 0
            return
        _failed_groups += 1
        n_failed = _failed_groups
    if JUDGE_MAX_FAILED_GROUPS and n_failed >= JUDGE_MAX_FAILED_GROUPS:
        raise LLMError(
            f"[reward] the judge scored no rollout in {n_failed} consecutive groups "
            f"(last status: {status}); stopping instead of training with zero "
            "advantages. Check OPENAI_BASE_URL and JUDGE_MODEL (the endpoint must "
            "accept image input and response_format=json_object) and the judge "
            "warnings above; REWARD_JUDGE_MAX_FAILED_GROUPS=0 disables this check."
        )


def _select_frame_seconds(pred_per_frame: list[tuple[int, str]],
                          video_begin: float = 0.0,
                          video_end: Optional[float] = None) -> list[int]:
    """One frame per second the rollout actually covered.

    ``pred_per_frame`` seconds are ABSOLUTE video timestamps (matching the
    GT ``start``/``end`` convention; see :func:`_pred_timestamps`).
    Filter against the same absolute window ``[video_begin, video_end)``.

    The rollout produces one per-frame prediction per second (including
    ``[SILENT]`` entries); we feed the MM-TrajQ judge exactly those seconds
    so it sees the full timeline aligned 1:1 with the model's transcript.
    For unusually long rollouts (> ``MAX_JUDGE_FRAMES``) the seconds are
    uniformly subsampled to stay within the judge's context window.
    """
    vb = int(video_begin)
    secs = sorted({int(sec) for sec, _ in pred_per_frame if sec is not None})
    secs = [s for s in secs if s >= vb]
    if video_end is not None:
        ve = int(video_end)
        secs = [s for s in secs if s < ve]
    return subsample_seconds(secs, MAX_JUDGE_FRAMES)


def _sample_frames_b64(video_path: str,
                       seconds_abs: list[int]) -> list[tuple[int, str]]:
    """Return ``[(absolute_second, data_url_png_b64), ...]``.

    ``seconds_abs`` are seconds in the underlying video file's timeline —
    same convention as GT ``start``/``end`` and as the per-second pred
    timestamps. Frames are read from the required pre-decoded frame cache
    (``PROACTVL_FRAME_CACHE_MANIFEST``, built by train_grpo.sh): the first
    cached frame of each second is downscaled to ``REWARD_JUDGE_FRAME_PX``
    on its longer side and PNG-encoded.
    """
    if not video_path or not seconds_abs:
        return []
    import torch

    cache_reader = get_frame_cache_reader(required=True)
    out = []
    for sec in seconds_abs:
        frames, _metadata = cache_reader.load_second(video_path, sec)
        arr = (
            frames[0]
            .round()
            .clamp(0, 255)
            .to(dtype=torch.uint8)
            .permute(1, 2, 0)
            .cpu()
            .numpy()
        )
        out.append((sec, png_data_url(arr, JUDGE_FRAME_MAX_SIDE)))
    return out


def _judge_chat_vision(system: str, text: str,
                       frames_b64: list[tuple[int, str]],
                       judge_name: str,
                       frame_label_offset: int = 0) -> Optional[str]:
    """One multimodal judge chat completion; returns the response text, or
    None (with a warning) if the request still fails after
    ``REWARD_JUDGE_MAX_RETRIES`` attempts. Raises ``LLMError`` (stopping
    training) at once on an authentication, permission or unknown-model error,
    since retrying cannot fix the configuration.

    ``frames_b64`` is ``[(second, data_url), ...]``. ``frame_label_offset`` is
    subtracted from each frame's absolute second when rendering its
    ``[frame @ Ns]`` caption, so the label matches the turn-index coordinate
    used in the transcript text. Failed requests are retried with exponential
    backoff, up to ``REWARD_JUDGE_MAX_RETRIES`` attempts in total; a request
    the endpoint rejects as bad (HTTP 400) is not retried.

    Unlike the evaluation judge (``proactvl.metrics.mm_trajq_score``), this
    request passes no sampling arguments (temperature / seed), keeps JSON mode
    on every attempt, and leaves reply-parsing retries to the caller
    (``JUDGE_PARSE_RETRIES``). The evaluation judge's temperature / seed are
    dropped for gpt-5 / o-series models (``sampling_kwargs``), so with the
    default ``gpt-5.2`` judge both send the same first request.
    """
    import openai

    model = default_model()
    frame_secs = [s for s, _ in frames_b64]
    messages = [
        {"role": "system", "content": system},
        {"role": "user",
         "content": vision_user_content(text, frames_b64, frame_label_offset)},
    ]
    last_error: Exception | None = None
    for attempt in range(JUDGE_MAX_RETRIES):
        try:
            out = chat_completion(messages, model=model, json_object=True) or ""
            _log_judge_response(
                judge_name, out,
                extra=f"model={model} n_frames={len(frames_b64)} "
                      f"frame_secs={frame_secs}",
                system_prompt=system,
                user_prompt=f"{text}\n[+ {len(frames_b64)} frames @ {frame_secs}]",
            )
            return out
        except Exception as e:  # noqa: BLE001
            if is_fatal_judge_error(e):
                raise_judge_unavailable("reward", e)
            last_error = e
            logger.warning("[reward] judge attempt %d/%d failed: %s",
                           attempt + 1, JUDGE_MAX_RETRIES, e)
            if isinstance(e, openai.BadRequestError):
                # The endpoint rejected this request itself (e.g. JSON mode,
                # image input or a content filter); resending it cannot help.
                break
            if attempt < JUDGE_MAX_RETRIES - 1:
                time.sleep(min(5.0 * (2 ** attempt), 60.0))
    logger.warning("[reward] judge request failed after %d attempts: %s",
                   attempt + 1, last_error)
    return None


def _rollout_id(i: int) -> str:
    return f"R{i + 1}"


def _pred_timestamps(ground_truth: dict) -> list[int]:
    """Absolute second of each assistant turn: one turn per second of the clip."""
    video_begin = float(ground_truth.get("video_begin", 0) or 0)
    video_end = float(ground_truth.get("video_end", 0) or 0)
    return list(range(int(video_begin), int(video_end)))


def _build_cross_rollout_context(solution_str: str, ground_truth: dict) -> dict:
    turns = ground_truth.get("turns", []) or []
    query = ground_truth.get("query", "") or ""
    task_type = (ground_truth.get("task_type") or "commentary").lower()
    persona = ground_truth.get("persona", "") or ""
    video_path = ground_truth.get("video_path", "") or ""
    if video_path and not os.path.isabs(video_path):
        data_root = os.environ.get("PROACT_VL_DATA_ROOT", "")
        video_path = os.path.join(data_root, video_path)
    video_begin = float(ground_truth.get("video_begin", 0) or 0)
    video_end = float(ground_truth.get("video_end", 0) or 0)
    clip_len = int(max(0, video_end - video_begin)) if video_end else None

    pred_per_frame = _align_pred_per_frame(solution_str, _pred_timestamps(ground_truth))
    gt_judge_turns = _gt_turns_for_judge(turns)
    return {
        "query": query,
        "task_type": task_type,
        "persona": persona,
        "talk_level": ground_truth.get("talk_level") or "",
        "talk_target_lo": ground_truth.get("talk_target_lo"),
        "talk_target_hi": ground_truth.get("talk_target_hi"),
        "video_path": video_path,
        "video_begin": video_begin,
        "clip_len": clip_len,
        "pred_per_frame": pred_per_frame,
        "gt_judge_turns": gt_judge_turns,
        "question_id": ground_truth.get("question_id") or "",
    }


_ROLLOUT_ID_STRIP_RE = re.compile(r"[\s*_`\"'\[\]()#.:]+")


def _normalize_rollout_id(rid) -> str:
    """Map judge-written ids such as ' r2 ', '**R2**', 'Rollout 2' or '2' to 'R2'."""
    s = _ROLLOUT_ID_STRIP_RE.sub("", str(rid)).upper()
    m = re.fullmatch(r"(?:R|ROLLOUT)?(\d+)", s)
    return f"R{int(m.group(1))}" if m else s


def _parse_mm_trajq_scores(raw: Optional[str],
                           expected_ids: list[str]) -> dict[str, dict]:
    obj = parse_json_obj(raw)
    if obj is None:
        return {}
    arr = obj.get("scores")
    if not isinstance(arr, list):
        return {}
    out: dict[str, dict] = {}
    for i, item in enumerate(arr):
        if not isinstance(item, dict):
            continue
        rid = _normalize_rollout_id(item.get("id") or item.get("rollout_id")
                                    or item.get("name") or "")
        if not rid and i < len(expected_ids):
            rid = expected_ids[i]
        if rid not in expected_ids:
            continue
        sc = score_int(mm_trajq_score_value(item))
        if sc is None:
            continue
        reason_raw = item.get("reason")
        reason = str(reason_raw).strip() if isinstance(reason_raw, str) else ""
        out[rid] = {
            "mm_trajq_score": sc,
            "mm_trajq_norm": sc / 10.0,
            "reason": reason,
        }
    return out


def _score_mm_trajq_cross_rollout(contexts: list[dict]) -> dict:
    """Score every rollout of one GRPO group (R1..Rn) in one MM-TrajQ judge call.

    The system prompt, frame layout, transcript clipping and score parsing are
    shared with evaluation (``proactvl.metrics.mm_trajq_judge``), and so are the
    reference, cocaster and rollout blocks of the user message. The rest of the
    user message differs from the evaluation's
    (``proactvl.metrics.mm_trajq_eval_prompts.build_mm_trajq_user_text``): it frames
    n candidate rollouts, adds the structured cadence target, and carries longer
    per-task reminders. Both texts are kept as used for the reported results.
    """
    if not contexts:
        return {"status": "skipped_no_pred_frames"}
    ids = [_rollout_id(i) for i in range(len(contexts))]
    first = contexts[0]
    video_path = first.get("video_path", "") or ""
    clip_len = first.get("clip_len")
    video_begin = float(first.get("video_begin", 0) or 0)
    if not video_path:
        return {"status": "skipped_no_video"}
    if clip_len is None or clip_len <= 0:
        return {"status": "skipped_no_window"}
    video_end = video_begin + float(clip_len)
    # Judge-facing labels are seconds from the clip start; lookups stay absolute.
    lbl_off = int(video_begin)
    all_pred_per_frame: list[tuple[int, str]] = []
    for ctx in contexts:
        all_pred_per_frame.extend(ctx.get("pred_per_frame", []))
    seconds = _select_frame_seconds(all_pred_per_frame, video_begin, video_end)
    if not seconds:
        return {"status": "skipped_no_pred_frames"}
    frames = _sample_frames_b64(video_path, seconds)
    if not frames:
        return {"status": "skipped_no_frames"}

    pred_maps = [
        {int(sec): txt for sec, txt in ctx.get("pred_per_frame", [])}
        for ctx in contexts
    ]
    gt_by_sec = {int(t["second"]): t["text"]
                 for t in first.get("gt_judge_turns", [])}
    task_type = first.get("task_type", "")
    kind = normalize_task_type(tag=task_type)
    persona = (first.get("persona") or "").strip()
    persona_lines = []
    if persona:
        persona_lines.append(
            "Persona (binding evaluation condition):\n"
            + persona_for_mm_trajq(persona)
        )
    talk_level = str(first.get("talk_level") or "").strip()
    talk_lo = first.get("talk_target_lo")
    talk_hi = first.get("talk_target_hi")
    if talk_level:
        cadence = f"Structured cadence target: {talk_level}"
        if talk_lo is not None and talk_hi is not None:
            cadence += (
                f" (approximate speaking-density band {float(talk_lo):.2f}-"
                f"{float(talk_hi):.2f}; evaluate holistically, not as a quota)"
            )
        persona_lines.append(cadence)
    persona_block = "\n".join(persona_lines)
    if kind == TASK_GUIDANCE:
        header = (
            "Task: GUIDANCE (egocentric, step-by-step assistance).\n"
            f"User query: {first.get('query', '')}\n"
            f"{persona_block}\n\n"
            "All candidate rollouts saw the same video. The frames are "
            "provided once. The reference GT script is shown first, then "
            "each rollout's per-second guidance is presented in its own "
            "block — read each rollout end-to-end as one continuous track "
            "before scoring.\n"
        )
        reminder = (
            "\nReminder: score each rollout independently against the "
            "video frames AND the persona. Alternative correct steps are "
            "fine. First reject generic pseudo-guidance: an instruction must "
            "constrain a specific visible object / action and any relevant "
            "direction, target, stopping condition, or state transition. `Keep "
            "going carefully`, `be careful`, and `move carefully` earn zero "
            "proactive or correspondence credit regardless of later motion. "
            "List clear consequential pre-onset guidance opportunities; silence "
            "through them is a missed opportunity, and sparse persona cadence "
            "does not excuse missing most of them. Then, before using following "
            "frames, mark the onset of each user "
            "action episode at its earliest purposeful precursor, including "
            "reaching for / grasping / positioning a required object or "
            "starting the relevant manipulation. An instruction gets proactive "
            "timing credit only if that episode was not already initiated when "
            "the line began. A later matching continuation or completion proves "
            "correspondence, not causality. After-onset imperatives that merely "
            "name the trajectory are late narration; only a new concrete "
            "in-progress correction may earn support credit. Also judge whether "
            "the complete rhythm fits the persona. A "
            "sparse guide can succeed through a few well-chosen instructions; "
            "denser personas still receive no credit for late narration, "
            "repetition, generic filler, or turns unrelated to what the user "
            "does next. Wrong specifics and bad timing are also defects. "
            "Judge state propositions rather than praise keywords: every "
            "claim or presupposition of progress, success, readiness, "
            "near-completion, completion, or moving to the next step needs "
            "visual evidence already available when spoken. `Looks like "
            "you're almost done` and `great, now just finish sealing it` "
            "are hallucinated state tracking when that progress is not yet "
            "visible; hedging and later completion do not rescue the claim."
        )
    elif kind == TASK_SLIDECAST:
        header = (
            "Task: SLIDECAST (two-host podcast over slides).\n"
            f"Query / episode framing: {first.get('query', '')}\n"
            f"{persona_block}\n\n"
            "All candidate rollouts saw the same video. The frames are "
            "provided once. The reference GT host track is shown first, "
            "then each rollout's per-second host turns are presented in "
            "its own block — read each rollout end-to-end as one "
            "continuous hosting track before scoring.\n"
        )
        reminder = (
            "\nReminder: score each rollout independently against the "
            "video frames, persona, and co-host context. High scores require "
            "ALL THREE: substantial and accurate description of concrete PPT "
            "content in the model's own turns, responsive collaboration in "
            "the persona-assigned co-host role, and a useful original "
            "interpretation with real information gain grounded in the slide "
            "or partner context. Apply "
            "the turn-level slide-anchor gate: a substantive turn earns PPT "
            "or interpretation credit only if it names or unmistakably "
            "describes a concrete visible entity, number, figure / table "
            "feature, bullet claim, equation term, or named experiment / "
            "method. One anchor does not ground generic sentences that follow: "
            "every interpretation claim must add slide-specific information "
            "beyond calling a result important, useful, effective, promising, "
            "or valuable for future work. Score clause-locally: one small "
            "grounded clause gives no credit to a generic tail or to the turn "
            "as a whole. Gate collaboration on substance too: "
            "acknowledgement, agreement, praise, or silence earns no B credit "
            "unless the same turn also makes a substantive anchored contribution "
            "and meaningfully engages the partner. Broad-topic intellectual "
            "agreement such as an `interesting point about RLHF` remains "
            "acknowledgement filler, not collaboration. Co-host "
            "coverage does not justify acknowledgement-only or content-free "
            "turns. Enforce the hard caps for missing any dimension, generic "
            "domain talk, factual slide errors, poor handoffs, repetition, "
            "and hollow filler."
        )
    else:
        header = (
            "Task: COMMENTARY (live play-by-play).\n"
            f"Query: {first.get('query', '')}\n"
            f"{persona_block}\n\n"
            "All candidate rollouts saw the same video. The frames are "
            "provided once. The reference GT script is shown first, then "
            "each rollout's per-second commentary is presented in its own "
            "block. Use the complete frame sequence to establish what happened "
            "and when, then follow each commentary block chronologically and "
            "align every line with that event timeline.\n"
        )
        reminder = (
            "\nReminder: score each rollout independently against the "
            "video frames. Different valid wording is fine, but first "
            "ask whether it causally and promptly covers visible actors, "
            "actions, state changes, and outcomes as each becomes knowable. "
            "Identify action-specific visible setup cues such as a reticle "
            "tracking a target, a charge / wind-up, targeting indicator, or "
            "attack startup. High scores require factual live setup / "
            "commitment coverage before the confirmed result when such cues "
            "exist; anticipation itself is optional. Generic movement, "
            "proximity, facing, looking, or enemy presence does not support "
            "claims about aggression, pressure, plans, or hidden intent. "
            "Repeatedly reporting "
            "only confirmed outcomes is capped at 6. Judge calibrated "
            "anticipation prospectively but apply the strict discriminative-"
            "cue test using evidence available when spoken, "
            "so a plausible uncertain call is not a hallucination merely "
            "because the eventual outcome differs. Vague safe wording does "
            "not count as coverage of a more concrete visible cue. Count "
            "eligible setup / commitment stages: missing more than half caps "
            "the score at 7, and missing almost all caps it at 6. The roughly "
            "one-second latency allowance never crosses into a later event "
            "stage, so a post-outcome line cannot recover setup coverage. "
            "Also reject safe generic narration: technically correct phrases "
            "such as `the fight continues`, `the situation changes`, or `the "
            "player moves around` earn no coverage unless they identify the "
            "meaningful actor / action / state change; mostly generic truth is "
            "capped at 5. "
            "An accurate recap after the sequence ends does not recover the "
            "live beats missed while waiting. Specificity earns credit only "
            "when every added actor / action / state / result detail is "
            "supported by the frames; a concise correct call outranks a vivid "
            "but factually wrong one. Grounded strategy "
            "can add value, especially during calm moments, but sustained "
            "analysis that displaces the unfolding play-by-play is a defect, "
            "and silence despite an uncovered salient event is not factual "
            "accuracy. Generic analysis cannot raise a rollout beyond the "
            "coverage band earned by its concrete play-by-play. "
            "Wrong identities / states / results, bad timing, stalled "
            "repetition, or generic filler are also defects."
        )

    frame_seconds = [sec for sec, _ in frames]
    qid = first.get("question_id", "") or ""
    cocaster_texts = [""] * len(frame_seconds)
    if qid:
        vb_int = int(video_begin)
        cocaster_texts = [
            _source_partner_text_for(qid, sec - vb_int) or ""
            for sec in frame_seconds
        ]
    lines: list[str] = [
        header,
        reference_gt_block(
            frame_seconds, [gt_by_sec.get(sec, "") for sec in frame_seconds],
            lbl_off, reader="rollouts",
        ),
        cocaster_source_block(frame_seconds, cocaster_texts, lbl_off, single=False),
    ]
    for rid, pred_by_sec in zip(ids, pred_maps):
        lines.append(rollout_block(
            rid, "commentary", frame_seconds,
            [pred_by_sec.get(sec, "(silent)") for sec in frame_seconds], lbl_off,
        ))
    lines.append(reminder)
    lines.append(
        f"\nReturn JSON only with exactly {len(ids)} score objects, "
        f"one per rollout id above ({', '.join(ids)}). Do NOT omit any."
    )
    text = "".join(lines)

    system = mm_trajq_system_for(task_type)
    judge_name = f"mm_trajq_{task_type or 'commentary'}"
    best: dict[str, dict] = {}
    status = "skipped_judge_parse"
    for attempt in range(JUDGE_PARSE_RETRIES):
        raw = _judge_chat_vision(system, text, frames, judge_name=judge_name,
                                 frame_label_offset=lbl_off)
        if raw is None:
            status = "skipped_judge_unavailable"
            break
        scores = _parse_mm_trajq_scores(raw, ids)
        if all(rid in scores for rid in ids):
            _track_judge_outcome(len(scores), "scored")
            return {"scores": scores, "n_frames": len(frames)}
        if len(scores) > len(best):
            best = scores
        missing = [rid for rid in ids if rid not in scores]
        logger.warning(
            "[reward] could not parse judge scores for %s (qid=%s, attempt %d/%d); "
            "reply starts: %r",
            ",".join(missing), qid, attempt + 1, JUDGE_PARSE_RETRIES, raw[:200],
        )
    # Like an unscorable completion in TRL's GRPOTrainer, a rollout without a
    # score is left out of its group's GRPO statistics (reward_valid = 0).
    _track_judge_outcome(len(best), status)
    logger.warning(
        "[reward] judge scored %d/%d rollouts (qid=%s, %s); the others get "
        "reward_valid=0 and advantage 0", len(best), len(ids), qid, status,
    )
    return {"status": status, "scores": best, "n_frames": len(frames)}


def _length_penalty(diag: dict) -> float:
    """Subtractive length penalty P_len (paper Eq. 5; see DEFAULT_W_LENGTH_PENALTY).

    Turns the per-frame word-budget overshoot ``U = length_penalty_units``
    (computed once in compute_score, mid-ellipsis aware) into
    ``penalty = w * min(1, U / norm_ref)``, which
    :func:`_recompute_score_from_diag` subtracts from the judge term. Bounded
    ``[0, w]``. Zero when ``w<=0`` or ``norm_ref<=0``. Records
    ``length_penalty_raw`` / ``length_penalty`` on the diag.
    """
    w = float(diag.get("w_length_penalty", 0.0))
    norm_ref = float(diag.get("length_penalty_norm_ref", 0.0))
    units = float(diag.get("length_penalty_units", 0.0) or 0.0)
    if w <= 0 or norm_ref <= 0:
        diag["length_penalty_raw"] = 0.0
        diag["length_penalty"] = 0.0
        return 0.0
    raw = min(1.0, units / norm_ref)
    penalty = w * raw
    diag["length_penalty_raw"] = float(raw)
    diag["length_penalty"] = float(penalty)
    return penalty


def _recompute_score_from_diag(diag: dict) -> dict:
    """reward = w_mm_trajq * MM-TrajQ/10 - P_len for a scored rollout.

    An unscored rollout (any ``mm_trajq_status`` other than ``"scored"``) gets
    ``reward_valid = 0`` and a placeholder score of 0, which the patched verl
    leaves out of the GRPO group statistics and the score metrics (advantage 0).
    ``length_penalty`` is still recorded for logging.
    """
    penalty = _length_penalty(diag)
    if diag.get("mm_trajq_status") == "scored":
        raw = float(diag.get("w_mm_trajq", 0.0)) * float(diag.get("mm_trajq_norm", 0.0))
        diag["reward_raw"] = raw
        diag["score"] = raw - penalty
        diag["reward_valid"] = 1.0
    else:
        diag["reward_raw"] = 0.0
        diag["score"] = 0.0
        diag["reward_valid"] = 0.0
    return diag


# Looked up by name from the module of ``compute_score`` by
# rl/verl_ext/proactvl_reward_manager.py.
def compute_cross_rollout_judges(entries: list[dict]) -> list[dict]:
    """Score one GRPO rollout group with a single MM-TrajQ judge call.

    Rollouts the judge did not score keep the group's failure status
    (``skipped_judge_parse``, ``skipped_judge_unavailable`` or a ``skipped_no_*``
    status set before the call) and get ``reward_valid = 0`` (see
    :func:`_recompute_score_from_diag`).
    """
    if not entries:
        return []
    contexts = [
        _build_cross_rollout_context(
            entry.get("solution_str", ""), entry.get("ground_truth", {}) or {}
        )
        for entry in entries
    ]
    ids = [_rollout_id(index) for index in range(len(entries))]
    result = _score_mm_trajq_cross_rollout(contexts)
    scores = result.get("scores", {})
    status = result.get("status", "skipped_judge_parse")
    n_frames = int(result.get("n_frames", 0) or 0)
    if "scores" not in result:
        logger.warning(
            "[reward] group not sent to the judge (%s, qid=%s); its %d rollouts "
            "get reward_valid=0 and advantage 0", status,
            (contexts[0].get("question_id") or "") if contexts else "", len(entries),
        )
    for rid, entry in zip(ids, entries):
        diag = entry["diag"]
        diag["cross_rollout_n"] = len(entries)
        diag["mm_trajq_n_frames"] = n_frames
        if rid in scores:
            score = scores[rid]
            diag.update({
                "mm_trajq_norm": float(score["mm_trajq_norm"]),
                "mm_trajq_score": score["mm_trajq_score"],
                "mm_trajq_reason": score.get("reason", ""),
                "mm_trajq_status": "scored",
            })
        else:
            diag["mm_trajq_status"] = status
    return [_recompute_score_from_diag(entry["diag"]) for entry in entries]


DEFAULT_W_MM_TRAJQ = float(os.getenv("REWARD_W_MM_TRAJQ", "2.0"))

LENGTH_MAX_WORDS              = int(os.getenv("REWARD_LENGTH_MAX_WORDS", "6"))
LENGTH_PENALTY_SCALE_WORDS    = int(os.getenv("REWARD_LENGTH_PENALTY_SCALE_WORDS", "6"))
DEFAULT_W_LENGTH_PENALTY      = float(os.getenv("REWARD_W_LENGTH_PENALTY", "1.0"))
LENGTH_PENALTY_NORM_REF       = float(os.getenv("REWARD_LENGTH_PENALTY_NORM_REF", "10.0"))
LENGTH_PENALTY_ELLIPSIS_WORDS = int(os.getenv("REWARD_LENGTH_PENALTY_ELLIPSIS_WORDS", "6"))


_TRAILING_ELLIPSIS_RE = re.compile(r"(?:\.\.\.|…)\s*$")


def _length_ellipsis_count(s: str) -> int:
    """Number of non-trailing ellipses ('...' or '…') in ``s``.

    A trailing ellipsis is the normal streaming-continuation marker between
    per-second fragments, so it is not charged.
    """
    body = _TRAILING_ELLIPSIS_RE.sub("", s).rstrip()
    return body.count("...") + body.count("…")


def _length_overshoot_units(pred_per_frame, max_words, scale, ellipsis_words):
    """Overshoot features for :func:`_length_penalty`.

    This streaming model spreads one long utterance across many 3-6 word frames
    joined by '...', so a raw per-frame word count misses continuous rambling; a
    mid-sentence '...' signals the frame crammed multiple fragments, so each is
    charged as ``ellipsis_words`` elided words.

    Per non-silent frame: eff = whitespace tokens + ellipsis_words * charged
    ellipses; over = eff - max_words. Returns (units, n_over, max_over, n_active)
    with ``units = Σ_over-frames (over/scale)``, uncapped per frame; the outer
    ``min(1, U/norm_ref)`` in _length_penalty does the bounding.
    """
    if not pred_per_frame or max_words <= 0 or scale <= 0:
        return 0.0, 0, 0, 0
    units = 0.0
    n_over = 0
    max_over = 0
    n_active = 0
    for _sec, txt in pred_per_frame:
        if is_silent(txt):
            continue
        n_active += 1
        s = (txt or "").strip()
        eff = len(s.split()) + ellipsis_words * _length_ellipsis_count(s)
        over = eff - max_words
        if over > 0:
            n_over += 1
            if over > max_over:
                max_over = over
            units += over / scale
    return units, n_over, max_over, n_active


def compute_score(data_source, solution_str, ground_truth, extra_info=None):
    """Per-rollout diagnostics and length-penalty features.

    The MM-TrajQ judge term needs every rollout in the GRPO group, so it is
    filled in afterwards by ``compute_cross_rollout_judges`` (called from the
    ``proactvl_cross_rollout`` reward manager), which also finalizes the score.
    """
    del data_source, extra_info
    turns = ground_truth.get("turns", []) or []
    video_begin = float(ground_truth.get("video_begin", 0) or 0)
    video_end = float(ground_truth.get("video_end", 0) or 0)
    pred_per_frame = _align_pred_per_frame(solution_str, _pred_timestamps(ground_truth))
    pred_active = {
        int(second)
        for second, text in pred_per_frame
        if not is_silent(text)
    }
    gt_active = _gt_active_seconds(turns)
    clip_start = int(video_begin)
    clip_end = int(video_end) if video_end > video_begin else clip_start
    clip_duration = max(1, clip_end - clip_start)
    gt_active_in_clip = {
        second for second in gt_active if clip_start <= second < clip_end
    }
    silent_rate = 1.0 - len(gt_active_in_clip) / clip_duration

    f1_d = _f1_active(gt_active_in_clip, pred_active)
    diag = {
        "task_type": (ground_truth.get("task_type") or "commentary").lower(),
        "w_mm_trajq": DEFAULT_W_MM_TRAJQ,
        "w_length_penalty": DEFAULT_W_LENGTH_PENALTY,
        "length_penalty_norm_ref": LENGTH_PENALTY_NORM_REF,
        "length_max_words": LENGTH_MAX_WORDS,
        "length_penalty_scale_words": LENGTH_PENALTY_SCALE_WORDS,
        "silent_rate": float(silent_rate),
        "clip_dur_secs": clip_duration,
        "f1": f1_d["f1"],
        "precision": f1_d["precision"],
        "recall": f1_d["recall"],
        "tp": f1_d["tp"],
        "fp": f1_d["fp"],
        "fn": f1_d["fn"],
        "time_diff_sec": _time_diff(gt_active_in_clip, pred_active),
        "time_diff_score": _time_diff_score(gt_active_in_clip, pred_active),
        "n_pred_frames": len(pred_per_frame),
        "n_pred_active": len(pred_active),
        "n_gt_active": len(gt_active_in_clip),
    }
    diag.update(
        _cocaster_compliance(
            qid=str(ground_truth.get("question_id") or ""),
            video_begin=int(video_begin),
            pred_per_frame=pred_per_frame,
        )
    )
    diag["cocaster_turns"] = _json.dumps(diag.get("cocaster_turns", []))

    units, penalty_n_over, penalty_max_over, length_n_active = (
        _length_overshoot_units(
            pred_per_frame,
            LENGTH_MAX_WORDS,
            LENGTH_PENALTY_SCALE_WORDS,
            LENGTH_PENALTY_ELLIPSIS_WORDS,
        )
    )
    diag.update({
        "length_penalty_units": float(units),
        "length_n_over": int(penalty_n_over),
        "length_max_overshoot_words": int(penalty_max_over),
        "length_n_active": int(length_n_active),
        "length_penalty_ellipsis_words": LENGTH_PENALTY_ELLIPSIS_WORDS,
    })
    diag.update({
        "mm_trajq_norm": 0.0,
        "mm_trajq_score": 0,
        "mm_trajq_n_frames": 0,
        "mm_trajq_reason": "",
        "mm_trajq_status": "skipped_cross_rollout",
        "reward_raw": 0.0,
        "score": 0.0,
        "reward_valid": 0.0,
    })
    return diag
