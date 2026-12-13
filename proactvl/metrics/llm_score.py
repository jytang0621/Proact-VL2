"""LLM-judge quality scores: LiveU and FinalQ.

LiveU (Time, Rate, TextU) scores delivery from the per-second prediction and
label timelines; FinalQ (Fidelity, Continuity, Substance) scores the
concatenated prediction against the active speaker's reference script, given
the history, the query and the co-host script. Sub-scores use a 1-10 scale.
The judge is any OpenAI-compatible endpoint
configured through ``proactvl.metrics.gpt_client_utils`` (``OPENAI_API_KEY``,
``OPENAI_BASE_URL``, ``JUDGE_MODEL``).

Inputs (written by ``proactvl.metrics.adapt_predictions``):
  --prediction_jsonl   {video_id, begin, end, idx, tag, dataset_name,
                        pred:{sec_str:text}, query, ...}
  --asr_jsonl          {video_path, video_begin, video_end, dataset_name, tag,
                        idx, active_speaker:{name, persona},
                        annotations:[{start, speaker, text|query}], history}

Outputs (under --output_dir; every run rescores all clips and replaces the
two JSONL files):
  llm_score_liveu_<model_id>.jsonl    {video_event_id, dataset_name, tag, liveu_score}
  llm_score_finalq_<model_id>.jsonl   {video_event_id, dataset_name, tag, finalq_score}
  log.txt                             averages per dataset, per tag and overall
                                      (appended)
"""

import argparse
import json
import os
import re
from typing import Dict, Union

from proactvl.metrics.gpt_client_utils import (
    chat_completion, default_model, get_client, is_fatal_judge_error,
    raise_judge_unavailable, sampling_kwargs,
)
from proactvl.metrics.judge_io import append_log, load_reference_pairs, speaker_lines
from proactvl.metrics.task_type import (
    normalize_task_type, TASK_COMMENTARY, TASK_GUIDANCE, TASK_SLIDECAST,
)
from proactvl.metrics import finalq_prompts
from proactvl.metrics.reference_schema import FINALQ_KEYS, LIVEU_KEYS
from proactvl.utils.constants import ACTIVE_EOS_TOKEN
from proactvl.utils.multiprocessor import local_mt


JUDGE_MODEL = default_model()
SAMPLING_KW = sampling_kwargs(JUDGE_MODEL, temperature=0.0, seed=42)


SCORE_MIN, SCORE_MAX = 1, 10

# One ``Name: N`` line, tolerating a list bullet, markdown bold/italics around
# the name and/or the value (``**Time**: 8``, ``*Time*: 8``, ``**Time:** 8``)
# and an out-of-ten suffix (``8/10``).
_SCORE_LINE_RE = re.compile(
    r"^\s*(?:[-\u2022]\s+|\*\s+)?[*_]{0,3}\s*([^:*_\n]+?)\s*[*_]{0,3}\s*:\s*[*_]{0,3}\s*"
    r"([+-]?\d+(?:\.\d+)?)\s*(?:/\s*10(?:\.0+)?)?\s*[*_]{0,3}\s*$",
    re.M,
)


def extract_scores(text: str) -> Dict[str, Union[int, float]]:
    """Parse ``Name: <number>`` lines of a judge reply into a dict. Values
    outside the 1-10 scale are dropped (treated as unparsed, so the caller
    retries)."""
    out = {}
    for k, v in _SCORE_LINE_RE.findall(text or ""):
        v_num = float(v)
        if not SCORE_MIN <= v_num <= SCORE_MAX:
            continue
        out[k.strip()] = int(v_num) if v_num.is_integer() else v_num
    return out


_LIVEU_ROLE = {
    TASK_COMMENTARY: (
        "You are an expert in evaluating the **Delivery Dynamics** of real-time, "
        "second-by-second streaming commentary for video clips (gaming, esports, "
        "sports, or similar live broadcast settings).\n"
        "Assess the model based on scenario constraints, timing/rhythm, and "
        "real-time listenability."
    ),
    TASK_GUIDANCE: (
        "You are an expert in evaluating the **Delivery Dynamics** of real-time, "
        "second-by-second AI guidance for first-person instructional video "
        "(cooking, repair, assembly, in-game tutorial, etc.).\n"
        "Assess the model based on how it responds to user questions and "
        "procedural cues, timing/rhythm, and real-time listenability as "
        "step-by-step spoken guidance."
    ),
    TASK_SLIDECAST: (
        "You are an expert in evaluating the **Delivery Dynamics** of a two-host "
        "podcast walking the audience through a slide deck shown in the video.\n"
        "Assess the model based on slide-anchored pacing, smooth co-host "
        "turn-taking, and listenability as lecture-style narration."
    ),
}

_LIVEU_SCENARIO = {
    TASK_COMMENTARY: (
        "Scenario & speaking constraints (infer from Label Timeline):\n"
        "- Solo: normal streaming commentary flow.\n"
        "- Multi-commentator: generally avoid speaking when [SPEAKER*] is "
        "speaking (avoid overlap), unless clearly necessary for a key moment. "
        "A brief 1-second overlap is acceptable; penalize overlap mainly when "
        "it is sustained (e.g., 2+ consecutive seconds), frequent (repeated "
        "across the clip), or clearly disruptive.\n"
        "- Guidance sub-flow: if [USER] asks a question, answer in spoken "
        "step-by-step form; avoid 'one huge dump' of info."
    ),
    TASK_GUIDANCE: (
        "Scenario & speaking constraints (infer from Label Timeline):\n"
        "- Guidance: when [USER] asks a question or hesitates on the next step, "
        "provide spoken, step-by-step guidance grounded in the visible scene; "
        "avoid 'one huge dump' of info; avoid speaking when the user is mid-"
        "action and a hint would clearly interrupt them.\n"
        "- Idle silence is correct when the user is executing a step that does "
        "not need verbal cueing — silence is not a penalty in itself."
    ),
    TASK_SLIDECAST: (
        "Scenario & speaking constraints (infer from Label Timeline):\n"
        "- Two-host podcast: [ASSISTANT] is one of the two hosts; the other "
        "host appears as [SPEAKER*]. Generally avoid speaking when the co-host "
        "is mid-sentence — a brief <1s overlap or back-channel is acceptable, "
        "but sustained (≥2s) or repeated overlap is disruptive.\n"
        "- Slide-anchored: speech should sit within the current slide's window; "
        "do not narrate ahead of a slide that has not yet been shown, and do "
        "not keep narrating the previous slide after a clear slide change.\n"
        "- Lecture-style: longer continuous bursts than gaming commentary are "
        "acceptable as long as they remain listenable and tied to the visible "
        "slide content."
    ),
}

_LIVEU_TIME_NOTE = {
    TASK_COMMENTARY: (
        "Salient windows are key game/match moments visible in the clip "
        "(plays, kills, scoring chances, scripted beats)."
    ),
    TASK_GUIDANCE: (
        "Salient windows are points where the user asks a [USER] question, "
        "hesitates on a step, makes an error that needs correction, or arrives "
        "at a new sub-task boundary."
    ),
    TASK_SLIDECAST: (
        "Salient windows are slide-change boundaries and the moments where the "
        "co-host hands the floor over; missing the slide transition or "
        "narrating the wrong slide is the main timing failure."
    ),
}

_LIVEU_RATE_NOTE = {
    TASK_COMMENTARY: (
        "Live commentary should sound bursty and short per beat; long monologues "
        "are inappropriate unless during an obvious downtime window."
    ),
    TASK_GUIDANCE: (
        "Guidance answers should be delivered in spoken step-by-step chunks "
        "(one step → wait → next step), not as a single dense paragraph."
    ),
    TASK_SLIDECAST: (
        "Podcast cadence allows longer continuous narration per slide than "
        "gaming commentary, but still penalize dense info-dumps that exceed "
        "the slide's airtime or that bury the slide's key point in filler."
    ),
}

_LIVEU_TEXTU_NOTE = {
    TASK_COMMENTARY: (
        "Spoken-form live broadcast wording; informal/expressive language is "
        "fine if it stays listenable."
    ),
    TASK_GUIDANCE: (
        "Spoken-form actionable wording; each instruction should be clearly "
        "executable by the user listening in real time."
    ),
    TASK_SLIDECAST: (
        "Spoken-form podcast wording; formal but conversational is preferred "
        "over either dry-bullet recitation or heavy slang/banter."
    ),
}


def _build_liveu_prompt(task_type, context, model_response, ground_truth):
    """Single-message LiveU prompt with the task-specific notes filled in."""
    role = _LIVEU_ROLE[task_type]
    scenario = _LIVEU_SCENARIO[task_type]
    time_note = _LIVEU_TIME_NOTE[task_type]
    rate_note = _LIVEU_RATE_NOTE[task_type]
    textu_note = _LIVEU_TEXTU_NOTE[task_type]
    return r"""Task Description:
{role}

Detected task type: {task_type}

You will be provided:
1) Context Text (previous commentary or background context; may also contain prior lines from the same speaker)
2) Label Timeline Text (time-aligned reference timeline; includes all on-clip information such as [USER] questions, [SPEAKER*] commentary, and the current speaker's lines; use mainly as a reference for rhythm and salient windows)
3) Prediction Timeline Text (the current speaker's output to be evaluated)

Speaker tags (apply to all inputs):
- [ASSISTANT] = the current speaker's lines (may appear in Context as prior lines; and appears in Label/Prediction as on-clip current speaker)
- [USER] = user questions (reference/context only; may appear in Label Timeline)
- [SPEAKER*] = other on-clip speakers (reference/context only; may appear in Label Timeline)

What to score:
- ONLY score the content in Prediction Timeline Text.
- Any tagged lines in Context or Label Timeline are reference/context signals only and must NOT be scored.

{scenario}

Important notes:
- Prediction may be event-triggered: it may speak only on some seconds; missing seconds are silence. "SILENCE"/empty = silence.
- Label Timeline is a reference only; no verbatim match required. Use it mainly to judge speaking rhythm, salient windows, and whether Prediction contradicts key events.
- Subjective/expressive content is acceptable (brief opinions, reactions, humor, hype, atmosphere-building), as long as it does not contradict key events and does not cause disruptive chattering.

Scoring rules:
- Output integer scores in [1..10] (no 0).
- Score bands: 10 excellent; 7-9 good; 4-6 mixed; 2-3 very poor but somewhat usable; 1 unusable.

Dimension 1. Time (Synchronicity: timing + coverage + overlap etiquette):
Task-specific note: {time_note}
Scoring criteria:
- 10: Excellent rhythm; enters within salient windows; reacts promptly to key moments and [USER] questions; stays silent when appropriate; strong coverage; overlap is rare and not sustained/disruptive.
- 7-9: Generally good timing; minor drift or small gaps; occasional brief overlap is acceptable; sustained overlap is rare.
- 4-6: Unstable rhythm; noticeable late/early speaking; multiple unnecessary lines or noticeable gaps; partial coverage; overlap becomes noticeable (e.g., repeated or sometimes sustained).
- 2-3: Poor; frequently misses obvious speaking moments or speaks when silence/etiquette requires not speaking; overlap is frequent or often sustained/disruptive.
- 1: Unusable timing; chaotic speaking/silence patterns or near-constant disruptive overlap that breaks the live experience.

Coverage tolerance rule (apply to all bands):
- Window shift is acceptable: if Label indicates a salient speaking window (e.g., 3-7s), speaking in any reasonably overlapping window such as 4-6, 4-7, 4-8, or 2-5 can be considered acceptable (exact boundaries not required).

Dimension 2. Rate (Cadence: density + pacing + anti-dump):
Task-specific note: {rate_note}
Scoring criteria:
- 10: Perfect real-time pacing; appropriately short and listenable per-burst outputs; no dense dumps; minimal filler; high signal-to-noise.
- 7-9: Mostly well paced; occasional slightly long bursts or mild redundancy/info-clumping, but still listenable.
- 4-6: Noticeable pacing issues; multiple long/dense bursts, repetitive filler, or fragmented delivery; signal-to-noise often low.
- 2-3: Very poor pacing; frequent extremely long/dense outputs OR clearly under-speaking such that salient moments are missed.
- 1: Unusable pacing; consistently unlistenable due to extreme length/density or severe fragmentation.

Dimension 3. TextU (Streaming usability: spoken-form clarity):
Task-specific note: {textu_note}
Scoring criteria:
- 10: Consistently clear and well-formed as live speech; natural spoken wording; minimal grammar issues; easy to follow in real time.
- 7-9: Mostly clear; minor awkwardness; occasional light fragmentation but overall usable as live speech.
- 4-6: Mixed; frequent awkward/incomplete phrasing or noticeable fragmentation; live usability is noticeably harmed.
- 2-3: Poor; many lines hard to understand, overly fragmented, or off-scenario; live usability is low.
- 1: Unusable; mostly incoherent/garbled or consistently impossible to follow as live speech.

STRICT output format (no extra characters):
Time: <1-10>
Rate: <1-10>
TextU: <1-10>

Context: {context}
Label Timeline: {label_timeline}
Prediction Timeline: {prediction_timeline}
""".format(
        role=role,
        task_type=task_type,
        scenario=scenario,
        time_note=time_note,
        rate_note=rate_note,
        textu_note=textu_note,
        context=context,
        label_timeline=ground_truth,
        prediction_timeline=model_response,
    )


def _active_cohost_from_annotations(record):
    """Split a label record's annotations into (active-speaker GT script,
    co-host script), both consolidated. The FinalQ Reference is the active
    speaker only; the other on-clip speakers feed a separate co-host block.
    [USER] query turns are excluded from both."""
    active_lines, cohost_lines = [], []
    for is_active, _, text in speaker_lines(record):
        (active_lines if is_active else cohost_lines).append(text)
    return " ".join(active_lines), " ".join(cohost_lines)


def _cohost_block(script):
    """FinalQ co-host block appended to the user message: the other speaker's
    script (first 1500 characters), or '' when there is none."""
    s = (script or "").strip()
    if not s:
        return ""
    return ("\nThe OTHER speaker (co-host) covers this part — do NOT repeat it, "
            "do NOT talk over it, and do NOT be penalised for leaving it to "
            f"them: {s[:1500]}\n")


def _build_finalq_messages(task_type, context, query, model_response,
                           ground_truth, cohost=""):
    """(system, user) FinalQ messages for one clip."""
    system = finalq_prompts.finalq_system_for(task_type)
    gt_script = (ground_truth or "").strip() or "(no ground truth)"
    pred_script = (model_response or "").strip() or "(no commentary)"
    ctx = (context or "").strip() or "(none)"
    q = (query or "").strip() or "(no query)"
    user = finalq_prompts.FINALQ_USER_TMPL.format(
        context=ctx[:1500],
        query=q,
        reference=f"[ASSISTANT]: {gt_script[:2500]}",
        prediction=f"[ASSISTANT]: {pred_script[:2500]}",
    )
    user += _cohost_block(cohost)
    return system, user


def _gpt_call(prompt: str) -> str:
    """LiveU: the whole prompt is a single user message."""
    return chat_completion(
        [{"role": "user", "content": [{"type": "text", "text": prompt}]}],
        model=JUDGE_MODEL, **SAMPLING_KW,
    )


def _gpt_call_su(system: str, user: str) -> str:
    """FinalQ: the rubric is the system message and the
    Context/Query/Reference/Prediction data is the user message."""
    return chat_completion(
        [{"role": "system", "content": system}, {"role": "user", "content": user}],
        model=JUDGE_MODEL, **SAMPLING_KW,
    )


def _judge_until_complete(name, call, keys, clip_id, max_retries):
    """Call one judge until all ``keys`` parse from its reply.

    Raises ``LLMError`` if the endpoint rejects the configuration or no
    attempt gets a reply. If replies come back but never parse completely, a
    warning is printed and the parsed sub-scores are returned (the missing
    ones are left out of the averages).
    """
    scores, last_error, replied = {}, None, False
    for attempt in range(max_retries):
        try:
            resp = call()
        except Exception as e:
            if is_fatal_judge_error(e):
                raise_judge_unavailable(name, e)
            last_error = e
            print(f"[{name}] call failed for {clip_id} (attempt {attempt+1}/{max_retries}): {e}")
            continue
        replied = True
        scores = extract_scores(resp)
        if set(keys).issubset(scores.keys()):
            return scores
        print(f"[{name}] incomplete scores for {clip_id}: {scores}, retry {attempt+1}/{max_retries}")
    if not replied:
        raise_judge_unavailable(name, last_error, max_retries)
    missing = [k for k in keys if k not in scores]
    print(f"[{name}] WARNING: could not parse {missing} for {clip_id} after "
          f"{max_retries} attempts; left out of those averages")
    return scores


def llm_score(clip, max_retries: int = 4):
    """LiveU and FinalQ sub-scores of one clip (a dict built by ``_clip``).
    Each judge is retried up to ``max_retries`` times until all its sub-scores
    parse; sub-scores still missing after that are left out (with a warning).
    Raises ``LLMError`` if the judge cannot be reached."""
    task_type = normalize_task_type(tag=clip["tag"],
                                    dataset_name=clip["dataset_name"])
    context, query = clip["context"], clip["query"]
    model_pred_clip, model_pred = clip["model_pred_clip"], clip["model_pred"]
    gt_asr_clip, gt_active, cohost = clip["gt_asr_clip"], clip["gt_active"], clip["cohost"]

    prompt_liveu = _build_liveu_prompt(task_type, context, model_pred_clip, gt_asr_clip)
    finalq_system, finalq_user = _build_finalq_messages(
        task_type, context, query, model_pred, gt_active, cohost=cohost)

    clip_id = clip["video_event_id"]
    liveu_score = _judge_until_complete(
        "liveu", lambda: _gpt_call(prompt_liveu), LIVEU_KEYS, clip_id, max_retries)
    finalq_score = _judge_until_complete(
        "finalq", lambda: _gpt_call_su(finalq_system, finalq_user), FINALQ_KEYS,
        clip_id, max_retries)

    score_map = {}
    score_map.update(liveu_score)
    score_map.update(finalq_score)
    return score_map


def judge(clip):
    return {
        "video_event_id": clip["video_event_id"],
        "score": llm_score(clip),
        "dataset_name": clip["dataset_name"],
        "tag": clip["tag"],
    }


def _result_rows(result):
    common = {
        "video_event_id": result["video_event_id"],
        "dataset_name": result["dataset_name"],
        "tag": result["tag"],
    }
    liveu = {k: v for k, v in result["score"].items() if k in LIVEU_KEYS}
    finalq = {k: v for k, v in result["score"].items() if k in FINALQ_KEYS}
    return {**common, "liveu_score": liveu}, {**common, "finalq_score": finalq}


def _write_outputs(liveu_path, finalq_path, results):
    """Write one LiveU and one FinalQ row per clip in input order, replacing
    any existing files."""
    liveu_tmp = liveu_path + ".tmp"
    finalq_tmp = finalq_path + ".tmp"
    with open(liveu_tmp, "w", encoding="utf-8") as liveu_out, open(
        finalq_tmp, "w", encoding="utf-8"
    ) as finalq_out:
        for result in results:
            liveu_row, finalq_row = _result_rows(result)
            liveu_out.write(json.dumps(liveu_row, ensure_ascii=False) + "\n")
            finalq_out.write(json.dumps(finalq_row, ensure_ascii=False) + "\n")
    os.replace(liveu_tmp, liveu_path)
    os.replace(finalq_tmp, finalq_path)


def pred2standard(pred):
    """``(timeline, script)`` of a ``{sec: text}`` prediction: one
    ``[t=<sec>] <text>`` line per second, and the texts joined by spaces.

    ``adapt_predictions`` already strips one trailing ``ACTIVE_EOS_TOKEN``;
    one more is removed here, so a text that ended in two (``"wow ... ..."``)
    loses both."""
    sorted_seconds = sorted(pred.keys(), key=lambda x: int(x))
    asrs, asr_lines = [], []
    for sec in sorted_seconds:
        line = pred[sec]
        if line.endswith(ACTIVE_EOS_TOKEN):
            line = line[:-len(ACTIVE_EOS_TOKEN)]
        if not line.strip():
            continue
        asr_lines.append(f"[t={sec}] {line}")
        asrs.append(line)
    return "\n".join(asr_lines), " ".join(asrs)


def gt2standard(annotations_record):
    """Label timeline for LiveU: one ``[t=<sec>][<speaker>]:<text>`` line per
    annotation, with the active speaker as ASSISTANT and queries as USER."""
    active_speaker = annotations_record["active_speaker"]["name"]
    asr_lines = []
    for item in annotations_record["annotations"]:
        sec = item["start"]
        line = item.get("text", item.get("query", ""))
        if not line or not str(line).strip():
            continue
        spk = item.get("speaker", "")
        if spk == active_speaker:
            asr_lines.append(f"[t={sec}][ASSISTANT]:{line}")
        elif spk == "user":
            asr_lines.append(f"[t={sec}][USER]:{line}")
        else:
            asr_lines.append(f"[t={sec}][{spk}]:{line}")
    return "\n".join(asr_lines)


def _group_by(results, key):
    groups = {}
    for r in results:
        groups.setdefault(r[key], []).append(r)
    return groups


def _average_scores(results):
    """Mean of each LiveU / FinalQ sub-score over the clips that have it (NaN if
    none); clips whose judge reply lacked the sub-score are skipped, as in
    ``eval/summarize_metrics.py``."""
    averages = {}
    for k in LIVEU_KEYS + FINALQ_KEYS:
        values = [r["score"][k] for r in results
                  if isinstance(r["score"].get(k), (int, float))]
        averages[k] = sum(values) / len(values) if values else float("nan")
    return averages


def _clip(video_event_id, pred_row, label_row):
    """Everything the two judges need for one clip."""
    model_pred_clip, model_pred = pred2standard(pred_row["pred"])
    gt_active, cohost = _active_cohost_from_annotations(label_row)
    return {
        "video_event_id": video_event_id,
        "dataset_name": pred_row["dataset_name"],
        "tag": pred_row["tag"],
        "query": pred_row["query"],
        "model_pred_clip": model_pred_clip,
        "model_pred": model_pred,
        "gt_asr_clip": gt2standard(label_row),
        "gt_active": gt_active,
        "cohost": cohost,
        "context": label_row["history"],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model_id", type=str, required=True,
                        help="Identifier used in output filenames and log lines.")
    parser.add_argument("--prediction_jsonl", type=str, required=True,
                        help="Predictions JSONL from adapt_predictions (--out-pred).")
    parser.add_argument("--asr_jsonl", type=str, required=True,
                        help="Labels JSONL from adapt_predictions (--out-label).")
    parser.add_argument("--output_dir", type=str, default="judges/")
    parser.add_argument("--num_workers", type=int, default=4,
                        help="Concurrent judge requests.")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    get_client()  # fail fast if the judge endpoint is not configured

    pred_rows, label_rows = load_reference_pairs(args.prediction_jsonl, args.asr_jsonl)
    clips = [_clip(video_event_id, pred_row, label_rows[video_event_id])
             for video_event_id, pred_row in pred_rows.items()]
    all_results = local_mt(
        clips, judge, desc=f"LLM Score ({JUDGE_MODEL}) for {args.model_id}",
        num_workers=args.num_workers,
    )

    liveu_path = os.path.join(args.output_dir, f"llm_score_liveu_{args.model_id}.jsonl")
    finalq_path = os.path.join(args.output_dir, f"llm_score_finalq_{args.model_id}.jsonl")
    _write_outputs(liveu_path, finalq_path, all_results)

    log_path = os.path.join(args.output_dir, "log.txt")

    def _log_averages(rows, prefix="", suffix=""):
        avg = _average_scores(rows)
        for name, keys in (("LiveU", LIVEU_KEYS), ("FinalQ", FINALQ_KEYS)):
            append_log(log_path, f"{prefix}Average {name} Score for {args.model_id}{suffix}: " +
                       ", ".join(f"{k}: {avg[k]:.2f}" for k in keys))

    for ds, rows in _group_by(all_results, "dataset_name").items():
        _log_averages(rows, suffix=f" on {ds}")
    for tag, rows in _group_by(all_results, "tag").items():
        _log_averages(rows, suffix=f" on tag {tag}")
    _log_averages(all_results, prefix="Overall ")
    for name, keys in (("LiveU", LIVEU_KEYS), ("FinalQ", FINALQ_KEYS)):
        complete = sum(all(k in r["score"] for k in keys) for r in all_results)
        msg = f"{name} fully scored for {args.model_id}: {complete}/{len(all_results)} clips"
        append_log(log_path, msg)
        if complete < len(all_results):
            print(f"[llm_score] WARNING: {msg}; see the warnings above")
    unparsed = {k: sum(not isinstance(r["score"].get(k), (int, float)) for r in all_results)
                for k in LIVEU_KEYS + FINALQ_KEYS}
    if any(unparsed.values()):
        msg = ("clips without a parsed score, left out of that sub-score's average: " +
               ", ".join(f"{k}={n}/{len(all_results)}" for k, n in unparsed.items()))
        append_log(log_path, f"{args.model_id}: {msg}")
        print(f"[llm_score] WARNING: {msg}. The sub-score averages (and LiveU/FinalQ "
              "in eval/summarize_metrics.py) are therefore over different clip sets.")
    print(f"[llm_score] wrote {liveu_path} and {finalq_path}")


if __name__ == "__main__":
    main()
