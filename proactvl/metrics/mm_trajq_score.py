"""MM-TrajQ: multimodal judge of the interaction trajectory.

A single-sample adaptation of the RL cross-rollout MM-TrajQ judge
(``rl/recipe/proactive/reward_function.py::_score_mm_trajq_cross_rollout``), run
by ``eval/scripts/compute_metrics.sh``. For each clip, one frame per clip second
(uniformly subsampled to at most 50) is sent with the reference GT track, the
optional cocaster track, and the already-generated model-output track. All
three tracks are restricted to the seconds whose frames were decoded, so on
clips longer than 50 s lines at the other seconds are not shown to the judge.
No extra candidates are generated. Frames are decoded from the video file at
the absolute ``video_path`` recorded at inference time
(``proactvl.metrics.frames``), so the videos must still be readable there; a
clip with no decodable frame is skipped (``skipped_no_frames``).

The system prompt is the reward's cross-rollout prompt. The single model output
is presented as rollout R1 and read from the reward's ``scores`` response schema;
its integer 1-10 judgment is the ``"MM-TrajQ score"`` key. The judge model is
``JUDGE_MODEL`` (default ``gpt-5.2``), the same judge used for the RL reward; see
``proactvl.metrics.gpt_client_utils``.

Inputs (written by ``proactvl.metrics.adapt_predictions``, same as llm_score):
  --prediction_jsonl  pred_reference.jsonl: {video_id, begin, end, idx, tag,
                      dataset_name, pred:{sec:text}, label:{sec:text}, persona,
                      query, ...}
  --asr_jsonl         label_reference.jsonl: {video_path, video_begin, video_end,
                      dataset_name, tag, idx, active_speaker:{name, persona},
                      annotations, ...}

Output (under --output_dir; every run rescores all clips):
  llm_score_mm_trajq_<model_id>.jsonl   one row per clip, skipped clips with
                                        their ``status`` (replaced)
  log.txt                               averages over scored clips, overall and
                                        per tag, plus skip counts (appended)
"""

import argparse
import json
import os
from collections import Counter

from proactvl.utils.multiprocessor import local_mt

from proactvl.metrics.gpt_client_utils import (
    chat_completion, default_model, get_client, is_fatal_judge_error,
    raise_judge_unavailable, sampling_kwargs,
)
from proactvl.metrics.task_type import normalize_task_type
from proactvl.metrics import mm_trajq_eval_prompts
from proactvl.metrics import frames as frames_mod
from proactvl.metrics.judge_io import append_log, load_reference_pairs, speaker_lines
from proactvl.metrics.mm_trajq_judge import (
    mm_trajq_score_value, score_int, vision_user_content, mm_trajq_system_for,
)


JUDGE_MODEL = default_model()
SAMPLING_KW = sampling_kwargs(JUDGE_MODEL, temperature=0.0, seed=42)


def _gpt_call_vision(system, text, frames_b64, frame_label_offset=0):
    """JSON-mode vision request, repeated once without JSON mode if it fails."""
    messages = [{"role": "system", "content": system},
                {"role": "user", "content": vision_user_content(
                    text, frames_b64, frame_label_offset)}]
    return chat_completion(messages, model=JUDGE_MODEL, json_object=True,
                           retry_without_json_object=True, **SAMPLING_KW)


def cocaster_by_sec(label_row):
    """``{str(second): text}`` of the co-host (non-evaluated, non-user) lines.

    A second with one co-host line maps to its text; a second with several
    maps to ``[speaker]: text`` lines joined by spaces, in annotation order.
    """
    by_sec: dict[str, list[tuple[str, str]]] = {}
    for is_active, annotation, text in speaker_lines(label_row):
        if not is_active:
            by_sec.setdefault(str(int(annotation["start"])), []).append(
                (annotation.get("speaker", ""), text))
    return {
        sec: items[0][1] if len(items) == 1
        else " ".join(f"[{spk}]: {txt}" for spk, txt in items)
        for sec, items in by_sec.items()
    }


def score_mm_trajq(pred_row, label_row, max_retries: int = 4, clip_id=None):
    """MM-TrajQ result of one clip: ``{"mm_trajq_score", "n_frames", "reason"}``,
    or ``{"status": "skipped_*", ...}`` when no frame could be decoded or no
    reply parsed after ``max_retries`` attempts (with a warning). Raises
    ``LLMError`` if the judge cannot be reached."""
    video_path = label_row["video_path"]
    begin, end = label_row["video_begin"], label_row["video_end"]
    task_type = normalize_task_type(tag=pred_row["tag"],
                                    dataset_name=pred_row["dataset_name"])
    seconds = frames_mod.select_frame_seconds(begin, end)
    frames_b64 = frames_mod.sample_frames_b64(video_path, seconds)
    if not frames_b64:
        return {"status": "skipped_no_frames"}

    persona = label_row["active_speaker"]["persona"].strip()
    query = pred_row["query"].strip() or "(no query)"
    lbl_off = int(begin)  # frame labels are seconds relative to the clip start
    text = mm_trajq_eval_prompts.build_mm_trajq_user_text(
        task_type=task_type,
        query=query,
        persona=persona,
        seconds=[sec for sec, _ in frames_b64],
        label_offset=lbl_off,
        pred_by_sec=pred_row["pred"],
        gt_by_sec=pred_row["label"],
        cocaster_by_sec=cocaster_by_sec(label_row),
    )
    system = mm_trajq_system_for(task_type)

    clip_id = clip_id or video_path
    parsed, sc, last_error, replied = None, None, None, False
    for attempt in range(max_retries):
        try:
            raw = _gpt_call_vision(system, text, frames_b64, frame_label_offset=lbl_off)
        except Exception as e:
            if is_fatal_judge_error(e):
                raise_judge_unavailable("mm_trajq", e)
            last_error = e
            print(f"[mm_trajq] call failed for {clip_id} (attempt {attempt+1}/{max_retries}): {e}")
            continue
        replied = True
        parsed = mm_trajq_eval_prompts.parse_mm_trajq_result(raw)
        # Retry until the reply both parses and carries a usable score; a
        # JSON reply without the score key is as useless as unparseable text.
        sc = score_int(mm_trajq_score_value(parsed)) if isinstance(parsed, dict) else None
        if sc is not None:
            break
        what = "unparseable reply" if parsed is None else "reply without a valid score"
        print(f"[mm_trajq] {what} for {clip_id}, retry {attempt+1}/{max_retries}")
    if not replied:
        raise_judge_unavailable("mm_trajq", last_error, max_retries)
    if sc is None:
        print(f"[mm_trajq] WARNING: no score parsed for {clip_id} after "
              f"{max_retries} attempts; left out of the average")
        return {"status": "skipped_judge_parse", "n_frames": len(frames_b64)}
    reason = parsed.get("reason")
    return {"mm_trajq_score": sc, "n_frames": len(frames_b64),
            "reason": str(reason).strip() if isinstance(reason, str) else ""}


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model_id", type=str, required=True,
                        help="Identifier used in the output filename and log lines.")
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
    for key, pred_row in pred_rows.items():  # fail before any judge call
        if ("persona" not in (label_rows[key].get("active_speaker") or {})
                or any(field not in pred_row for field in ("query", "tag", "pred", "label"))):
            raise KeyError(f"{key}: missing active_speaker.persona or one of "
                           "query/tag/pred/label; regenerate with adapt_predictions")

    def judge(video_event_id):
        pred_row = pred_rows[video_event_id]
        return {"video_event_id": video_event_id,
                "result": score_mm_trajq(pred_row, label_rows[video_event_id],
                                         clip_id=video_event_id),
                "dataset_name": pred_row["dataset_name"],
                "tag": pred_row["tag"]}

    results = local_mt(
        list(pred_rows),
        judge,
        desc=f"MM-TrajQ ({JUDGE_MODEL}) for {args.model_id}",
        num_workers=args.num_workers,
    )

    out_path = os.path.join(args.output_dir, f"llm_score_mm_trajq_{args.model_id}.jsonl")
    with open(out_path, "w") as f:
        for r in results:
            res = r["result"]
            f.write(json.dumps({
                "video_event_id": r["video_event_id"],
                "mm_trajq_score": res.get("mm_trajq_score"),
                "n_frames": res.get("n_frames"),
                "status": res.get("status", "ok"),
                "reason": res.get("reason", ""),
                "dataset_name": r["dataset_name"],
                "tag": r["tag"],
            }) + "\n")

    log_path = os.path.join(args.output_dir, "log.txt")
    scored = [r for r in results if r["result"].get("mm_trajq_score") is not None]
    overall = (sum(r["result"]["mm_trajq_score"] for r in scored) / len(scored)
               if scored else float("nan"))
    append_log(log_path, f"Overall Average MM-TrajQ Score for {args.model_id}: {overall:.2f} "
                         f"(scored {len(scored)}/{len(results)})")

    by_tag = {}
    for r in scored:
        by_tag.setdefault(r["tag"], []).append(r["result"]["mm_trajq_score"])
    for tag, xs in sorted(by_tag.items(), key=lambda kv: str(kv[0])):
        append_log(log_path, f"Average MM-TrajQ Score for {args.model_id} on tag {tag}: "
                             f"{sum(xs)/len(xs):.2f} (n={len(xs)})")

    skips = Counter(r["result"]["status"] for r in results
                    if r["result"].get("mm_trajq_score") is None)
    if skips:
        append_log(log_path, f"MM-TrajQ skips for {args.model_id}: {dict(skips)}")
        print(f"[mm_trajq] WARNING: scored {len(scored)}/{len(results)} clips; "
              f"skipped {dict(skips)}")
    print(f"[mm_trajq] wrote {out_path}")
    if not scored:
        raise SystemExit(
            f"[mm_trajq] ERROR: scored 0/{len(results)} clips (skipped {dict(skips)}); "
            "the MM-TrajQ average is undefined. skipped_no_frames means the videos "
            "at the label rows' video_path could not be decoded (are they still "
            "there?); skipped_judge_parse means the judge never returned a score.")
    print(f"[mm_trajq] scored {len(scored)}/{len(results)} clips; "
          f"skipped {len(results) - len(scored)}")


if __name__ == "__main__":
    main()
