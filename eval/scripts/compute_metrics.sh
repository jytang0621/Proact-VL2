#!/usr/bin/env bash
# Metrics for one streaming-eval output: F1 / P / R, LiveU + FinalQ, MM-TrajQ,
# then the per-task summary of eval/summarize_metrics.py.
#
# Required: PREDICTIONS (streaming_eval_<ts> dir or one streaming_eval.shard*.json),
#           OPENAI_API_KEY (unless both judge steps are skipped).
# Optional: EVAL_JSONL (source test_*.jsonl; its user queries replace the ones
#           parsed from the shards, and every clip in it must have a prediction),
#           ALLOW_MISSING (set to score partial predictions when EVAL_JSONL has
#           clips without one, e.g. after a crashed shard), OUT_DIR (default
#           <PREDICTIONS>.eval_ref, a trailing .json stripped first),
#           MODEL_ID (output-file id; default basename of PREDICTIONS without .json),
#           NUM_WORKERS (concurrent judge requests, default 8),
#           SKIP_F1 / SKIP_LLM_SCORE / SKIP_MM_TRAJQ (set to skip a step),
#           OPENAI_BASE_URL, JUDGE_MODEL (see proactvl/metrics/gpt_client_utils.py).
#
# MM-TrajQ decodes frames from the absolute video_path recorded at inference,
# so the videos must still be there; clips whose video cannot be decoded are
# skipped, its average is over the scored clips only, and the step fails if no
# clip is scored. Each step that runs recomputes its outputs from scratch and
# overwrites them; the judge steps also append their averages to
# $OUT_DIR/judges/log.txt.

set -euo pipefail

: "${PREDICTIONS:?set PREDICTIONS=/path/to/streaming_eval_<ts> (dir of streaming_eval.shard*.json) or one streaming_eval.shard*.json}"
: "${NUM_WORKERS:=8}"

# Resolve user paths against the caller's cwd, then run from the repo root so
# `python -m ...` works from anywhere.
CALLER_PWD="$(pwd)"
abs_path() {
    case "$1" in
        /*) printf '%s\n' "$1" ;;
        *) printf '%s\n' "${CALLER_PWD}/$1" ;;
    esac
}
PREDICTIONS="$(abs_path "${PREDICTIONS%/}")"
for _var in EVAL_JSONL OUT_DIR; do
    if [[ -n "${!_var:-}" ]]; then
        printf -v "${_var}" '%s' "$(abs_path "${!_var}")"
    fi
done
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$REPO_ROOT"

PRED="$PREDICTIONS"
EVAL_JSONL="${EVAL_JSONL:-}"

if [[ -z "${OUT_DIR:-}" ]]; then
    PRED_DIR="$(dirname "$PRED")"
    PRED_STEM="$(basename "$PRED" | sed -E 's/\.(json|jsonl)$//')"
    OUT_DIR="${PRED_DIR}/${PRED_STEM}.eval_ref"
fi
mkdir -p "$OUT_DIR"

if [[ -z "${MODEL_ID:-}" ]]; then
    MODEL_ID="$(basename "$PRED" | sed -E 's/\.(json|jsonl)$//')"
fi

PRED_REF="$OUT_DIR/pred_reference.jsonl"
LABEL_REF="$OUT_DIR/label_reference.jsonl"
F1_OUT="$OUT_DIR/${MODEL_ID}_f1_only.json"
JUDGE_OUT_DIR="$OUT_DIR/judges"
mkdir -p "$JUDGE_OUT_DIR"

echo "=============================================================="
echo "[compute_metrics] OUT_DIR  = $OUT_DIR"
echo "[compute_metrics] MODEL_ID = $MODEL_ID"
echo "[compute_metrics] PRED     = $PRED"
echo "[compute_metrics] EVAL_JSONL = ${EVAL_JSONL:-<none>}"
echo "=============================================================="

echo
echo "[step 1/4] adapting predictions to the metric input schema"
ADAPT_ARGS=( --predictions "$PRED" --out-pred "$PRED_REF" --out-label "$LABEL_REF" )
if [[ -n "$EVAL_JSONL" ]]; then
    ADAPT_ARGS+=( --eval-jsonl "$EVAL_JSONL" )
    if [[ -n "${ALLOW_MISSING:-}" ]]; then
        ADAPT_ARGS+=( --allow-missing )
    fi
fi
python -m proactvl.metrics.adapt_predictions "${ADAPT_ARGS[@]}"

if [[ -z "${SKIP_F1:-}" ]]; then
    echo
    echo "[step 2/4] f1_only"
    python -m proactvl.metrics.f1_only "$PRED_REF" --output "$F1_OUT"
else
    echo "[step 2/4] f1_only SKIPPED (SKIP_F1 set)"
fi

if [[ -z "${SKIP_LLM_SCORE:-}" ]]; then
    echo
    echo "[step 3/4] llm_score (LiveU + FinalQ, 1-10 rubric)"
    python -m proactvl.metrics.llm_score \
        --model_id "$MODEL_ID" \
        --prediction_jsonl "$PRED_REF" \
        --asr_jsonl "$LABEL_REF" \
        --output_dir "$JUDGE_OUT_DIR" \
        --num_workers "$NUM_WORKERS"
else
    echo "[step 3/4] llm_score SKIPPED (SKIP_LLM_SCORE set)"
fi

if [[ -z "${SKIP_MM_TRAJQ:-}" ]]; then
    echo
    echo "[step 4/4] mm_trajq_score (MM-TrajQ, sampled frames + trajectory, 1-10)"
    python -m proactvl.metrics.mm_trajq_score \
        --model_id "$MODEL_ID" \
        --prediction_jsonl "$PRED_REF" \
        --asr_jsonl "$LABEL_REF" \
        --output_dir "$JUDGE_OUT_DIR" \
        --num_workers "$NUM_WORKERS"
else
    echo "[step 4/4] mm_trajq_score SKIPPED (SKIP_MM_TRAJQ set)"
fi

echo
echo "=============================================================="
echo "[compute_metrics] SUMMARY"
echo "=============================================================="
python eval/summarize_metrics.py "$OUT_DIR"

echo
echo "=============================================================="
echo "[compute_metrics] DONE. Artifacts in: $OUT_DIR"
echo "=============================================================="
