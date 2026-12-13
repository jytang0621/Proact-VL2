#!/usr/bin/env bash
# Streaming evaluation of a Proact-VL2 checkpoint, one worker per GPU.
#
# Required: CKPT (merged checkpoint; a LoRA adapter only with PROACTVL_EVAL_BACKEND=hf),
#           EVAL_JSONL (test_*.jsonl), DATA_ROOT (video root; PROACT_VL_DATA_ROOT
#           is accepted as a fallback).
# Optional (default):
#   BASE_MODEL (Qwen/Qwen3-VL-4B-Instruct)   base for a LoRA adapter in CKPT
#   N_GPUS (1)               workers, clamped to the visible GPUs; if
#           CUDA_VISIBLE_DEVICES is set, worker i runs on its i-th entry
#   OUT_DIR (<CKPT>/streaming_eval_<ts>, or <EVAL_ROOT>/<label>__streaming_eval_<ts>
#           when CKPT is not writable)
#   EVAL_ROOT (outputs/eval)  parent of the fallback output and the frame cache
#   PROACTVL_EVAL_BACKEND (sglang)   sglang (merged checkpoint only), or hf
#   PROACTVL_ATTN_IMPL (flash_attention_2)   attn_implementation of the hf
#           backend (e.g. sdpa where flash-attn is not installed)
#   PROACTVL_SGLANG_MEM_FRACTION (0.8)   mem_fraction_static of the sglang engine
#   MAX_NEW_TOKENS (64), REPETITION_PENALTY (1.05), DO_SAMPLE (0),
#   TEMPERATURE (1.0), TOP_K (0)   per-second decoding (greedy by default;
#           TEMPERATURE / TOP_K apply only with DO_SAMPLE=1); seeds depend only on
#           the record index and the second
#   INJECT_HISTORY (1)       0 leaves the record's history out of the first turn
#   RECORD_CONCURRENCY (4)   records decoded together per worker (sglang only)
#   STAGGER_WORKERS (1), STAGGER_TIMEOUT (1800)   start worker 0 alone until
#           it has loaded the model
#   KEEP_INTERMEDIATE (0)    1 keeps the prepared shards and sidecar files
#           (always kept when a worker fails, so failed shards can be rerun)
#   Frame cache (sglang only): PROACTVL_EVAL_FRAME_CACHE (1; 0 decodes with
#           qwen_vl_utils), PROACTVL_VIDEO_MIN_PIXELS / _MAX_PIXELS /
#           PROACTVL_VIDEO_MAX_SECONDS (128*28*28 / 196*28*28 / 60; the last caps
#           the cached seconds per clip, 2 frames each), PROACTVL_VIDEO_IMAGE_PATCH_SIZE
#           (from CKPT's processor), PROACTVL_EVAL_FRAME_CACHE_ROOT
#           (<EVAL_ROOT>/frame_cache/...), PROACTVL_FRAME_CACHE_REBUILD (0),
#           PROACTVL_FRAME_CACHE_WORKERS (8), PROACTVL_FRAME_CACHE_BATCH_SECONDS (16),
#           PROACTVL_FRAME_CACHE_REQUIRED (1)
#   Prompt logging: PROACTVL_LOG_PROMPTS (2), PROACTVL_DUMP_ALL_PROMPTS (0),
#           PROACTVL_PROMPT_DUMP_DIR (prompt_dumps)
# TOKENIZERS_PARALLELISM, PYTORCH_CUDA_ALLOC_CONF and FORCE_QWENVL_VIDEO_READER
# get worker defaults below and can be overridden.
#
# The hf backend decodes with qwen_vl_utils under the SFT pixel budget; the
# sglang backend reads a pre-decoded frame cache with a fixed per-frame budget.
# The decoding defaults are the paper's evaluation settings: greedy decoding
# with at most 64 new tokens per second and repetition penalty 1.05.
#
# Every run writes a fresh streaming_eval.shard<g>.json per worker; existing
# shard files in OUT_DIR are overwritten.

set -euo pipefail

: "${CKPT:?set CKPT=/path/to/proactvl2_checkpoint (Proact-VL2 SFT/RL checkpoint)}"
: "${EVAL_JSONL:?set EVAL_JSONL=/path/to/eval.jsonl}"
DATA_ROOT=${DATA_ROOT:-${PROACT_VL_DATA_ROOT:-}}
: "${DATA_ROOT:?set DATA_ROOT (or PROACT_VL_DATA_ROOT)=/path/to/DATA}"
BASE_MODEL=${BASE_MODEL:-Qwen/Qwen3-VL-4B-Instruct}

# Resolve user paths against the caller's cwd, then run from the repo root so
# `python -m ...` works from anywhere.
CALLER_PWD="$(pwd)"
abs_path() {
    case "$1" in
        /*) printf '%s\n' "$1" ;;
        *) printf '%s\n' "${CALLER_PWD}/$1" ;;
    esac
}
if [[ -e "${CKPT}" ]]; then
    CKPT="$(abs_path "${CKPT}")"
fi
EVAL_JSONL="$(abs_path "${EVAL_JSONL}")"
DATA_ROOT="$(abs_path "${DATA_ROOT}")"
if [[ -e "${BASE_MODEL}" ]]; then
    BASE_MODEL="$(abs_path "${BASE_MODEL}")"
fi
for _var in OUT_DIR EVAL_ROOT PROACTVL_EVAL_FRAME_CACHE_ROOT; do
    if [[ -n "${!_var:-}" ]]; then
        printf -v "${_var}" '%s' "$(abs_path "${!_var}")"
    fi
done
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$REPO_ROOT"
N_GPUS=${N_GPUS:-1}
if ! [[ "${N_GPUS}" =~ ^[1-9][0-9]*$ ]]; then
    echo "[launch] ERROR: N_GPUS must be a positive integer, got ${N_GPUS}" >&2
    exit 2
fi
# Worker i runs on GPU_IDS[i]: the entries of CUDA_VISIBLE_DEVICES when set,
# otherwise every GPU listed by nvidia-smi.
GPU_IDS=()
if [ -n "${CUDA_VISIBLE_DEVICES+set}" ]; then
  IFS=',' read -r -a GPU_IDS <<< "${CUDA_VISIBLE_DEVICES// /}"
else
  _N_NODE_GPUS=$(nvidia-smi -L 2>/dev/null | grep -c '^GPU ' || true)
  for ((i=0; i<${_N_NODE_GPUS:-0}; i++)); do GPU_IDS+=("${i}"); done
fi
_AVAIL_GPUS=${#GPU_IDS[@]}
if [ "${_AVAIL_GPUS}" -le 0 ]; then
  echo "[launch] ERROR: zero GPUs visible; refusing to prepare or launch eval workers" >&2
  exit 2
fi
if [ "$N_GPUS" -gt "$_AVAIL_GPUS" ]; then
  echo "[launch] clamping N_GPUS ${N_GPUS} -> ${_AVAIL_GPUS} (GPUs visible: ${GPU_IDS[*]})"
  N_GPUS=$_AVAIL_GPUS
fi
MAX_NEW_TOKENS=${MAX_NEW_TOKENS:-64}
REPETITION_PENALTY=${REPETITION_PENALTY:-1.05}
INJECT_HISTORY=${INJECT_HISTORY:-1}
DO_SAMPLE=${DO_SAMPLE:-0}
TEMPERATURE=${TEMPERATURE:-1.0}
TOP_K=${TOP_K:-0}
RECORD_CONCURRENCY=${RECORD_CONCURRENCY:-4}
if ! [[ "${RECORD_CONCURRENCY}" =~ ^[1-9][0-9]*$ ]]; then
    echo "[launch] ERROR: RECORD_CONCURRENCY must be a positive integer, got ${RECORD_CONCURRENCY}" >&2
    exit 2
fi
KEEP_INTERMEDIATE=${KEEP_INTERMEDIATE:-0}

TS=$(date +%Y%m%d_%H%M%S)
_ckpt_basename="$(basename "${CKPT}")"
_ckpt_parent="$(basename "$(dirname "${CKPT}")")"
case "${_ckpt_basename}" in
    checkpoint-*|final|actor_merged_hf) MODEL_LABEL="${_ckpt_parent}__${_ckpt_basename}" ;;
    *) MODEL_LABEL="${_ckpt_basename}" ;;
esac
EVAL_ROOT=${EVAL_ROOT:-${REPO_ROOT}/outputs/eval}
OUT_DIR=${OUT_DIR:-}
if [ -z "${OUT_DIR}" ]; then
    if [ -d "${CKPT}" ] && [ -w "${CKPT}" ]; then
        OUT_DIR="${CKPT}/streaming_eval_${TS}"
    else
        OUT_DIR="${EVAL_ROOT}/${MODEL_LABEL}__streaming_eval_${TS}"
    fi
fi
SHARD_DIR="${OUT_DIR}/.shards_in"
LOG_DIR="${OUT_DIR}/_shard_logs"
mkdir -p "${SHARD_DIR}" "${LOG_DIR}"

export PYTHONPATH="${REPO_ROOT}:${PYTHONPATH:-}"
# Shard stdout goes to a log file; unbuffered so the STAGGER wait below sees
# the "[eval_shard] [1/" line as soon as it is printed.
export PYTHONUNBUFFERED=1
export TOKENIZERS_PARALLELISM=${TOKENIZERS_PARALLELISM:-false}
export PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}
if [ -n "${CONDA_PREFIX:-}" ]; then
    export LD_LIBRARY_PATH=${CONDA_PREFIX}/lib:${LD_LIBRARY_PATH:-}
fi
export FORCE_QWENVL_VIDEO_READER=${FORCE_QWENVL_VIDEO_READER:-torchcodec}

PROACTVL_EVAL_BACKEND=${PROACTVL_EVAL_BACKEND:-sglang}
export PROACTVL_EVAL_BACKEND
if [ "${PROACTVL_EVAL_BACKEND}" = "sglang" ] && [ -f "${CKPT}/adapter_config.json" ]; then
    echo "[launch] ERROR: ${CKPT} is a LoRA adapter; the sglang backend needs a merged" \
         "checkpoint (sft/scripts/merge_lora.py) or use PROACTVL_EVAL_BACKEND=hf" >&2
    exit 2
fi

PROACTVL_EVAL_FRAME_CACHE=${PROACTVL_EVAL_FRAME_CACHE:-1}
export PROACTVL_VIDEO_MIN_PIXELS=${PROACTVL_VIDEO_MIN_PIXELS:-$((128 * 28 * 28))}
export PROACTVL_VIDEO_MAX_PIXELS=${PROACTVL_VIDEO_MAX_PIXELS:-$((196 * 28 * 28))}
export PROACTVL_VIDEO_MAX_SECONDS=${PROACTVL_VIDEO_MAX_SECONDS:-60}
PROACTVL_EVAL_FRAME_CACHE_ROOT=${PROACTVL_EVAL_FRAME_CACHE_ROOT:-}
USE_FRAME_CACHE=0
if [ "${PROACTVL_EVAL_BACKEND}" = "sglang" ] && [ "${PROACTVL_EVAL_FRAME_CACHE}" = "1" ]; then
    USE_FRAME_CACHE=1
    PROACTVL_VIDEO_IMAGE_PATCH_SIZE=${PROACTVL_VIDEO_IMAGE_PATCH_SIZE:-$(
        python -c 'import sys; from transformers import AutoProcessor; print(int(AutoProcessor.from_pretrained(sys.argv[1]).image_processor.patch_size))' \
            "${CKPT}"
    )}
    _EVAL_CACHE_DIGEST=$(sha256sum "${EVAL_JSONL}" | cut -c1-12)
    _EVAL_CACHE_NAME=$(basename "${EVAL_JSONL%.*}")
    PROACTVL_EVAL_FRAME_CACHE_ROOT=${PROACTVL_EVAL_FRAME_CACHE_ROOT:-${EVAL_ROOT}/frame_cache/${_EVAL_CACHE_NAME}_${_EVAL_CACHE_DIGEST}_patch${PROACTVL_VIDEO_IMAGE_PATCH_SIZE}_px${PROACTVL_VIDEO_MAX_PIXELS}}
fi


echo "[launch] ckpt       = ${CKPT}"
echo "[launch] eval_jsonl = ${EVAL_JSONL}"
echo "[launch] n_gpus     = ${N_GPUS} (devices ${GPU_IDS[*]:0:${N_GPUS}})"
echo "[launch] gen        = max_new_tokens=${MAX_NEW_TOKENS}  repetition_penalty=${REPETITION_PENALTY}  inject_history=${INJECT_HISTORY}"
echo "[launch] decode     = do_sample=${DO_SAMPLE}  temperature=${TEMPERATURE}  top_k=${TOP_K}"
echo "[launch] records    = concurrency=${RECORD_CONCURRENCY} per GPU worker"
echo "[launch] backend    = ${PROACTVL_EVAL_BACKEND}"
echo "[launch] out_dir    = ${OUT_DIR}"
if [ "${USE_FRAME_CACHE}" = "1" ]; then
    echo "[launch] frame_cache= ${PROACTVL_EVAL_FRAME_CACHE_ROOT}"
    echo "[launch] video_spec = patch=${PROACTVL_VIDEO_IMAGE_PATCH_SIZE} min_px=${PROACTVL_VIDEO_MIN_PIXELS} max_px=${PROACTVL_VIDEO_MAX_PIXELS} max_seconds=${PROACTVL_VIDEO_MAX_SECONDS}"
fi

PREP_ARGS=(
    --input "${EVAL_JSONL}"
    --shard-dir "${SHARD_DIR}"
    --selection-summary "${OUT_DIR}/.selection_summary.json"
    --config-out "${OUT_DIR}/.config.json"
    --data-root "${DATA_ROOT}"
    --workers "${N_GPUS}"
    --seed 0
    --ckpt "${CKPT}"
    --base-model "${BASE_MODEL}"
    --max-new-tokens "${MAX_NEW_TOKENS}"
    --repetition-penalty "${REPETITION_PENALTY}"
)
python -m data_pipeline.eval.prepare_eval_shards "${PREP_ARGS[@]}"

if [ "${USE_FRAME_CACHE}" = "1" ]; then
    export PROACTVL_FRAME_CACHE_MANIFEST="${PROACTVL_EVAL_FRAME_CACHE_ROOT}/manifest.json"
    export PROACTVL_FRAME_CACHE_REQUIRED=${PROACTVL_FRAME_CACHE_REQUIRED:-1}
    _FRAME_CACHE_FORCE=()
    if [ "${PROACTVL_FRAME_CACHE_REBUILD:-0}" = "1" ]; then
        _FRAME_CACHE_FORCE+=(--force)
    fi
    python -m data_pipeline.rl.build_video_frame_cache \
        --eval-jsonl "${EVAL_JSONL}" \
        --output-root "${PROACTVL_EVAL_FRAME_CACHE_ROOT}" \
        --data-root "${DATA_ROOT}" \
        --workers "${PROACTVL_FRAME_CACHE_WORKERS:-8}" \
        --batch-seconds "${PROACTVL_FRAME_CACHE_BATCH_SECONDS:-16}" \
        --image-patch-size "${PROACTVL_VIDEO_IMAGE_PATCH_SIZE}" \
        --min-pixels "${PROACTVL_VIDEO_MIN_PIXELS}" \
        --max-pixels "${PROACTVL_VIDEO_MAX_PIXELS}" \
        --max-seconds "${PROACTVL_VIDEO_MAX_SECONDS}" \
        "${_FRAME_CACHE_FORCE[@]}"
    if [ ! -f "${PROACTVL_FRAME_CACHE_MANIFEST}" ]; then
        echo "[launch] ERROR: frame-cache manifest missing: ${PROACTVL_FRAME_CACHE_MANIFEST}" >&2
        exit 1
    fi
    echo "[launch] frame cache ready: ${PROACTVL_FRAME_CACHE_MANIFEST}"
fi

# prepare_eval_shards publishes shard0..shard{K-1}, all nonempty, K <= N_GPUS.
_SHARD_FILES=("${SHARD_DIR}"/shard*.jsonl)
N_WORKERS=${#_SHARD_FILES[@]}
echo "[launch] workers    = ${N_WORKERS}"

STAGGER_WORKERS=${STAGGER_WORKERS:-1}
STAGGER_TIMEOUT=${STAGGER_TIMEOUT:-1800}

PIDS=()

launch_shard() {
    local g=$1
    local LOG="${LOG_DIR}/shard${g}.log"
    local dev=${GPU_IDS[$g]}
    echo "[gpu ${g}] launching on device ${dev} -> ${LOG}"
    CUDA_VISIBLE_DEVICES=${dev} python -m proactvl.eval.run_eval_shard \
        --base-model "${BASE_MODEL}" \
        --ckpt "${CKPT}" \
        --shard-jsonl "${SHARD_DIR}/shard${g}.jsonl" \
        --shard-json-out "${OUT_DIR}/streaming_eval.shard${g}.json" \
        --selection-summary-json "${OUT_DIR}/.selection_summary.json" \
        --config-json "${OUT_DIR}/.config.json" \
        --max-new-tokens "${MAX_NEW_TOKENS}" \
        --repetition-penalty "${REPETITION_PENALTY}" \
        --inject-history "${INJECT_HISTORY}" \
        --do-sample "${DO_SAMPLE}" \
        --temperature "${TEMPERATURE}" \
        --top-k "${TOP_K}" \
        --record-concurrency "${RECORD_CONCURRENCY}" \
        > "${LOG}" 2>&1 &
    PIDS+=($!)
}

FIRST_WORKER=0
if [ "${STAGGER_WORKERS}" = "1" ]; then
    # Start shard0 alone and wait until its model is loaded (it then prints
    # "[eval_shard] [1/...") so the other workers read the weights from the
    # warm OS page cache.
    launch_shard 0
    FIRST_LOG="${LOG_DIR}/shard0.log"
    echo "[launch] STAGGER: waiting up to ${STAGGER_TIMEOUT}s for shard0 to load the model..."
    ELAPSED=0
    while ! grep -qE "^\[eval_shard\] \[1/" "${FIRST_LOG}" 2>/dev/null; do
        if ! kill -0 "${PIDS[0]}" 2>/dev/null; then
            echo "[launch] WARNING: shard0 exited before loading the model; launching the remaining workers"
            break
        fi
        if [ ${ELAPSED} -ge ${STAGGER_TIMEOUT} ]; then
            echo "[launch] WARNING: timeout (${STAGGER_TIMEOUT}s) waiting for shard0; launching the remaining workers"
            break
        fi
        sleep 5
        ELAPSED=$((ELAPSED + 5))
    done
    echo "[launch] launching the remaining workers after ${ELAPSED}s"
    FIRST_WORKER=1
else
    echo "[launch] STAGGER_WORKERS=0: launching all workers in parallel"
fi
for ((g=FIRST_WORKER; g<N_WORKERS; g++)); do
    launch_shard ${g}
done

echo "[main] waiting on ${#PIDS[@]} workers..."
FAIL=0
for g in "${!PIDS[@]}"; do
    pid=${PIDS[$g]}
    if wait "${pid}"; then
        echo "[gpu ${g}] OK (pid ${pid})"
    else
        rc=$?
        echo "[gpu ${g}] FAILED rc=${rc} (pid ${pid}) -- see ${LOG_DIR}/shard${g}.log"
        FAIL=$((FAIL + 1))
    fi
done

if [ "${FAIL}" -gt 0 ]; then
    echo "[main] ${FAIL} worker(s) failed; kept ${SHARD_DIR} and the sidecar files." >&2
    echo "[main] The streaming_eval.shard<g>.json of a failed worker is partial; do not" \
         "score this dir. Fix the error in its log, then rerun the whole eval" \
         "(same CKPT/EVAL_JSONL, a new OUT_DIR), or rerun only shard <g> with:" >&2
    echo "  CUDA_VISIBLE_DEVICES=<gpu> PYTHONPATH=${REPO_ROOT} python -m proactvl.eval.run_eval_shard \\" >&2
    echo "    --base-model ${BASE_MODEL} --ckpt ${CKPT} \\" >&2
    echo "    --shard-jsonl ${SHARD_DIR}/shard<g>.jsonl --shard-json-out ${OUT_DIR}/streaming_eval.shard<g>.json \\" >&2
    echo "    --selection-summary-json ${OUT_DIR}/.selection_summary.json --config-json ${OUT_DIR}/.config.json \\" >&2
    echo "    --max-new-tokens ${MAX_NEW_TOKENS} --repetition-penalty ${REPETITION_PENALTY} --inject-history ${INJECT_HISTORY} \\" >&2
    echo "    --do-sample ${DO_SAMPLE} --temperature ${TEMPERATURE} --top-k ${TOP_K} --record-concurrency ${RECORD_CONCURRENCY}" >&2
    echo "  (with the same PROACTVL_* environment, e.g. PROACTVL_EVAL_BACKEND=${PROACTVL_EVAL_BACKEND}" \
         "and PROACTVL_FRAME_CACHE_MANIFEST=${PROACTVL_FRAME_CACHE_MANIFEST:-<unset>})" >&2
elif [ "${KEEP_INTERMEDIATE}" = "0" ]; then
    rm -rf "${SHARD_DIR}"
    rm -f "${OUT_DIR}/.selection_summary.json" "${OUT_DIR}/.config.json"
    echo "[cleanup] removed .shards_in/, .selection_summary.json, .config.json (KEEP_INTERMEDIATE=1 to keep)"
fi

echo "[main] done; failures=${FAIL}"
echo "[main] outputs in ${OUT_DIR}"
exit ${FAIL}
