#!/usr/bin/env bash
# Weighted LoRA SFT of Qwen3-VL-4B, followed by merging the adapter into the base.
#
# Usage: MODEL_PATH=... DATA_ROOT=... TRAIN_JSONL=... OUTPUT_DIR=... \
#            bash sft/scripts/train_sft.sh [--<sft.train argument> VALUE ...]
#
# Optimization and weighting hyperparameters default to the values in
# sft/arguments.py; extra arguments are forwarded to `python -m sft.train` and
# override them (e.g. `--learning_rate 5e-5`). The effective batch size is
# NPROC * PER_DEVICE_BATCH * GRAD_ACCUM; GRAD_ACCUM is derived from
# EFFECTIVE_BATCH (default 64) unless set explicitly. Training does not resume:
# OUTPUT_DIR must not already contain checkpoints.
#
# Environment variables (default):
#   MODEL_PATH, DATA_ROOT, TRAIN_JSONL, OUTPUT_DIR   required
#   NPROC (8)                       GPUs per node
#   PER_DEVICE_BATCH (1)            per-GPU micro-batch size
#   EFFECTIVE_BATCH (64)            global batch size, used to derive GRAD_ACCUM
#   GRAD_ACCUM (derived)            set it when EFFECTIVE_BATCH is not divisible
#   DS_CONFIG (sft/configs/deepspeed_zero2.json)   DeepSpeed config; it offloads
#                                   the optimizer state to CPU
#   LOG_DIR (OUTPUT_DIR/logs), LOG_FILE (LOG_DIR/train_<timestamp>.log)
#   MERGE_LORA (1)                  merge the adapter into OUTPUT_DIR/final_merged
#   MERGED_DIR (OUTPUT_DIR/final_merged), MERGE_DEVICE_MAP (cpu; auto uses GPUs)
#   WANDB_NAME_OVERRIDE (proactvl_sft_<timestamp>), WANDB_RUN_GROUP (proactvl_sft)
#   WANDB_RESUME (never)            WANDB_RUN_ID is always unset
#   FORCE_QWENVL_VIDEO_READER (torchcodec), TORCHCODEC_NUM_THREADS (8)
#   PYTORCH_CUDA_ALLOC_CONF (expandable_segments:True), TOKENIZERS_PARALLELISM (false)
#   TORCH_NCCL_HEARTBEAT_TIMEOUT_SEC (7200)
#
# The script can be launched from any directory: it cds to the repo root.
# Relative MODEL_PATH (when it exists locally; otherwise it is an HF hub id),
# DATA_ROOT, TRAIN_JSONL, OUTPUT_DIR, LOG_DIR, LOG_FILE and MERGED_DIR are
# resolved against the caller's cwd first; a relative DS_CONFIG is too when it
# exists there, otherwise it is taken relative to the repo root. Paths passed as
# extra arguments are not rewritten, so give them as absolute paths.
#
# Outputs: OUTPUT_DIR/checkpoint-* (every 50 steps), OUTPUT_DIR/final (adapter,
# projector, processor), OUTPUT_DIR/final_merged (merged model), and the log.
set -euo pipefail

require_env() {
    local name="$1" desc="$2"
    if [[ -z "${!name:-}" ]]; then
        echo "[train_sft] ERROR: ${name} is required (${desc})." >&2
        exit 1
    fi
}
require_env MODEL_PATH "base model path or HF id, e.g. Qwen3-VL-4B-Instruct"
require_env DATA_ROOT "dataset root that relative video paths resolve against"
require_env TRAIN_JSONL "SFT training JSONL"
require_env OUTPUT_DIR "output directory for checkpoints and logs"

# Resolve user paths against the caller's cwd, then run from the repo root so
# `python -m sft.train` and the default DS_CONFIG work from anywhere.
CALLER_PWD="$(pwd)"
abs_path() {
    case "$1" in
        /*) printf '%s\n' "$1" ;;
        *) printf '%s\n' "${CALLER_PWD}/$1" ;;
    esac
}
if [[ -e "${MODEL_PATH}" ]]; then
    MODEL_PATH="$(abs_path "${MODEL_PATH}")"
fi
DATA_ROOT="$(abs_path "${DATA_ROOT}")"
TRAIN_JSONL="$(abs_path "${TRAIN_JSONL}")"
OUTPUT_DIR="$(abs_path "${OUTPUT_DIR}")"
for _var in LOG_DIR LOG_FILE MERGED_DIR; do
    if [[ -n "${!_var:-}" ]]; then
        printf -v "${_var}" '%s' "$(abs_path "${!_var}")"
    fi
done
if [[ -n "${DS_CONFIG:-}" && -e "${DS_CONFIG}" ]]; then
    DS_CONFIG="$(abs_path "${DS_CONFIG}")"
fi
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "${REPO_ROOT}"

export PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}
export TOKENIZERS_PARALLELISM=${TOKENIZERS_PARALLELISM:-false}
export TORCH_NCCL_HEARTBEAT_TIMEOUT_SEC=${TORCH_NCCL_HEARTBEAT_TIMEOUT_SEC:-7200}

if [[ -n "${CONDA_PREFIX:-}" ]]; then
    export LD_LIBRARY_PATH=${CONDA_PREFIX}/lib:${LD_LIBRARY_PATH:-}
fi
export FORCE_QWENVL_VIDEO_READER=${FORCE_QWENVL_VIDEO_READER:-torchcodec}
export TORCHCODEC_NUM_THREADS=${TORCHCODEC_NUM_THREADS:-8}

ulimit -n 65535 || true

RUN_TAG=$(date +%Y%m%d_%H%M%S)
unset WANDB_RUN_ID
export WANDB_RESUME=${WANDB_RESUME:-never}
export WANDB_NAME=${WANDB_NAME_OVERRIDE:-proactvl_sft_${RUN_TAG}}
export WANDB_RUN_GROUP=${WANDB_RUN_GROUP:-proactvl_sft}

NPROC=${NPROC:-8}
PER_DEVICE_BATCH=${PER_DEVICE_BATCH:-1}
EFFECTIVE_BATCH=${EFFECTIVE_BATCH:-64}
if [[ -z "${GRAD_ACCUM:-}" ]]; then
    if (( EFFECTIVE_BATCH % (NPROC * PER_DEVICE_BATCH) != 0 )); then
        echo "[train_sft] ERROR: EFFECTIVE_BATCH=${EFFECTIVE_BATCH} is not divisible by NPROC*PER_DEVICE_BATCH=$((NPROC * PER_DEVICE_BATCH)); set GRAD_ACCUM explicitly." >&2
        exit 1
    fi
    GRAD_ACCUM=$(( EFFECTIVE_BATCH / (NPROC * PER_DEVICE_BATCH) ))
fi
echo "[train_sft] nproc=${NPROC} per_device=${PER_DEVICE_BATCH} grad_accum=${GRAD_ACCUM} effective_batch=$((NPROC * PER_DEVICE_BATCH * GRAD_ACCUM))"

LOG_DIR=${LOG_DIR:-${OUTPUT_DIR}/logs}
mkdir -p "${LOG_DIR}"
LOG_FILE=${LOG_FILE:-${LOG_DIR}/train_${RUN_TAG}.log}
echo "[train_sft] logging to ${LOG_FILE}"

DS_CONFIG=${DS_CONFIG:-sft/configs/deepspeed_zero2.json}
echo "[train_sft] ds_config=${DS_CONFIG}"

torchrun --nproc_per_node=${NPROC} -m sft.train \
    --model_name_or_path "${MODEL_PATH}" \
    --deepspeed "${DS_CONFIG}" \
    --ddp_timeout 7200 \
    --data_dir_path "${DATA_ROOT}" \
    --combined_train_jsonl "${TRAIN_JSONL}" \
    --output_dir "${OUTPUT_DIR}" \
    --per_device_train_batch_size ${PER_DEVICE_BATCH} \
    --gradient_accumulation_steps ${GRAD_ACCUM} \
    --logging_steps 10 \
    --save_steps 50 \
    --gradient_checkpointing True \
    --gradient_checkpointing_kwargs '{"use_reentrant": false}' \
    --dataloader_num_workers 6 \
    --dataloader_pin_memory False \
    --report_to wandb \
    "$@" \
    2>&1 | tee -a "${LOG_FILE}"

MERGE_LORA=${MERGE_LORA:-1}
if [[ "${MERGE_LORA}" == "1" ]]; then
    MERGED_DIR=${MERGED_DIR:-${OUTPUT_DIR}/final_merged}
    echo "[train_sft] merging LoRA adapter -> ${MERGED_DIR}"
    python -m sft.scripts.merge_lora \
        --base_model "${MODEL_PATH}" \
        --adapter_dir "${OUTPUT_DIR}/final" \
        --output_dir "${MERGED_DIR}" \
        --torch_dtype bfloat16 \
        --device_map "${MERGE_DEVICE_MAP:-cpu}" \
        2>&1 | tee -a "${LOG_FILE}"
fi
