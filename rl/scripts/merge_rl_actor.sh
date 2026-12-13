#!/usr/bin/env bash
# Convert a verl FSDP RL checkpoint into a Hugging Face model directory.
#
# Usage: bash rl/scripts/merge_rl_actor.sh <global_step_dir-or-actor_dir> [--force]
#
# Run inside the proactvl2 conda env (verl is installed there). The merged model is
# written to <global_step_dir>/actor_merged_hf.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"

if ! command -v python >/dev/null 2>&1; then
  echo "ERROR: no python on PATH; activate the proactvl2 conda env first." >&2
  exit 1
fi

if [[ $# -lt 1 ]]; then
  echo "usage: $0 <ckpt-or-actor-dir> [--force]" >&2
  exit 2
fi

INPUT="$1"; shift
FORCE=0
for arg in "$@"; do
  case "$arg" in
    --force) FORCE=1 ;;
    *) echo "unknown arg: $arg" >&2; exit 2 ;;
  esac
done

INPUT="$(realpath "$INPUT")"
if [[ -d "$INPUT/actor" && -f "$INPUT/actor/fsdp_config.json" ]]; then
  CKPT_ROOT="$INPUT"
  ACTOR_DIR="$INPUT/actor"
elif [[ -f "$INPUT/fsdp_config.json" ]]; then
  ACTOR_DIR="$INPUT"
  CKPT_ROOT="$(dirname "$INPUT")"
else
  echo "ERROR: $INPUT is not a verl FSDP checkpoint" >&2
  echo "       expected either a dir containing actor/fsdp_config.json" >&2
  echo "       or the actor dir itself (with fsdp_config.json inside)" >&2
  exit 1
fi

OUT_DIR="${CKPT_ROOT}/actor_merged_hf"

if [[ ! -d "$ACTOR_DIR/huggingface" ]]; then
  echo "ERROR: $ACTOR_DIR/huggingface missing — merger needs the processor snapshot" >&2
  exit 1
fi

if [[ -d "$OUT_DIR" && -f "$OUT_DIR/config.json" && $FORCE -eq 0 ]]; then
  if compgen -G "$OUT_DIR/model*.safetensors" > /dev/null \
       || [[ -f "$OUT_DIR/pytorch_model.bin" ]]; then
    echo "[merge] already merged: $OUT_DIR (pass --force to re-merge)"
    echo "$OUT_DIR"
    exit 0
  fi
fi

echo "[merge] actor    = $ACTOR_DIR"
echo "[merge] target   = $OUT_DIR"
echo "[merge] python   = $(command -v python)"

mkdir -p "$OUT_DIR"

python "${REPO_ROOT}/rl/scripts/_run_fsdp_merger.py" merge \
    --backend fsdp \
    --local_dir "$ACTOR_DIR" \
    --target_dir "$OUT_DIR"

echo
echo "[merge] done. Evaluate this checkpoint with:"
echo "  CKPT=$OUT_DIR EVAL_JSONL=... DATA_ROOT=... bash eval/scripts/run_eval_parallel.sh"
echo "$OUT_DIR"
