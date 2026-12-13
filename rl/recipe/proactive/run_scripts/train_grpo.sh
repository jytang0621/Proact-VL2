#!/bin/bash
# GRPO training for Proact-VL2 on a single node.
#
# Usage: bash rl/recipe/proactive/run_scripts/train_grpo.sh [--nproc-per-node N]
#
# Required environment: SFT_CKPT, PROACT_TRAIN_FILE (.jsonl), PROVIDER_INDEX_DIR,
# PROACT_VL_DATA_ROOT, OPENAI_API_KEY. They can be exported, or written to
# run_scripts/env.local.sh (copy env.local.example.sh; git-ignored, so API
# keys stay out of the repository) or <repo>/.env, which are loaded first.
# Variables set in the environment or on the command line take precedence over
# assignments to the same name in both files; values the files derive from them
# (e.g. PROACT_TRAIN_FILE from PROACT_RL_DATA_DIR) still use the files' values
# (see env.sh).
#
# Optional environment (default):
#   RUNS_ROOT ($PWD/runs), RUN_DIR ($RUNS_ROOT/<timestamp>)   outputs; must not
#       already contain checkpoints (resuming is not supported)
#   EXP_NAME (proactvl2-<RUN_DIR name>), WANDB_PROJECT (proact_vl_rl),
#   WANDB_MODE (online), WANDB_INIT_TIMEOUT (180), WANDB_CONSOLE (off)
#   RAY_PORT (6379), RAY_DASHBOARD_PORT (8265), RAY_OBJECT_STORE_MEMORY (Ray default)
#       a second run on the same node needs a free RAY_PORT and RAY_DASHBOARD_PORT
#   ACTOR_LR (1e-7), KL_LOSS_COEF (0.01), CLIP_RATIO_LOW / CLIP_RATIO_HIGH (0.2)
#   ROLLOUT_N (4), ROLLOUT_TEMPERATURE (1.2), ROLLOUT_GPU_MEM_UTIL (0.3)
#   PROACTVL_MAX_NEW_TOKENS_PER_TURN (100), FREEZE_VISION_TOWER (True)
#   ACTOR_ATTN_IMPL (flash_attention_2; set sdpa if flash-attn is not installed)
#   ACTOR_ENABLE_ACTIVATION_OFFLOAD (False), USE_LEGACY_WORKER_IMPL (enable)
#   SAVE_FREQ (5)
#   PROACTVL_VIDEO_MIN_PIXELS / PROACTVL_VIDEO_MAX_PIXELS (128*28*28 / 196*28*28)
#   PROACTVL_FRAME_CACHE_ROOT ($PROVIDER_INDEX_DIR/video_frame_cache_px<max>),
#   PROACTVL_FRAME_CACHE_REBUILD (0), PROACTVL_FRAME_CACHE_WORKERS (8),
#   PROACTVL_FRAME_CACHE_BATCH_SECONDS (16)
#   PROACTVL_EPISODE_INDEX, PROACTVL_PARTNER_TEXT_INDEX,
#   PROACTVL_PARTNER_SOURCE_TEXT_INDEX, PROACTVL_PARTNER_TIMING_MANIFEST
#       (the data_pipeline.rl outputs in $PROVIDER_INDEX_DIR)
#   PROACTVL_MIX_{SOLO,MULTI,GUIDANCE,SLIDECAST}_WEIGHT (6, 12, 8, 1)
#   PYTORCH_CUDA_ALLOC_CONF (garbage_collection_threshold:0.8)
#   PROACT_TOOL_CONFIG (rl/recipe/proactive/tool_config/proactvl_streaming_1sec_50sec.yaml)
# Reward and judge settings (REWARD_*, JUDGE_*, OPENAI_*) are listed in
# reward_function.py and proactvl/metrics/gpt_client_utils.py.
#
# The rollout uses tensor_model_parallel_size=2, so the GPU count must be even.
# It defaults to the number of entries in CUDA_VISIBLE_DEVICES, or else to the
# GPUs listed by nvidia-smi.
#
# The script starts its own Ray head with a per-run --temp-dir
# (/tmp/ray_XXXXXX, linked from $RUN_DIR/logs/ray) and on exit stops only the
# processes of that cluster; other Ray clusters on the node are left running.
#
# Every variable exported here reaches the Ray workers because this script
# starts the local Ray cluster itself (after all exports). Reward and judge
# settings that are not exported here keep the defaults defined in
# reward_function.py and proactvl/metrics/gpt_client_utils.py; export them
# before running this script to override. Sampler weights are read here
# (PROACTVL_MIX_*_WEIGHT) and passed to diverse_sampler.py as Hydra overrides.

set -o pipefail

source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/env.sh"

NPROC_PER_NODE=""
while [[ $# -gt 0 ]]; do
    case "$1" in
        --nproc-per-node)
            if [[ $# -lt 2 || -z "$2" || "$2" == --* ]]; then
                echo "ERROR: --nproc-per-node requires a value" >&2
                exit 2
            fi
            NPROC_PER_NODE="$2"
            shift 2
            ;;
        *)
            echo "Unknown arg: $1"
            echo "Usage: $0 [--nproc-per-node N]"
            exit 1
            ;;
    esac
done

if [[ -z "$NPROC_PER_NODE" ]]; then
    if [[ -n "${CUDA_VISIBLE_DEVICES:-}" ]]; then
        IFS=',' read -r -a _visible_gpus <<< "$CUDA_VISIBLE_DEVICES"
        NPROC_PER_NODE=0
        for _gpu in "${_visible_gpus[@]}"; do
            [[ -n "${_gpu// /}" ]] && NPROC_PER_NODE=$((NPROC_PER_NODE + 1))
        done
    elif command -v nvidia-smi >/dev/null 2>&1; then
        NPROC_PER_NODE="$(nvidia-smi -L 2>/dev/null | grep -c '^GPU ')"
    fi
fi
if ! [[ "$NPROC_PER_NODE" =~ ^[1-9][0-9]*$ ]]; then
    echo "[train_grpo] could not determine the GPU count (got '${NPROC_PER_NODE}');" \
        "set CUDA_VISIBLE_DEVICES or pass --nproc-per-node N" >&2
    exit 1
fi
if (( NPROC_PER_NODE % 2 != 0 )); then
    echo "[train_grpo] $NPROC_PER_NODE GPU(s): an even number is required" \
        "(rollout tensor_model_parallel_size=2)" >&2
    exit 1
fi
RAY_PORT="${RAY_PORT:-6379}"
RAY_ADDRESS="127.0.0.1:$RAY_PORT"
echo "[train_grpo] nproc_per_node=$NPROC_PER_NODE ray=$RAY_ADDRESS"

_HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export WANDB_MODE="${WANDB_MODE:-online}"
export WANDB_INIT_TIMEOUT="${WANDB_INIT_TIMEOUT:-180}"
export WANDB_CONSOLE="${WANDB_CONSOLE:-off}"
export PROACTVL_VIDEO_MIN_PIXELS="${PROACTVL_VIDEO_MIN_PIXELS:-$((128*28*28))}"
export PROACTVL_VIDEO_MAX_PIXELS="${PROACTVL_VIDEO_MAX_PIXELS:-$((196*28*28))}"
for _video_budget_var in \
        PROACTVL_VIDEO_MIN_PIXELS \
        PROACTVL_VIDEO_MAX_PIXELS; do
    _video_budget_value="${!_video_budget_var}"
    if ! [[ "$_video_budget_value" =~ ^[1-9][0-9]*$ ]]; then
        echo "[train_grpo] invalid $_video_budget_var=$_video_budget_value (positive integer required)" >&2
        exit 1
    fi
done
if (( PROACTVL_VIDEO_MAX_PIXELS < PROACTVL_VIDEO_MIN_PIXELS )); then
    echo "[train_grpo] PROACTVL_VIDEO_MAX_PIXELS must be >= PROACTVL_VIDEO_MIN_PIXELS" >&2
    exit 1
fi
echo "[train_grpo] RL video budget: min_pixels=$PROACTVL_VIDEO_MIN_PIXELS max_pixels=$PROACTVL_VIDEO_MAX_PIXELS"

_missing_required=()
_placeholder_required=()
for _required_var in \
        SFT_CKPT \
        PROACT_TRAIN_FILE \
        PROACT_VL_DATA_ROOT \
        PROVIDER_INDEX_DIR \
        OPENAI_API_KEY; do
    if [[ -z "${!_required_var:-}" ]]; then
        _missing_required+=("$_required_var")
    elif [[ "${!_required_var}" == "<"* || "${!_required_var}" == "/path/to/"* ]]; then
        # Placeholder copied from env.local.example.sh.
        _placeholder_required+=("$_required_var=${!_required_var}")
    fi
done
if (( ${#_placeholder_required[@]} > 0 )); then
    echo "[train_grpo] placeholder value(s) still set: ${_placeholder_required[*]}" >&2
    echo "[train_grpo] replace them in run_scripts/env.local.sh (or <repo>/.env) or set them on the command line" >&2
fi
if (( ${#_missing_required[@]} > 0 )); then
    echo "[train_grpo] missing required environment variable(s): ${_missing_required[*]}" >&2
    echo "[train_grpo] SFT_CKPT is the merged SFT checkpoint that initializes RL;" >&2
    echo "[train_grpo] OPENAI_API_KEY (plus OPENAI_BASE_URL for a non-OpenAI endpoint)" >&2
    echo "[train_grpo] configures the MM-TrajQ judge. See rl/README.md." >&2
    exit 2
fi
if (( ${#_placeholder_required[@]} > 0 )); then
    exit 2
fi
case "$PROACT_TRAIN_FILE" in
    *.jsonl) ;;
    *)
        echo "[train_grpo] PROACT_TRAIN_FILE must be the RL episode .jsonl written by data_pipeline.rl" >&2
        exit 2
        ;;
esac
if [[ ! -d "$SFT_CKPT" ]]; then
    echo "[train_grpo] missing model dir: $SFT_CKPT" >&2
    exit 1
fi
# Read by the reward function and the video provider in the Ray workers.
export PROACT_VL_DATA_ROOT
export WANDB_PROJECT="${WANDB_PROJECT:-proact_vl_rl}"

PROJECT_ROOT="$(cd "$_HERE/../../../.." && pwd)"
RUNS_ROOT="${RUNS_ROOT:-$PWD/runs}"
RAY_DASHBOARD_PORT="${RAY_DASHBOARD_PORT:-8265}"
export PYTHONPATH="$PROJECT_ROOT:${PYTHONPATH:-}"

export VERL_AUTO_PADDING=TRUE
export RAY_IGNORE_UNHANDLED_ERRORS=1
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-garbage_collection_threshold:0.8}"

KL_LOSS_COEF="${KL_LOSS_COEF:-0.01}"
ACTOR_ENABLE_ACTIVATION_OFFLOAD="${ACTOR_ENABLE_ACTIVATION_OFFLOAD:-False}"
case "${ACTOR_ENABLE_ACTIVATION_OFFLOAD,,}" in
    true|false) ;;
    *)
        echo "[train_grpo] invalid ACTOR_ENABLE_ACTIVATION_OFFLOAD=$ACTOR_ENABLE_ACTIVATION_OFFLOAD (True|False)" >&2
        exit 1
        ;;
esac
export PROACTVL_MAX_NEW_TOKENS_PER_TURN="${PROACTVL_MAX_NEW_TOKENS_PER_TURN:-100}"
# Prompt-visible partner track. The source track and timing manifest default to
# its siblings (see partner_timing.py); set PROACTVL_PARTNER_SOURCE_TEXT_INDEX /
# PROACTVL_PARTNER_TIMING_MANIFEST to override.
export PROACTVL_PARTNER_TEXT_INDEX="${PROACTVL_PARTNER_TEXT_INDEX:-$PROVIDER_INDEX_DIR/partner_text_per_episode.json}"
export PROACTVL_EPISODE_INDEX="${PROACTVL_EPISODE_INDEX:-$PROVIDER_INDEX_DIR/user_turns_episodes.json}"
ROLLOUT_N="${ROLLOUT_N:-4}"
USE_LEGACY_WORKER_IMPL="${USE_LEGACY_WORKER_IMPL:-enable}"
echo "[train_grpo] reward=MM-TrajQ adv_estimator=grpo kl_loss_coef=$KL_LOSS_COEF rollout_n=$ROLLOUT_N"
echo "[train_grpo] actor gradient_checkpointing=True activation_offload=$ACTOR_ENABLE_ACTIVATION_OFFLOAD"

# Optional sampler category weights (non-negative integers); unset categories
# keep DEFAULT_CATEGORY_WEIGHTS in diverse_sampler.py.
_sampler_weight_args=()
for _mix in solo_commentary:SOLO multi_commentary:MULTI guidance:GUIDANCE slidecast:SLIDECAST; do
    _mix_var="PROACTVL_MIX_${_mix#*:}_WEIGHT"
    if [[ -n "${!_mix_var:-}" ]]; then
        _sampler_weight_args+=("+data.sampler.category_weights.${_mix%%:*}=${!_mix_var}")
    fi
done

_TOOL_CONFIG="${PROACT_TOOL_CONFIG:-$PROJECT_ROOT/rl/recipe/proactive/tool_config/proactvl_streaming_1sec_50sec.yaml}"
# One decision per second for at most 50 seconds; must equal max_seconds in the
# tool config.
MAX_SECONDS=50
if [[ ! -f "$_TOOL_CONFIG" ]]; then
    echo "[train_grpo] missing tool config: $_TOOL_CONFIG" >&2
    exit 1
fi
_tool_max_seconds="$(sed -nE 's/^[[:space:]]*max_seconds:[[:space:]]*([0-9]+)[[:space:]]*(#.*)?$/\1/p' "$_TOOL_CONFIG")"
if [[ "$_tool_max_seconds" != "$MAX_SECONDS" ]]; then
    echo "[train_grpo] max_seconds in $_TOOL_CONFIG is '${_tool_max_seconds}'," \
        "but train_grpo.sh uses MAX_SECONDS=$MAX_SECONDS; make them equal" >&2
    exit 1
fi

if [[ ! -f "$PROACTVL_PARTNER_TEXT_INDEX" ]]; then
    echo "[train_grpo] missing partner text index: $PROACTVL_PARTNER_TEXT_INDEX" >&2
    exit 1
fi
python - <<'PY' || exit 1
import os
from rl.recipe.proactive.partner_timing import (
    TRACK_PROMPT_VISIBLE,
    TRACK_SOURCE,
    load_partner_track,
    sibling_manifest,
    sibling_source,
)

visible_path = os.environ["PROACTVL_PARTNER_TEXT_INDEX"]
source_path = os.environ.get(
    "PROACTVL_PARTNER_SOURCE_TEXT_INDEX", str(sibling_source(visible_path))
)
manifest_path = os.environ.get(
    "PROACTVL_PARTNER_TIMING_MANIFEST", str(sibling_manifest(visible_path))
)
visible = load_partner_track(visible_path, TRACK_PROMPT_VISIBLE, manifest_path)
source = load_partner_track(source_path, TRACK_SOURCE, manifest_path)
missing_source = sorted(set(visible) - set(source))
if missing_source:
    raise SystemExit(
        "prompt-visible partner episodes missing from source track: "
        + ", ".join(missing_source[:20])
    )
print(
    f"[train_grpo] causal partner artifacts verified: "
    f"source={len(source)} visible={len(visible)} manifest={manifest_path}"
)
PY
if [[ ! -f "$PROACTVL_EPISODE_INDEX" ]]; then
    echo "[train_grpo] missing provider episode index: $PROACTVL_EPISODE_INDEX" >&2
    exit 1
fi
echo "[train_grpo] train=$PROACT_TRAIN_FILE episodes=$PROACTVL_EPISODE_INDEX tool_config=$_TOOL_CONFIG"

# Every run trains from the SFT checkpoint; resuming is not supported.
RUN_DIR="${RUN_DIR:-$RUNS_ROOT/$(date +"%Y%m%d-%H%M%S")}"
if [[ -d "$RUN_DIR/checkpoints" ]] && compgen -G "$RUN_DIR/checkpoints/global_step_*" > /dev/null; then
    echo "[train_grpo] $RUN_DIR already has checkpoints; choose a new RUN_DIR" >&2
    exit 1
fi
mkdir -p "$RUN_DIR"
EXP_NAME="${EXP_NAME:-proactvl2-$(basename "$RUN_DIR")}"
echo "[train_grpo] RUN_DIR=$RUN_DIR W&B run name=$EXP_NAME"

CKPT_DIR="$RUN_DIR/checkpoints"
LOG_DIR="$RUN_DIR/logs"
ROLLOUT_DATA_DIR="$RUN_DIR/rollouts"
export TENSORBOARD_DIR="$RUN_DIR/tensorboard"
export VERL_FILE_LOGGER_PATH="$LOG_DIR/metrics.jsonl"
export WANDB_DIR="$RUN_DIR"
mkdir -p "$CKPT_DIR" "$LOG_DIR" "$ROLLOUT_DATA_DIR" "$TENSORBOARD_DIR"

# 512 tokens per frame budget plus 1024 tokens of prompt overhead.
MAX_PROMPT_LENGTH=$((MAX_SECONDS*512 + 1024))
MAX_RESP_LENGTH=$((MAX_SECONDS*512 + MAX_SECONDS*PROACTVL_MAX_NEW_TOKENS_PER_TURN + 1024))

python -m data_pipeline.rl.stages.validate_rl_episodes "$PROACT_TRAIN_FILE" || {
    echo "[train_grpo] RL episode validation failed"; exit 1;
}

train_parquet="${PROACT_TRAIN_FILE%.*}.parquet"
_BUILD_PARQUET_PY="$PROJECT_ROOT/data_pipeline/rl/build_parquet.py"
if [ ! -f "$train_parquet" ] || [ "$PROACT_TRAIN_FILE" -nt "$train_parquet" ] || [ "$_BUILD_PARQUET_PY" -nt "$train_parquet" ]; then
    echo "[train_grpo] building $train_parquet from $PROACT_TRAIN_FILE"
    python -m data_pipeline.rl.build_parquet \
        --pair "$PROACT_TRAIN_FILE" "$train_parquet" || { echo "build_parquet failed for train"; exit 1; }
fi

# The pre-decoded frame cache is required: rollouts, the actor forward, and the
# MM-TrajQ judge all read frames from it.
PROACTVL_FRAME_CACHE_ROOT="${PROACTVL_FRAME_CACHE_ROOT:-$PROVIDER_INDEX_DIR/video_frame_cache_px${PROACTVL_VIDEO_MAX_PIXELS}}"
export PROACTVL_FRAME_CACHE_MANIFEST="$PROACTVL_FRAME_CACHE_ROOT/manifest.json"
export PROACTVL_FRAME_CACHE_REQUIRED=1
_frame_cache_force=()
if [ "${PROACTVL_FRAME_CACHE_REBUILD:-0}" = "1" ]; then
    _frame_cache_force+=(--force)
fi
python -m data_pipeline.rl.build_video_frame_cache \
    --episode-index "$PROACTVL_EPISODE_INDEX" \
    --output-root "$PROACTVL_FRAME_CACHE_ROOT" \
    --data-root "$PROACT_VL_DATA_ROOT" \
    --workers "${PROACTVL_FRAME_CACHE_WORKERS:-8}" \
    --batch-seconds "${PROACTVL_FRAME_CACHE_BATCH_SECONDS:-16}" \
    --image-patch-size 16 \
    --min-pixels "$PROACTVL_VIDEO_MIN_PIXELS" \
    --max-pixels "$PROACTVL_VIDEO_MAX_PIXELS" \
    --max-seconds "$MAX_SECONDS" \
    "${_frame_cache_force[@]}" || {
    echo "[train_grpo] frame cache build/validation failed"; exit 1;
}
if [ ! -f "$PROACTVL_FRAME_CACHE_MANIFEST" ]; then
    echo "[train_grpo] frame cache manifest missing: $PROACTVL_FRAME_CACHE_MANIFEST"; exit 1;
fi
echo "[train_grpo] frame cache: $PROACTVL_FRAME_CACHE_MANIFEST"

# Start a local Ray head from this shell so that every Ray worker inherits the
# environment above (including OPENAI_API_KEY). An already-running cluster
# would not see it, so refuse to reuse one.
if ray status --address="$RAY_ADDRESS" >/dev/null 2>&1; then
    echo "[train_grpo] a Ray cluster is already running at $RAY_ADDRESS; set RAY_PORT" \
        "(and RAY_DASHBOARD_PORT) to free ports, or stop that cluster first" >&2
    exit 1
fi
# A short per-run temp dir (Ray's socket paths must stay under ~107 chars).
# Every process of this cluster has it on its command line, so cleanup can stop
# exactly this cluster; plain `ray stop` would kill all of the user's clusters.
RAY_TMP_DIR="$(mktemp -d /tmp/ray_XXXXXX)" || exit 1
ln -sfn "$RAY_TMP_DIR" "$LOG_DIR/ray"
_stop_ray_cluster() {
    local _pattern="${RAY_TMP_DIR}([/ ]|\$)"
    pkill -TERM -u "$(id -u)" -f "$_pattern" 2>/dev/null || return 0
    for _ in $(seq 1 15); do
        pgrep -u "$(id -u)" -f "$_pattern" >/dev/null 2>&1 || return 0
        sleep 1
    done
    pkill -KILL -u "$(id -u)" -f "$_pattern" 2>/dev/null || true
}
trap _stop_ray_cluster EXIT
_ray_object_store=()
if [[ -n "${RAY_OBJECT_STORE_MEMORY:-}" ]]; then
    _ray_object_store=(--object-store-memory "$RAY_OBJECT_STORE_MEMORY")
fi
# Ray's client server (10001) and dashboard agent (52365) listen on fixed
# default ports, which a second cluster on this node would also try to take;
# give them free ports so RAY_PORT and RAY_DASHBOARD_PORT are all a second run
# has to change.
read -r _ray_client_port _ray_agent_port < <(python - <<'PY'
import socket
socks = []
for _ in range(2):
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    socks.append(s)
print(*(s.getsockname()[1] for s in socks))
for s in socks:
    s.close()
PY
)
echo "[train_grpo] starting local ray cluster at $RAY_ADDRESS (temp dir $RAY_TMP_DIR)"
ray start --head --port="$RAY_PORT" --dashboard-host=127.0.0.1 --dashboard-port="$RAY_DASHBOARD_PORT" \
    --ray-client-server-port="$_ray_client_port" --dashboard-agent-listen-port="$_ray_agent_port" \
    --temp-dir="$RAY_TMP_DIR" --disable-usage-stats "${_ray_object_store[@]}" </dev/null || exit 1
for _attempt in $(seq 1 30); do
    ray status --address="$RAY_ADDRESS" >/dev/null 2>&1 && break
    sleep 2
done
ray status --address="$RAY_ADDRESS" || exit 1
export RAY_ADDRESS

# Overrides not listed keep the vendored verl defaults. There is no validation
# set: verl requires data.val_files (it always builds a validation dataset), so
# the train parquet is passed only as a placeholder. Validation never runs
# (trainer.test_freq defaults to -1 and val_before_train=False).
python -u -m verl.trainer.main_ppo \
    algorithm.adv_estimator=grpo \
    data.train_files=$train_parquet \
    data.val_files=$train_parquet \
    data.seed=42 \
    actor_rollout_ref.rollout.multi_turn.tool_config_path=$_TOOL_CONFIG \
    actor_rollout_ref.rollout.multi_turn.format=proactvl_always_call \
    actor_rollout_ref.rollout.agent.agent_loop_config_path=$PROJECT_ROOT/rl/recipe/proactive/agent_loop_config.yaml \
    actor_rollout_ref.rollout.agent.default_agent_loop=proactvl_streaming \
    data.train_batch_size=8 \
    data.val_batch_size=8 \
    data.max_prompt_length=$MAX_PROMPT_LENGTH \
    data.truncation='left' \
    data.dataloader_num_workers=0 \
    data.custom_cls.path=$PROJECT_ROOT/rl/verl_ext/cached_video_dataset.py \
    data.custom_cls.name=CachedVideoRLHFDataset \
    +data.sampler.class_path=$PROJECT_ROOT/rl/recipe/proactive/diverse_sampler.py \
    +data.sampler.class_name=DiverseBatchSampler \
    "${_sampler_weight_args[@]}" \
    actor_rollout_ref.model.path=$SFT_CKPT \
    actor_rollout_ref.model.trust_remote_code=True \
    actor_rollout_ref.actor.optim.lr=${ACTOR_LR:-1e-7} \
    actor_rollout_ref.model.enable_activation_offload=$ACTOR_ENABLE_ACTIVATION_OFFLOAD \
    +actor_rollout_ref.model.override_config.attn_implementation=${ACTOR_ATTN_IMPL:-flash_attention_2} \
    actor_rollout_ref.actor.ppo_mini_batch_size=8 \
    actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=1 \
    actor_rollout_ref.actor.entropy_from_logits_with_chunking=True \
    actor_rollout_ref.actor.use_kl_loss=True \
    actor_rollout_ref.actor.kl_loss_coef=$KL_LOSS_COEF \
    actor_rollout_ref.actor.kl_loss_type=low_var_kl \
    actor_rollout_ref.actor.clip_ratio_low=${CLIP_RATIO_LOW:-0.2} \
    actor_rollout_ref.actor.clip_ratio_high=${CLIP_RATIO_HIGH:-0.2} \
    actor_rollout_ref.actor.entropy_coeff=0 \
    actor_rollout_ref.actor.freeze_vision_tower=${FREEZE_VISION_TOWER:-True} \
    actor_rollout_ref.actor.fsdp_config.param_offload=True \
    actor_rollout_ref.actor.fsdp_config.optimizer_offload=True \
    actor_rollout_ref.rollout.tensor_model_parallel_size=2 \
    actor_rollout_ref.rollout.gpu_memory_utilization=${ROLLOUT_GPU_MEM_UTIL:-0.3} \
    actor_rollout_ref.rollout.n=$ROLLOUT_N \
    actor_rollout_ref.rollout.prompt_length=$MAX_PROMPT_LENGTH \
    actor_rollout_ref.rollout.response_length=$MAX_RESP_LENGTH \
    actor_rollout_ref.rollout.temperature=${ROLLOUT_TEMPERATURE:-1.2} \
    actor_rollout_ref.rollout.top_k=10 \
    actor_rollout_ref.rollout.name=sglang \
    actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=1 \
    actor_rollout_ref.rollout.calculate_log_probs=True \
    actor_rollout_ref.rollout.multi_turn.enable=True \
    actor_rollout_ref.rollout.multi_turn.max_assistant_turns=$((MAX_SECONDS+10)) \
    +actor_rollout_ref.rollout.engine_kwargs.sglang.attention_backend=torch_native \
    +actor_rollout_ref.rollout.engine_kwargs.sglang.disable_overlap_schedule=True \
    +actor_rollout_ref.rollout.engine_kwargs.sglang.disable_cuda_graph=True \
    actor_rollout_ref.ref.fsdp_config.param_offload=True \
    actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=1 \
    algorithm.use_kl_in_reward=False \
    trainer.use_legacy_worker_impl=$USE_LEGACY_WORKER_IMPL \
    trainer.logger=['console','tensorboard','wandb','file'] \
    trainer.project_name="$WANDB_PROJECT" \
    trainer.experiment_name="$EXP_NAME" \
    trainer.val_before_train=False \
    trainer.rollout_data_dir="$ROLLOUT_DATA_DIR" \
    trainer.default_local_dir="$CKPT_DIR" \
    trainer.n_gpus_per_node=$NPROC_PER_NODE \
    trainer.save_freq=${SAVE_FREQ:-5} \
    trainer.total_epochs=1 \
    trainer.resume_mode=disable \
    reward.reward_manager.name=proactvl_cross_rollout \
    custom_reward_function.path=$PROJECT_ROOT/rl/recipe/proactive/reward_function.py \
    custom_reward_function.name=compute_score \
    </dev/null 2>&1 | tee -a "$LOG_DIR/train.log"

train_rc=${PIPESTATUS[0]}
if [ "$train_rc" -ne 0 ]; then
    echo "[train_grpo] training failed (rc=$train_rc). log: $LOG_DIR/train.log"
    exit "$train_rc"
fi
