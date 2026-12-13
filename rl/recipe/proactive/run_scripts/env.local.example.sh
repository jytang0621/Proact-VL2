# Copy to env.local.sh (git-ignored) and fill in; train_grpo.sh loads it
# through env.sh. Variables already set in the environment (e.g. on the
# command line) take precedence over the values assigned to them here, but not
# over values derived from them here: PROACT_TRAIN_FILE and PROVIDER_INDEX_DIR
# below use this file's PROACT_RL_DATA_DIR even if it is set in the environment.

export SFT_CKPT="/path/to/proactvl_sft_merged_checkpoint"
# Output root of data_pipeline.rl (--output-root); only used on the next lines.
export PROACT_RL_DATA_DIR="/path/to/rl_data"
export PROACT_TRAIN_FILE="$PROACT_RL_DATA_DIR/train.jsonl"
export PROVIDER_INDEX_DIR="$PROACT_RL_DATA_DIR"
export PROACT_VL_DATA_ROOT="/path/to/data_root"

export OPENAI_API_KEY="<your-judge-api-key>"
# Optional: any OpenAI-compatible endpoint (Azure OpenAI v1, vLLM, SGLang, ...).
# export OPENAI_BASE_URL="https://your-endpoint/v1"
# export JUDGE_MODEL="gpt-5.2"

# Or run `wandb login` once instead.
# export WANDB_API_KEY="<your-wandb-api-key>"
