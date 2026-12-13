# RL

Trajectory-level GRPO from the merged SFT checkpoint, rewarded by an MLLM judge (MM-TrajQ) minus a length penalty.

## Run

```bash
# 1. Train
SFT_CKPT=runs/sft/final_merged \
PROACT_TRAIN_FILE=OUT/rl/train.jsonl \
PROVIDER_INDEX_DIR=OUT/rl \
PROACT_VL_DATA_ROOT=VIDEOS \
OPENAI_API_KEY=... \
bash rl/recipe/proactive/run_scripts/train_grpo.sh

# 2. Export a checkpoint to Hugging Face format (writes .../actor_merged_hf)
bash rl/scripts/merge_rl_actor.sh runs/<timestamp>/checkpoints/global_step_<step>
```

Training uses all visible GPUs (`CUDA_VISIBLE_DEVICES`, or all GPUs listed by `nvidia-smi`; the count must be even) and writes to `runs/<timestamp>/`. It starts its own Ray cluster with a per-run temp dir and on exit stops only that cluster; to run a second job on the same node, also set free `RAY_PORT` and `RAY_DASHBOARD_PORT`.

Instead of exporting them, the variables (including API keys) can go in `rl/recipe/proactive/run_scripts/env.local.sh`, copied from [`env.local.example.sh`](recipe/proactive/run_scripts/env.local.example.sh); it is git-ignored and loaded by `train_grpo.sh`, as is `<repo>/.env` (`KEY=value` lines). Variables set in the environment or on the command line take precedence over assignments to the same name in these files, but values the files derive from them do not follow: e.g. setting `PROACT_RL_DATA_DIR` alone does not change the `PROACT_TRAIN_FILE` / `PROVIDER_INDEX_DIR` that `env.local.sh` derives from it, so set those directly.

The judge can be any OpenAI-compatible endpoint: set `OPENAI_BASE_URL` and `JUDGE_MODEL`. Run `wandb login` first, or set `WANDB_MODE=offline`. Training options are listed at the top of [`train_grpo.sh`](recipe/proactive/run_scripts/train_grpo.sh), reward options in [`reward_function.py`](recipe/proactive/reward_function.py).

Judge requests are retried (`REWARD_JUDGE_MAX_RETRIES`, default 5, for request errors; `REWARD_JUDGE_PARSE_RETRIES`, default 3, while the reply misses rollout scores). A rollout that still has no score is handled as in TRL's GRPOTrainer: it is left out of its group's GRPO mean and std, gets advantage 0, and a warning is logged; `reward_component/reward_valid/mean` tracks the scored fraction. Authentication, permission, and unknown-model errors stop training, and so does a judge that scores no rollout in `REWARD_JUDGE_MAX_FAILED_GROUPS` (default 16) consecutive groups, e.g. an endpoint that rejects JSON mode (`response_format=json_object`) or image input; requests rejected with HTTP 400 are not retried.

`rl/verl/` is a subset of [verl](https://github.com/volcengine/verl) with our changes applied (listed in [`changes/verl_patch.diff`](changes/verl_patch.diff)).
