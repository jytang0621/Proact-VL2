# SFT

Weighted LoRA fine-tuning of the base model, then merging the adapter into it.

## Run

```bash
MODEL_PATH=<base-model> \
DATA_ROOT=VIDEOS \
TRAIN_JSONL=OUT/sft/sft_train_<N>k.jsonl \
OUTPUT_DIR=runs/sft \
bash sft/scripts/train_sft.sh
```

The merged model is written to `runs/sft/final_merged` and is the starting point for RL. Use a new `OUTPUT_DIR` for each run; resuming is not supported. The script can be launched from any directory; relative paths in these variables are resolved against your current directory.

Hyperparameters default to [`arguments.py`](arguments.py); extra `--<argument> value` pairs override them, e.g. `--attn_implementation sdpa` without FlashAttention. All environment variables are listed at the top of [`scripts/train_sft.sh`](scripts/train_sft.sh). Run `wandb login` first, or set `WANDB_MODE=offline`.
