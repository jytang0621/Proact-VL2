# Evaluation

Streaming inference on an evaluation split, then the F1, LiveU, FinalQ, and MM-TrajQ metrics.

## Run

```bash
# 1. Inference (writes <CKPT>/streaming_eval_<timestamp>/)
CKPT=runs/<timestamp>/checkpoints/global_step_<step>/actor_merged_hf \
EVAL_JSONL=OUT/rl/eval/test_in_domain.jsonl \
DATA_ROOT=VIDEOS \
N_GPUS=<num_gpus> \
bash eval/scripts/run_eval_parallel.sh

# 2. Metrics (writes <PREDICTIONS>.eval_ref/ and prints a per-task summary)
PREDICTIONS=<CKPT>/streaming_eval_<timestamp> \
EVAL_JSONL=OUT/rl/eval/test_in_domain.jsonl \
OPENAI_API_KEY=... \
bash eval/scripts/compute_metrics.sh
```

`EVAL_JSONL` can be `test_in_domain.jsonl` or `test_ood.jsonl`. Decoding defaults to the paper's settings, greedy with at most 64 new tokens per second and repetition penalty 1.05. The default backend is sglang, which needs a merged checkpoint; set `PROACTVL_EVAL_BACKEND=hf` to evaluate a LoRA adapter with Hugging Face Transformers (its attention kernel is `PROACTVL_ATTN_IMPL`, default `flash_attention_2`; use `sdpa` without FlashAttention). `PROACTVL_SGLANG_MEM_FRACTION` (default 0.8) sets the sglang engine's `mem_fraction_static`. Workers run on the GPUs listed in `CUDA_VISIBLE_DEVICES` when it is set (worker *i* on its *i*-th entry), otherwise on all GPUs of the node.

If a worker fails, `run_eval_parallel.sh` exits non-zero, keeps the prepared shards, and prints how to rerun; its partial `streaming_eval.shard<g>.json` should not be scored. `compute_metrics.sh` refuses to score predictions that miss clips of `EVAL_JSONL` (set `ALLOW_MISSING=1` to override). MM-TrajQ skips clips whose video can no longer be decoded and averages over the scored clips; it fails when it could score no clip (e.g. the videos moved).

The judge can be any OpenAI-compatible endpoint: set `OPENAI_BASE_URL` and `JUDGE_MODEL`. All options are listed at the top of [`run_eval_parallel.sh`](scripts/run_eval_parallel.sh) and [`compute_metrics.sh`](scripts/compute_metrics.sh). To compare runs, pass their `*.eval_ref` directories (or a parent directory to search) to `python eval/summarize_metrics.py`; for each eval directory (labelled by its path relative to the common parent and by `<checkpoint>:<eval set>`) it prints F1, LiveU, FinalQ, MM-TrajQ, and Overlength (%) as in the paper, plus the precision and recall behind F1: one row per setting present (in-domain: Solo Commentary, Collaborative Commentary, Guidance, Collaborative Presentation; out-of-domain: TFT, COA, EgoExoLearn) and an Overall row.

## General video benchmarks

MVBench and Video-MME, through an external [VLMEvalKit](https://github.com/open-compass/VLMEvalKit) checkout (use `videomme` for Video-MME):

```bash
python eval/general_bench/run_general_video_eval.py mvbench \
  --model-path <merged-checkpoint> --model-name proactvl2 \
  --eval-repo /path/to/VLMEvalKit --data-root /path/to/benchmark-data --output-root /path/to/results
```
