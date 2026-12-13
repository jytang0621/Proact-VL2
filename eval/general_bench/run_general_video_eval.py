#!/usr/bin/env python3
"""Evaluate Qwen3-VL or a merged Proact-VL2 checkpoint on general video benchmarks.

Uses an external VLMEvalKit checkout exposing Qwen3VLChat, MVBench and VideoMME.
All model, evaluator, data and output paths are explicit.
The offline protocol uses 8 sampled frames by default, not 2 FPS streaming,
and local exact-match scoring. Decoding samples (do_sample=True, temperature
0.7, top_p 0.9, top_k 20, repetition_penalty 1.15, max_new_tokens 12) without
a fixed seed, so repeated runs can differ slightly.
"""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys


DATASETS = {
    "mvbench": ("MVBench", "MVBench"),
    "videomme": ("VideoMME", "Video-MME"),
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate a local Qwen3-VL or Proact-VL2 model on a general video benchmark."
    )
    parser.add_argument("benchmark", choices=DATASETS)
    parser.add_argument("--model-path", type=Path, required=True)
    parser.add_argument("--model-name", required=True)
    parser.add_argument("--eval-repo", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--frames", type=int, default=8,
                        help="Frames sampled per video.")
    parser.add_argument("--with-subtitles", action="store_true",
                        help="Video-MME only: include subtitles.")
    parser.add_argument("--mode", choices=("all", "infer", "eval"), default="all",
                        help="VLMEvalKit --mode.")
    parser.add_argument("--dry-run", action="store_true",
                        help="Print the command and config without running.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    # VLMEvalKit runs with cwd=eval_repo, so every path handed to it must be
    # absolute (relative ones are taken relative to the caller's cwd).
    eval_repo = args.eval_repo.resolve()
    args.model_path = args.model_path.resolve()
    args.data_root = args.data_root.resolve()
    args.output_root = args.output_root.resolve()
    run_py = eval_repo / "run.py"
    model_weights = [
        args.model_path / "model.safetensors.index.json",  # sharded
        args.model_path / "model.safetensors",  # single file
    ]

    if not run_py.is_file():
        raise SystemExit(f"Missing VLMEvalKit entry point: {run_py}")
    if args.mode != "eval" and not any(p.is_file() for p in model_weights):
        raise SystemExit(
            f"Missing merged HF model weights in {args.model_path}: expected "
            "model.safetensors.index.json or model.safetensors"
        )
    if args.frames <= 0:
        raise SystemExit("--frames must be positive")
    if args.with_subtitles and args.benchmark == "mvbench":
        raise SystemExit("MVBench does not support --with-subtitles")
    if (
        not args.model_name
        or any(c in args.model_name for c in ("/", "\\"))
        or args.model_name in (".", "..")
    ):
        raise SystemExit("--model-name must be a nonempty filename component")

    model_name = args.model_name
    dataset_class, dataset_id = DATASETS[args.benchmark]
    dataset_name = f"{dataset_id}_{args.frames}frame"
    if args.with_subtitles:
        dataset_name += "_subs"

    config = {
        "model": {
            model_name: {
                "class": "Qwen3VLChat",
                "model_path": str(args.model_path),
                "use_custom_prompt": False,
                "use_audio_in_video": False,
                "video_llm": False,
                "max_new_tokens": 12,
                "do_sample": True,
                "torch_dtype": "bfloat16",
                "temperature": 0.7,
                "top_p": 0.9,
                "top_k": 20,
                "repetition_penalty": 1.15,
                "fps": None,
                "nframe": args.frames,
            }
        },
        "data": {
            dataset_name: {
                "class": dataset_class,
                "dataset": dataset_id,
                "nframe": args.frames,
                "use_subtitle": args.with_subtitles,
            }
        },
    }

    runtime_dir = args.output_root / model_name / "runtime"
    config_path = runtime_dir / f"{dataset_name}.json"
    command = [
        sys.executable,
        str(run_py),
        "--config",
        str(config_path),
        "--work-dir",
        str(args.output_root),
        "--mode",
        args.mode,
        "--judge",
        "exact_matching",
        "--api-nproc",
        "1",
    ]

    env = os.environ.copy()
    env["HF_HUB_OFFLINE"] = "1"
    env["TRANSFORMERS_OFFLINE"] = "1"
    env["VLMEVALKIT_USE_MODELSCOPE"] = "0"
    env["LMUData"] = str(args.data_root)
    env["PYTHONPATH"] = str(eval_repo) + os.pathsep + env.get("PYTHONPATH", "")
    print(f"LMUData: {env['LMUData']}")
    print(f"Output: {args.output_root}")
    print("Command:", " ".join(command))
    if args.dry_run:
        print("Config:", json.dumps(config, indent=2))
        return 0
    if not args.data_root.is_dir():
        raise SystemExit(f"Missing local data root: {args.data_root}")
    runtime_dir.mkdir(parents=True, exist_ok=True)
    config_path.write_text(json.dumps(config, indent=2) + "\n")
    return subprocess.call(command, cwd=eval_repo, env=env)


if __name__ == "__main__":
    raise SystemExit(main())
