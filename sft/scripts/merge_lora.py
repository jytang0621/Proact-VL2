"""Merge a LoRA adapter into its base model and save the full weights.

Loads on CPU by default, then saves a self-contained checkpoint (model and
processor) that can be served without peft. Refuses to write into a directory
that already holds a model unless --overwrite is given.
"""
import argparse
import logging
import os

import torch
from peft import PeftModel
from transformers import AutoModelForImageTextToText, AutoProcessor


logging.basicConfig(
    format="[%(asctime)s] - [%(levelname)s] - [%(name)s]: %(message)s",
    level=logging.INFO,
)
logger = logging.getLogger("merge_lora")


def parse_args():
    p = argparse.ArgumentParser(description="Merge a LoRA adapter into its base model.")
    p.add_argument("--base_model", required=True,
                   help="Path to the base (un-LoRA'd) model.")
    p.add_argument("--adapter_dir", required=True,
                   help="Directory with adapter_config.json and adapter_model.safetensors.")
    p.add_argument("--output_dir", required=True,
                   help="Where to write the merged full-weight checkpoint.")
    p.add_argument("--torch_dtype", default="bfloat16",
                   choices=["bfloat16", "float16", "float32"],
                   help="Dtype to load and save the weights in.")
    p.add_argument("--device_map", default="cpu",
                   help="Device map for loading; 'auto' uses the available GPUs.")
    p.add_argument("--overwrite", action="store_true",
                   help="Write into --output_dir even if it already contains a model.")
    return p.parse_args()


def main():
    args = parse_args()
    dtype = {"bfloat16": torch.bfloat16,
             "float16": torch.float16,
             "float32": torch.float32}[args.torch_dtype]

    if os.path.exists(os.path.join(args.output_dir, "config.json")):
        if not args.overwrite:
            raise SystemExit(
                f"[merge_lora] {args.output_dir} already contains a model; "
                "pass --overwrite or choose another --output_dir."
            )
        logger.warning("Overwriting the model in %s", args.output_dir)

    logger.info("Loading base model from %s (dtype=%s, device_map=%s)",
                args.base_model, args.torch_dtype, args.device_map)
    base = AutoModelForImageTextToText.from_pretrained(
        args.base_model,
        torch_dtype=dtype,
        device_map=args.device_map,
        low_cpu_mem_usage=True,
    )

    logger.info("Attaching adapter from %s", args.adapter_dir)
    model = PeftModel.from_pretrained(base, args.adapter_dir)

    logger.info("Merging adapter into base weights")
    model = model.merge_and_unload()

    os.makedirs(args.output_dir, exist_ok=True)
    logger.info("Saving merged model to %s", args.output_dir)
    model.save_pretrained(
        args.output_dir,
        safe_serialization=True,
        max_shard_size="2GB",
    )

    processor = AutoProcessor.from_pretrained(args.base_model)
    processor.save_pretrained(args.output_dir)
    logger.info("Done.")


if __name__ == "__main__":
    main()
