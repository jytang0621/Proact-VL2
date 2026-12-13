"""Run verl's FSDP -> Hugging Face model merger with an SDPA attention backend.

Same CLI as ``python -m verl.model_merger`` (FSDP backend only). If the saved
actor config requests a flash-attention backend, it is switched to ``sdpa``:
the merger only builds the model to copy weights into it, so merging then needs
neither flash-attn nor a GPU. The saved weights are unchanged.

Usage (see merge_rl_actor.sh):
    python rl/scripts/_run_fsdp_merger.py merge \
        --backend fsdp \
        --local_dir <ckpt>/actor \
        --target_dir <ckpt>/actor_merged_hf
"""
from verl.model_merger.base_model_merger import generate_config_from_args, parse_args
from verl.model_merger.fsdp_model_merger import FSDPModelMerger


def main() -> int:
    args = parse_args()
    config = generate_config_from_args(args)

    if config.backend != "fsdp":
        raise NotImplementedError(f"only the fsdp backend is supported, got {config.backend}")
    merger = FSDPModelMerger(config)

    attention_backend = getattr(merger.model_config, "_attn_implementation", None)
    if isinstance(attention_backend, str) and attention_backend.startswith("flash_attention"):
        print(f"[merge] overriding attention backend {attention_backend!r} -> 'sdpa'")
        merger.model_config._attn_implementation = "sdpa"

    merger.merge_and_save()
    merger.cleanup()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
