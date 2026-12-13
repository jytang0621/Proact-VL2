import logging
import os
import re

import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
from peft import LoraConfig, TaskType, get_peft_model
from transformers import (
    AutoModelForImageTextToText,
    AutoProcessor,
    HfArgumentParser,
    Trainer,
    set_seed,
)
from transformers.trainer_utils import get_last_checkpoint

from sft.arguments import (
    SFTDataArguments,
    SFTModelArguments,
    SFTTrainingArguments,
)
from sft.dataset import SFTDataCollator, SFTDataset
from proactvl.utils.constants import DEFAULT_SILENCE_TEXT, IGNORE_INDEX


logging.basicConfig(
    format="[%(asctime)s] - [%(levelname)s] - [%(name)s]: %(message)s",
    level=logging.INFO,
)
logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)


DTYPE_MAP = {
    "float16": torch.float16,
    "bfloat16": torch.bfloat16,
    "float32": torch.float32,
}

# Tokens per cross-entropy chunk; bounds peak memory, does not change the loss.
CE_CHUNK_SIZE = 1024


def _ce_chunk_sum(logits_chunk, labels_chunk, w_chunk, ignore_index):
    """Sum of the (optionally weighted) cross-entropy over one chunk of tokens.

    Activation checkpointing recomputes the fp32 log-softmax in backward, so only
    one chunk of it is held in memory. Ignored positions contribute 0.
    """

    def _fwd(lg):
        ce = F.cross_entropy(
            lg.float(), labels_chunk, ignore_index=ignore_index, reduction="none"
        )
        if w_chunk is not None:
            ce = ce * w_chunk
        return ce.sum()

    return checkpoint(_fwd, logits_chunk, use_reentrant=False)


def weighted_token_cross_entropy(logits, labels, weights, chunk_size=CE_CHUNK_SIZE,
                                 ignore_index=IGNORE_INDEX, num_items_in_batch=None):
    """Causal-LM cross-entropy with optional per-token weights, computed in chunks.

    The weighted sum is divided by the number of supervised tokens (not the sum
    of weights), so upweighted tokens get larger gradients without shrinking the
    rest. The full [tokens, vocab] fp32 logits are never materialized.

    As in Hugging Face's ``fixed_cross_entropy``, ``num_items_in_batch`` is the
    supervised-token count over the whole gradient-accumulation window, so the
    per-microbatch losses add up to the token mean. Without it, the local count of
    supervised tokens is used.
    """
    vocab = logits.shape[-1]
    logits_2d = logits[:, :-1, :].reshape(-1, vocab)
    labels_1d = labels[:, 1:].reshape(-1)
    w_1d = None
    if weights is not None:
        w_1d = weights[:, 1:].reshape(-1).to(torch.float32)
    numer = logits_2d.new_zeros((), dtype=torch.float32)
    n = labels_1d.shape[0]
    for s in range(0, n, chunk_size):
        e = min(s + chunk_size, n)
        numer = numer + _ce_chunk_sum(
            logits_2d[s:e],
            labels_1d[s:e],
            None if w_1d is None else w_1d[s:e],
            ignore_index,
        )
    if num_items_in_batch is not None:
        if torch.is_tensor(num_items_in_batch):
            denom = num_items_in_batch.to(numer.device, torch.float32)
        else:
            denom = torch.as_tensor(
                float(num_items_in_batch), device=numer.device, dtype=torch.float32
            )
        denom = denom.clamp(min=1.0)
    else:
        denom = (labels_1d != ignore_index).sum().clamp(min=1).to(torch.float32)
    return numer / denom


# LoRA targets for the Qwen3-VL ViT blocks, used when freeze_visual=False. They
# carry their parent module because the projector (merger) and the patch
# embedding reuse the leaf names ``linear_fc1`` / ``linear_fc2`` / ``proj``;
# PEFT matches a list entry as a dotted name suffix, so these hit only
# ``visual.blocks.{i}``.
VIT_LORA_TARGET_MODULES = ("attn.qkv", "attn.proj", "mlp.linear_fc1", "mlp.linear_fc2")


def _is_projector_param(name: str) -> bool:
    """True for parameters of the vision-language projector.

    On Qwen3-VL this is ``visual.merger`` plus one ``visual.deepstack_merger_list.{i}``
    per deepstack level. The substring test also matches the PEFT-wrapped names.
    """
    return "visual" in name and "merger" in name


class WeightedTrainer(Trainer):
    """Trainer whose loss is ``weighted_token_cross_entropy``, using the
    ``loss_weights`` from the collator when onset weighting is enabled."""

    def compute_loss(self, model, inputs, return_outputs=False,
                     num_items_in_batch=None, **kwargs):
        weights = inputs.pop("loss_weights", None)
        labels = inputs.pop("labels")
        outputs = model(**inputs)
        loss = weighted_token_cross_entropy(
            outputs.logits, labels, weights, num_items_in_batch=num_items_in_batch
        )
        if (
            self.args.average_tokens_across_devices
            and (self.model_accepts_loss_kwargs or self.compute_loss_func)
            and num_items_in_batch is not None
        ):
            loss = loss * (
                self.accelerator.num_processes
                if self.args.n_gpu <= 1
                else self.args.n_gpu
            )
        return (loss, outputs) if return_outputs else loss


def freeze_requested_modules(model, training_args: SFTTrainingArguments) -> None:
    """Freeze the projector (``freeze_merger``) and the rest of ``visual.*``
    (``freeze_visual``), including LoRA weights that ``lora_target_modules``
    placed there."""
    for name, param in model.named_parameters():
        if _is_projector_param(name):
            if training_args.freeze_merger:
                param.requires_grad = False
        elif training_args.freeze_visual and "visual" in name:
            param.requires_grad = False


def _projector_modules_to_save(model) -> list[str]:
    """PEFT ``modules_to_save`` entries that cover the whole projector.

    PEFT matches ``modules_to_save`` by name suffix, so ``"merger"`` alone misses
    the deepstack mergers (``deepstack_merger_list.{i}``); each one is listed
    explicitly rather than wrapping the ``ModuleList``. Call on the base model
    before ``get_peft_model``.
    """
    keys = ["merger"]
    deepstack_idxs = set()
    pat = re.compile(r"(?:^|\.)deepstack_merger_list\.(\d+)$")
    for name, _ in model.named_modules():
        m = pat.search(name)
        if m:
            deepstack_idxs.add(int(m.group(1)))
    keys += [f"deepstack_merger_list.{i}" for i in sorted(deepstack_idxs)]
    return keys


def _assert_trainability_matches_request(model, training_args: SFTTrainingArguments) -> None:
    """Check that ``requires_grad`` reflects the freeze_* arguments.

    ``get_peft_model`` freezes every base parameter and ``freeze_requested_modules``
    only freezes further, so the projector is trainable only through
    ``modules_to_save`` or LoRA. Fail before the first batch if the resulting trainable
    set does not match ``freeze_visual`` / ``freeze_merger``.
    """
    projector, vit, total = [], [], 0
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        total += param.numel()
        if _is_projector_param(name):
            projector.append(name)
        elif "visual" in name:
            vit.append(name)
    logger.info(
        "[trainable] %.1fM params; projector tensors=%d vit tensors=%d",
        total / 1e6, len(projector), len(vit),
    )

    if not training_args.freeze_merger and not projector:
        raise ValueError(
            "freeze_merger=False but no projector parameter is trainable. "
            "Check the modules_to_save passed to get_peft_model."
        )
    if training_args.freeze_merger and projector:
        raise ValueError(
            f"freeze_merger=True but {len(projector)} projector parameters are "
            f"still trainable, e.g. {projector[:3]}."
        )
    if training_args.freeze_visual and vit:
        raise ValueError(
            f"freeze_visual=True but {len(vit)} ViT parameters are still "
            f"trainable, e.g. {vit[:3]}."
        )
    if not training_args.freeze_visual and not vit:
        raise ValueError(
            "freeze_visual=False but no ViT parameter is trainable. "
            f"Check that the LoRA targets {list(VIT_LORA_TARGET_MODULES)} "
            "exist in the model's vision blocks."
        )


def _lora_target_modules(training_args: SFTTrainingArguments) -> list[str]:
    """``lora_target_modules``, plus the ViT block layers unless ``freeze_visual``.

    ``get_peft_model`` freezes every base parameter, and the default targets
    exist only in the language model, so the ViT is trained only through LoRA
    adapters placed in its blocks.
    """
    targets = list(training_args.lora_target_modules)
    if not training_args.freeze_visual:
        targets += [t for t in VIT_LORA_TARGET_MODULES if t not in targets]
    return targets


def set_model_trainability(model, training_args: SFTTrainingArguments):
    """Wrap the model with LoRA (plus the full projector unless frozen) and apply
    the freeze_* arguments.

    ``get_peft_model`` freezes every base parameter except the LoRA weights and
    ``modules_to_save``; ``freeze_merger`` leaves the projector out of
    ``modules_to_save``, ``freeze_visual=False`` adds LoRA to the ViT blocks
    (``_lora_target_modules``), and ``freeze_requested_modules`` freezes any
    LoRA weights placed in frozen modules.
    """
    modules_to_save = (
        None
        if training_args.freeze_merger
        else _projector_modules_to_save(model)
    )
    logger.info("[lora] modules_to_save (full projector) = %s", modules_to_save)
    target_modules = _lora_target_modules(training_args)
    logger.info("[lora] target_modules = %s", target_modules)
    lora_config = LoraConfig(
        r=training_args.lora_r,
        lora_alpha=training_args.lora_alpha,
        lora_dropout=training_args.lora_dropout,
        bias="none",
        task_type=TaskType.CAUSAL_LM,
        target_modules=target_modules,
        modules_to_save=modules_to_save,
    )
    model = get_peft_model(model, lora_config)

    freeze_requested_modules(model, training_args)
    _assert_trainability_matches_request(model, training_args)
    if training_args.gradient_checkpointing and hasattr(model, "enable_input_require_grads"):
        model.enable_input_require_grads()
    return model


def _pixel_values_dtype(model_args: SFTModelArguments,
                        training_args: SFTTrainingArguments) -> torch.dtype:
    """Dtype the collator casts ``pixel_values_videos`` to: the training
    precision (``--bf16`` / ``--fp16``, which DeepSpeed also applies to the
    weights), otherwise ``--torch_dtype``."""
    if training_args.bf16:
        return torch.bfloat16
    if training_args.fp16:
        return torch.float16
    return DTYPE_MAP[model_args.torch_dtype]


def build_model_and_processor(model_args: SFTModelArguments):
    processor = AutoProcessor.from_pretrained(model_args.model_name_or_path)
    model = AutoModelForImageTextToText.from_pretrained(
        model_args.model_name_or_path,
        torch_dtype=DTYPE_MAP[model_args.torch_dtype],
        attn_implementation=model_args.attn_implementation,
        low_cpu_mem_usage=model_args.low_cpu_mem_usage,
    )
    if processor.tokenizer.pad_token is None:
        processor.tokenizer.pad_token = processor.tokenizer.eos_token
    return model, processor


def run(model_args: SFTModelArguments, data_args: SFTDataArguments, training_args: SFTTrainingArguments):
    logger.info("Training arguments: %s", training_args)
    logger.info("Model arguments: %s", model_args)
    logger.info("Data arguments: %s", data_args)

    set_seed(training_args.seed)

    # Resuming is not supported: always train from scratch into a fresh directory.
    output_dir = training_args.output_dir
    if os.path.isdir(output_dir) and get_last_checkpoint(output_dir):
        raise FileExistsError(
            f"{output_dir} already contains checkpoint-* directories. Resuming is not "
            "supported; use a new OUTPUT_DIR or remove the old checkpoints."
        )

    model, processor = build_model_and_processor(model_args)
    model = set_model_trainability(model, training_args)

    train_dataset = SFTDataset(
        combined_jsonl_path=data_args.combined_train_jsonl,
        data_dir_path=data_args.data_dir_path,
        processor=processor,
        onset_weight=data_args.onset_weight,
        boundary_ramp=data_args.boundary_ramp,
    )
    silent_token_ids = processor.tokenizer.encode(
        DEFAULT_SILENCE_TEXT, add_special_tokens=False
    )
    data_collator = SFTDataCollator(
        tokenizer=processor.tokenizer,
        silent_token_ids=silent_token_ids,
        silence_keep_prob=data_args.silence_keep_prob,
        defer_silence_keep_prob=data_args.defer_silence_keep_prob,
        first_silence_keep_prob=data_args.first_silence_keep_prob,
        pixel_values_dtype=_pixel_values_dtype(model_args, training_args),
    )
    logger.info(
        "[collator] silent_token=%r ids=%s silence_keep_prob=%.3f "
        "first_silence_keep_prob=%.3f defer_silence_keep_prob=%.3f",
        DEFAULT_SILENCE_TEXT,
        silent_token_ids,
        data_args.silence_keep_prob,
        data_args.first_silence_keep_prob,
        data_args.defer_silence_keep_prob,
    )
    logger.info(
        "[weighting] boundary_weighting=%s onset_weight=%.3f boundary_ramp=%s",
        data_args.onset_weight != 1.0,
        data_args.onset_weight,
        data_args.boundary_ramp,
    )

    trainer = WeightedTrainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        data_collator=data_collator,
        processing_class=processor,
    )

    trainer.train()

    # Saves the adapter, the projector weights and the processor.
    trainer.save_model(os.path.join(output_dir, "final"))


def main():
    parser = HfArgumentParser((SFTModelArguments, SFTDataArguments, SFTTrainingArguments))
    model_args, data_args, training_args = parser.parse_args_into_dataclasses()
    run(model_args, data_args, training_args)


if __name__ == "__main__":
    main()
