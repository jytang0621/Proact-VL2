from dataclasses import dataclass, field
from typing import List, Optional

from transformers import TrainingArguments


@dataclass
class SFTTrainingArguments(TrainingArguments):
    # The DeepSpeed config (sft/configs/deepspeed_zero2.json) defines the optimizer
    # and LR scheduler, so `optim` and `lr_scheduler_type` have no effect; the
    # learning_rate, warmup_ratio and weight_decay reach it through its "auto" fields.
    learning_rate: float = field(default=1e-4, metadata={"help": "Peak learning rate."})
    num_train_epochs: float = field(default=2.0, metadata={"help": "Training epochs."})
    warmup_ratio: float = field(default=0.05, metadata={"help": "Fraction of steps used for linear warmup."})
    neftune_noise_alpha: Optional[float] = field(default=5.0, metadata={"help": "NEFTune noise alpha."})
    bf16: bool = field(default=True, metadata={"help": "Train in bfloat16."})
    lora_r: int = field(default=64, metadata={"help": "LoRA rank."})
    lora_alpha: int = field(default=128, metadata={"help": "LoRA alpha."})
    lora_dropout: float = field(default=0.05, metadata={"help": "LoRA dropout."})
    lora_target_modules: List[str] = field(
        default_factory=lambda: [
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        ],
        metadata={"help": "Modules that receive LoRA adapters."},
    )
    freeze_visual: bool = field(
        default=True,
        metadata={"help": "Freeze the vision encoder (ViT). With False, its blocks get LoRA adapters "
                          "(attn.qkv, attn.proj, mlp.linear_fc1/2) in addition to lora_target_modules. "
                          "The projector is controlled by freeze_merger."},
    )
    freeze_merger: bool = field(
        default=False,
        metadata={"help": "Freeze the vision-language projector. By default it is trained in full."},
    )


@dataclass
class SFTModelArguments:
    model_name_or_path: Optional[str] = field(
        default="Qwen/Qwen3-VL-4B-Instruct",
        metadata={"help": "Base model path or Hugging Face id."},
    )
    attn_implementation: str = field(
        default="flash_attention_2",
        metadata={"help": "Attention implementation passed to from_pretrained (e.g. flash_attention_2, sdpa)."},
    )
    low_cpu_mem_usage: bool = field(
        default=True,
        metadata={"help": "Load the model with low CPU memory usage."},
    )
    torch_dtype: str = field(
        default="bfloat16",
        metadata={"help": "Model dtype: bfloat16, float16 or float32."},
    )


@dataclass
class SFTDataArguments:
    combined_train_jsonl: str = field(
        default="",
        metadata={"help": "Training JSONL written by `python -m data_pipeline.sft`."},
    )
    data_dir_path: str = field(
        default="",
        metadata={"help": "Root directory that relative video paths in the JSONL are resolved against."},
    )
    silence_keep_prob: float = field(
        default=0.12,
        metadata={
            "help": (
                "Probability of keeping an idle [SILENT] target in the loss; the "
                "[SILENT] tokens of dropped occurrences are masked out (the "
                "following <|im_end|> stays supervised), resampled every batch."
            )
        },
    )
    first_silence_keep_prob: float = field(
        default=1.0,
        metadata={
            "help": (
                "Keep probability for the first [SILENT] after the model was speaking "
                "(the decision to stop). Takes precedence over the other keep probabilities."
            )
        },
    )
    defer_silence_keep_prob: float = field(
        default=0.35,
        metadata={
            "help": (
                "Keep probability for [SILENT] targets at seconds where a co-speaker is "
                "talking (yielding the turn)."
            )
        },
    )
    onset_weight: float = field(
        default=1.5,
        metadata={
            "help": (
                "Loss weight for tokens of the first speaking second after silence "
                "(the decision to speak); 1.0 disables it."
            )
        },
    )
    boundary_ramp: List[float] = field(
        default_factory=lambda: [1.0, 0.6, 0.3],
        metadata={
            "help": (
                "Spreads the onset bonus forward over the following speaking seconds: "
                "second d after the onset gets weight 1 + (onset_weight - 1) * boundary_ramp[d]."
            )
        },
    )
