"""Opt-in prompt logging / dumping for debugging, shared by SFT and eval.

Lets you inspect the exact chat-template-rendered prompts the SFT dataset
(``sft/dataset.py``) and the evaluator (``proactvl/eval/streaming_inference.py``) build.

Env vars
--------
PROACTVL_LOG_PROMPTS=N
    Log the first N prompts (per process) via ``logger.info``. When unset,
    the caller's ``default_log_count`` applies.
PROACTVL_DUMP_ALL_PROMPTS=1
    Write every rendered prompt to a per-process JSONL file. Off by default.
PROACTVL_PROMPT_DUMP_DIR=/path/to/dir
    Where the JSONL goes. Falls back to ``$OUTPUT_DIR/prompt_dumps`` and
    finally to ``./prompt_dumps``.

The JSONL filename uses ``RANK`` / ``LOCAL_RANK`` if set (torchrun-style),
otherwise the PID, so parallel processes (SFT ranks, eval shards) write
separate files.
"""
from __future__ import annotations

import json
import logging
import os
from typing import Any, Optional

logger = logging.getLogger(__name__)


_log_counts: dict[tuple[str, str], int] = {}
_dump_handles: dict[str, Any] = {}
_dump_all = os.environ.get("PROACTVL_DUMP_ALL_PROMPTS", "0") == "1"
_dump_dir = os.environ.get("PROACTVL_PROMPT_DUMP_DIR", "")


def _resolve_rank() -> str:
    """torchrun > PID. PID fallback keeps eval shards (no RANK env) distinct."""
    return (
        os.environ.get("RANK")
        or os.environ.get("LOCAL_RANK")
        or f"pid{os.getpid()}"
    )


def _resolve_dump_dir() -> str:
    if _dump_dir:
        return _dump_dir
    return os.path.join(os.environ.get("OUTPUT_DIR", "."), "prompt_dumps")


def _get_handle(split: str) -> Any:
    h = _dump_handles.get(split)
    if h is not None:
        return h
    d = _resolve_dump_dir()
    os.makedirs(d, exist_ok=True)
    rank = _resolve_rank()
    path = os.path.join(d, f"prompts_{split}_rank{rank}.jsonl")
    h = open(path, "a", encoding="utf-8")
    _dump_handles[split] = h
    logger.info("[prompt dump] writing %s prompts to %s", split, path)
    return h


def maybe_log_prompt(
    text: str,
    *,
    source: str,
    split: str = "inference",
    ann: Optional[dict] = None,
    default_log_count: int = 0,
) -> None:
    """Log and/or dump a fully-assembled prompt.

    Parameters
    ----------
    text:
        The full chat-template-rendered prompt string (post
        ``apply_chat_template``, pre tokenization).
    source:
        Free-form tag, e.g. ``"qwen3_vl"`` (SFT) or ``"eval"``. Appears in the log
        banner and as ``renderer`` in the JSONL record.
    split:
        ``"train"`` / ``"val"`` for SFT; ``"inference"`` for eval.
        Used in the per-process JSONL filename and in each JSONL row.
    ann:
        Optional record dict. If present, ``metadata.dataset_name``,
        ``metadata.tag``, and top-level ``video_path`` / ``video_begin`` /
        ``video_end`` are copied into the JSONL row.
    default_log_count:
        Log cap when ``PROACTVL_LOG_PROMPTS`` is unset.
    """
    limit_env = os.environ.get("PROACTVL_LOG_PROMPTS")
    limit = int(limit_env) if limit_env is not None else default_log_count
    key = (split, source)
    n = _log_counts.get(key, 0)
    if n < limit:
        _log_counts[key] = n + 1
        banner = "=" * 30
        logger.info(
            "[prompt sample %d/%d | split=%s | %s]\n%s\n%s\n%s",
            n + 1, limit, split, source, banner, text, banner,
        )

    if _dump_all:
        h = _get_handle(split)
        md = (ann or {}).get("metadata", {}) or {}
        record = {
            "split": split,
            "renderer": source,
            "dataset_name": md.get("dataset_name"),
            "tag": md.get("tag"),
            "video_path": (ann or {}).get("video_path"),
            "video_begin": (ann or {}).get("video_begin"),
            "video_end": (ann or {}).get("video_end"),
            "prompt": text,
        }
        h.write(json.dumps(record, ensure_ascii=False) + "\n")
        h.flush()
