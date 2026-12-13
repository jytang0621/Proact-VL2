"""Per-shard worker for the parallel streaming evaluation.

One process per GPU, started by ``eval/scripts/run_eval_parallel.sh``. Reads a
shard JSONL written by ``data_pipeline.eval.prepare_eval_shards``, runs
per-second causal inference on every record, and writes
``streaming_eval.shard<g>.json`` (``config`` / ``aggregate`` / ``records``).
The file is rewritten after each finished record; an existing file is
overwritten.

The launcher redirects stdout/stderr to ``_shard_logs/shard<g>.log``, so the
output directory holds:

    streaming_eval.shard{0..N-1}.json
    _shard_logs/shard{0..N-1}.log

The inference backend is chosen with ``PROACTVL_EVAL_BACKEND`` (``sglang``,
the default, or ``hf``). The argument defaults are the same as
``run_eval_parallel.sh``: the paper's greedy decoding (64 new tokens,
repetition penalty 1.05). The SGLang backend loads full model
weights, so pass a merged checkpoint (see ``sft/scripts/merge_lora.py``)
rather than a LoRA adapter.
"""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

from proactvl.eval.peer_timing import visible_peer_turns
from proactvl.eval.streaming_inference import (
    batched_sglang_record_inference,
    eval_frame_cache_spec,
    get_validated_eval_frame_cache_reader,
    load_model,
    per_record_inference,
    resolve_model_sources,
)
from proactvl.metrics.f1_only import prf
from proactvl.utils.silence import is_silent_text


def _gt_spans_at(turns: list[dict], second: int):
    """Yield ``(speaker, ground_truth)`` for each reference turn covering ``second``."""
    for turn in turns:
        if int(float(turn["start"])) <= second < int(float(turn["end"])):
            yield turn["speaker"], turn["ground_truth"]


def _render(spans, force_prefix: bool) -> str:
    """Join non-silent span texts, as ``[speaker]: text`` when ``force_prefix``."""
    parts = []
    for spk, txt in spans:
        if not txt or is_silent_text(txt):
            continue
        parts.append(f"[{spk}]: {txt}" if (force_prefix and spk) else txt)
    return " ".join(parts)


def _render_cocaster_for_second(record: dict, second: int) -> str:
    """Render prompt-visible peers plus user queries injected at this second."""
    spans = [
        (turn.get("speaker"), turn.get("text"))
        for turn in visible_peer_turns(record, second)
    ]
    for turn in record["cocaster_turns"]:
        query = turn["query"].strip()
        if (turn["speaker"] == "user" and query
                and int(float(turn["start"])) == second):
            spans.append(("user", f"<query>{query}</query>"))
    return _render(spans, True)


def _second_metrics(tp: int, fp: int, fn: int, tn: int,
                    n_seconds: int, n_correct: int) -> dict:
    """1-s step counts plus silent accuracy and P/R/F1, rounded to 4 places."""
    precision, recall, f1 = prf(tp, tp + fp, tp + fn)
    silent_acc = n_correct / n_seconds if n_seconds else 0.0
    return {
        "n_seconds": n_seconds,
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
        "silent_acc": round(silent_acc, 4),
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
    }


def _record_metrics(per_second: list[dict], elapsed_s: float) -> dict:
    """Per-record 1-s confusion counts of speaking (active) vs silent steps."""
    tp = fp = fn = tn = 0
    for row in per_second:
        gt_active, pred_active = row["gt_active"], row["pred_active"]
        if gt_active and pred_active:
            tp += 1
        elif pred_active:
            fp += 1
        elif gt_active:
            fn += 1
        else:
            tn += 1
    metrics = _second_metrics(tp, fp, fn, tn, len(per_second), tp + tn)
    metrics["elapsed_s"] = round(elapsed_s, 2)
    return metrics


def _build_record_output(record: dict, preds: list[dict], elapsed_s: float,
                         sample_index: int) -> tuple[dict, dict]:
    """Return the shard-JSON record (with its ``per_second`` table) and its metrics.

    Each ``per_second`` row holds the reference text (``gt``), the peer speech
    and user queries in the prompt at that second (``cocaster``), and the
    prediction (``pred``); silent steps are ``[SILENT]``.
    """
    begin = int(record["video_begin"])
    end = int(record["video_end"])
    gt_turns = record["turns"]
    pred_by_sec = {prediction["second"]: prediction for prediction in preds}
    gt_speakers = {turn["speaker"] for turn in gt_turns if turn["speaker"]}
    gt_force_prefix = len(gt_speakers) > 1

    per_second = []
    for second in range(begin, end):
        gt_text = _render(_gt_spans_at(gt_turns, second), gt_force_prefix)
        co_text = _render_cocaster_for_second(record, second)
        prediction = pred_by_sec.get(
            second, {"active": False, "text": "[SILENT]"}
        )
        pred_text = prediction.get("text", "") or ""
        per_second.append({
            "second": second,
            "gt_active": bool(gt_text),
            "gt": gt_text if gt_text else "[SILENT]",
            "cocaster": co_text,
            "pred_active": bool(prediction.get("active")),
            "pred": pred_text if pred_text else "[SILENT]",
        })

    metrics = _record_metrics(per_second, elapsed_s)
    output = {
        "dataset_name": record["source"],
        "tag": record["tag"],
        "persona": record.get("persona", ""),
        "video_path": record.get("video_path"),
        "video_begin": begin,
        "video_end": end,
        "system_prompt": record.get("system_prompt", ""),
        "history": record.get("history", "") or "",
        "query": record.get("query", "") or "",
        "metrics": metrics,
        "per_second": per_second,
        "sample_index": sample_index,
    }
    return output, metrics


def _aggregate(records: list[dict]) -> dict:
    """Pool 1-s counts over records. P/R/F1 use only records with reference
    speech (paper App. B.3); silent_acc uses every second."""
    tp = fp = fn = tn = 0
    n_seconds = n_correct = 0
    for record in records:
        m = record["metrics"]
        n_seconds += m["n_seconds"]
        n_correct += m["tp"] + m["tn"]
        if m["tp"] + m["fn"] > 0:
            tp += m["tp"]
            fp += m["fp"]
            fn += m["fn"]
            tn += m["tn"]
    return _second_metrics(tp, fp, fn, tn, n_seconds, n_correct)


def _write_shard_json(out_path: Path, config_block: dict,
                       records: list) -> None:
    """Atomically write ``{config, aggregate, records}`` to ``out_path``.

    Called once after the model loads (with no records) and again after each
    finished record, so the file shows the progress of a running shard.
    """
    obj = {
        "config": config_block,
        "aggregate": _aggregate(records),
        "records": records,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_suffix(out_path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as fh:
        json.dump(obj, fh, ensure_ascii=False, indent=2)
    tmp.replace(out_path)


def _print_header(selection: dict, shard_indices: list[int],
                  base_model: str, ckpt: str) -> None:
    """Print the input JSONL, its per-(dataset, tag) record counts, this
    shard's global record indices, and the model paths."""
    print(f"[eval_shard] reading {selection['jsonl']}")
    domain_counts = selection["domain_counts"]
    print(f"[eval_shard] {selection['total_records']} records covering "
          f"{len(domain_counts)} unique (dataset, tag) domains")
    for ds, tag, cnt in domain_counts:
        print(f"  {ds:>22} | {tag:<21}  x{cnt}")
    print(f"[eval_shard] shard indices: {shard_indices}")
    print(f"[eval_shard] base={base_model}")
    print(f"[eval_shard] ckpt={ckpt}")


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base-model", required=True,
                   help="Base model that a LoRA --ckpt is applied to "
                        "(unused for a merged checkpoint).")
    p.add_argument("--ckpt", required=True,
                   help="LoRA adapter or merged full-model directory.")
    p.add_argument("--shard-jsonl", required=True,
                   help="This shard's records, written by "
                        "data_pipeline.eval.prepare_eval_shards.")
    p.add_argument("--shard-json-out", required=True,
                   help="Output streaming_eval.shard<g>.json (overwritten).")
    p.add_argument("--selection-summary-json", required=True,
                   help="Selection summary written by prepare_eval_shards "
                        "(printed as the log header).")
    p.add_argument("--config-json", required=True,
                   help="Config block written by prepare_eval_shards; the "
                        "runtime settings are added before it is saved.")
    p.add_argument("--max-new-tokens", type=int, default=64)
    p.add_argument("--repetition-penalty", type=float, default=1.05)
    p.add_argument("--inject-history", type=int, default=1, choices=[0, 1],
                   help="Prepend the record's history text to the first "
                        "user turn.")
    p.add_argument("--do-sample", type=int, default=0, choices=[0, 1])
    p.add_argument("--temperature", type=float, default=1.0)
    p.add_argument("--top-k", type=int, default=0)
    p.add_argument("--record-concurrency", type=int, default=4,
                   help="Maximum records decoded together in one SGLang "
                        "batch (SGLang backend only).")
    p.add_argument("--dtype", default="bf16",
                   choices=["bf16", "fp16", "fp32"],
                   help="Model dtype (HF backend only).")
    args = p.parse_args()
    if args.record_concurrency < 1:
        p.error("--record-concurrency must be positive")

    try:
        model_src, lora_dir = resolve_model_sources(args.base_model, args.ckpt)
    except ValueError as exc:
        p.error(str(exc))

    selection = json.loads(Path(args.selection_summary_json).read_text())
    config_block = json.loads(Path(args.config_json).read_text())
    backend = os.environ.get("PROACTVL_EVAL_BACKEND", "sglang").lower()
    config_block.update({
        "eval_backend": backend,
        "record_concurrency": args.record_concurrency,
        "inject_history": args.inject_history,
        "do_sample": args.do_sample,
        "temperature": args.temperature,
        "top_k": args.top_k,
        "dtype": args.dtype,
        "sampling_seed_scheme": "sha256(base_seed|sample_index|second)",
    })

    shard_records = []
    with open(args.shard_jsonl) as fh:
        for line in fh:
            if line.strip():
                shard_records.append(json.loads(line))

    # prepare_eval_shards names records test_<index in the input JSONL>.
    global_indices = [
        int(rec["question_id"].rsplit("_", 1)[-1]) for rec in shard_records
    ]

    _print_header(selection, global_indices, args.base_model, args.ckpt)

    if backend == "sglang":
        if lora_dir is not None:
            p.error(
                f"--ckpt {args.ckpt} is a LoRA adapter, but the sglang backend "
                "only loads full model weights. Merge it first with "
                "sft/scripts/merge_lora.py, or use PROACTVL_EVAL_BACKEND=hf."
            )
        from transformers import AutoProcessor
        from proactvl.infer.sglang_video_client import get_client

        processor = AutoProcessor.from_pretrained(model_src)
        model = None
        print(f"[eval_shard] sglang backend: offline Engine from {model_src}")
        frame_cache_reader = get_validated_eval_frame_cache_reader(processor)
        if frame_cache_reader is not None:
            frame_cache_spec = eval_frame_cache_spec(processor)
            config_block.update({
                "frame_cache_manifest": str(frame_cache_reader.manifest_path),
                "video_preprocessing": frame_cache_spec,
                "video_input_mode": "predecoded_frame_cache",
            })
            print(
                "[eval_shard] frame cache: "
                f"{frame_cache_reader.manifest_path} spec={frame_cache_spec}"
            )
        else:
            config_block["video_input_mode"] = "qwen_vl_utils_mp4"
        get_client(model_path=model_src)
    elif backend == "hf":
        if args.record_concurrency != 1:
            print("[eval_shard] HF backend decodes one record at a time "
                  "(--record-concurrency applies to sglang only)")
        model, processor = load_model(model_src, lora_dir, args.dtype)
    else:
        p.error(f"unsupported PROACTVL_EVAL_BACKEND={backend!r}")

    print()

    out_path = Path(args.shard_json_out)
    outputs_by_position: dict[int, dict] = {}
    out_records: list[dict] = []
    _write_shard_json(out_path, config_block, out_records)

    n_records = len(shard_records)
    indexed_records: list[tuple[int, int, dict]] = []
    for position, rec in enumerate(shard_records):
        global_idx = global_indices[position]
        video_name = rec["video_path"].split("/")[-1]
        print(
            f"[eval_shard] [{position + 1}/{n_records}] "
            f"(global idx={global_idx}) {rec['source']} | {rec['tag']} | "
            f"{video_name} [{int(rec['video_begin'])}, {int(rec['video_end'])})",
            flush=True,  # run_eval_parallel.sh waits for this line in the log
        )
        indexed_records.append((position, global_idx, rec))

    def persist_record(position, sample_index, record, predictions, elapsed):
        nonlocal out_records
        output, metrics = _build_record_output(
            record, predictions, elapsed, sample_index
        )
        outputs_by_position[position] = output
        out_records = [
            outputs_by_position[pos] for pos in sorted(outputs_by_position)
        ]
        _write_shard_json(out_path, config_block, out_records)
        n_seconds = int(record["video_end"]) - int(record["video_begin"])
        print(
            f"  [global idx={sample_index}] "
            f"silent_acc={metrics['silent_acc']:.3f} "
            f"P={metrics['precision']:.3f} R={metrics['recall']:.3f} "
            f"F1={metrics['f1']:.3f} ({elapsed:.1f}s, n={n_seconds})"
        )
        print()

    base_seed = int(config_block.get("seed", 0))
    if backend == "sglang":
        completed_records = batched_sglang_record_inference(
            processor,
            indexed_records,
            max_concurrent_records=args.record_concurrency,
            max_new_tokens=args.max_new_tokens,
            repetition_penalty=args.repetition_penalty,
            inject_history=bool(args.inject_history),
            do_sample=bool(args.do_sample),
            temperature=args.temperature,
            top_k=args.top_k,
            base_seed=base_seed,
        )
        for completed in completed_records:
            persist_record(
                completed.position,
                completed.sample_index,
                completed.record,
                completed.predictions,
                completed.elapsed_s,
            )
    else:
        for position, global_idx, rec in indexed_records:
            started_at = time.time()
            predictions = per_record_inference(
                model,
                processor,
                rec,
                max_new_tokens=args.max_new_tokens,
                repetition_penalty=args.repetition_penalty,
                inject_history=bool(args.inject_history),
                do_sample=bool(args.do_sample),
                temperature=args.temperature,
                top_k=args.top_k,
                sample_index=global_idx,
                base_seed=base_seed,
            )
            persist_record(
                position,
                global_idx,
                rec,
                predictions,
                time.time() - started_at,
            )

    aggregate = _aggregate(out_records)
    print(f"[eval_shard] wrote {out_path}")
    print(f"[eval_shard] AGGREGATE n={aggregate['n_seconds']} "
          f"silent_acc={aggregate['silent_acc']:.3f} "
          f"P={aggregate['precision']:.3f} R={aggregate['recall']:.3f} "
          f"F1={aggregate['f1']:.3f}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
