#!/usr/bin/env python3
"""Compute overlap metrics only (Recall / Precision / F1).

Input JSONL records (``--out-pred`` of ``proactvl.metrics.adapt_predictions``)
must have:
    video_id, begin, end, idx, tag, dataset_name, pred (dict), label (dict)

Recall/Precision/F1 are pooled (micro) over 1-second steps across all episodes,
overall and per tag. Episodes without reference speech are excluded.
"""

import argparse
import json
import os
from collections import defaultdict


_FIELDS = ("video_id", "dataset_name", "begin", "end", "idx", "tag", "pred", "label")


def load_data(input_file):
    print(f"Step 1/2: Reading data: {input_file}")
    results = []
    with open(input_file, "r", encoding="utf-8") as f:
        for line_num, line in enumerate(f, 1):
            if not line.strip():
                continue
            try:
                item = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{input_file}:{line_num}: invalid JSON ({exc.msg})") from exc
            if not item.get("video_id"):
                continue
            results.append({key: item.get(key) for key in _FIELDS})
    print(f"  Read {len(results)} records")
    return results


def get_speaking_seconds_from_content(content):
    """Speaking seconds (set[int]) from a ``{second: text}`` pred/label dict."""
    speaking_seconds = set()
    for key in (content or {}).keys():
        try:
            speaking_seconds.add(int(key))
        except (TypeError, ValueError):
            continue
    return speaking_seconds


def calculate_overlap_single(sample):
    pred_seconds = get_speaking_seconds_from_content(sample.get("pred"))
    label_seconds = get_speaking_seconds_from_content(sample.get("label"))
    if not label_seconds:
        return None
    tp = len(pred_seconds & label_seconds)
    precision, recall, f1 = prf(tp, len(pred_seconds), len(label_seconds))
    return {
        "video_id": sample.get("video_id"),
        "tag": sample.get("tag"),
        "begin": sample.get("begin"),
        "end": sample.get("end"),
        "idx": sample.get("idx"),
        "recall": recall,
        "precision": precision,
        "f1": f1,
        "tp": tp,
        "predict_count": len(pred_seconds),
        "label_count": len(label_seconds),
    }


def prf(tp, predict_count, label_count):
    """(precision, recall, F1) from true positives and the predicted / reference
    positive counts; each is 0.0 when its denominator is 0.

    The single P/R/F1 implementation, also used by ``proactvl.eval.run_eval_shard``
    and ``eval/summarize_metrics.py``.
    """
    precision = tp / predict_count if predict_count else 0.0
    recall = tp / label_count if label_count else 0.0
    f1 = (2 * precision * recall / (precision + recall)
          if precision + recall > 0 else 0.0)
    return precision, recall, f1


def _new_counts():
    return {"sample_count": 0, "tp": 0, "predict_count": 0, "label_count": 0}


def _add(counts, metric):
    counts["sample_count"] += 1
    counts["tp"] += metric["tp"]
    counts["predict_count"] += metric["predict_count"]
    counts["label_count"] += metric["label_count"]


def _micro(counts):
    precision, recall, f1 = prf(counts["tp"], counts["predict_count"], counts["label_count"])
    return {**counts, "recall": recall, "precision": precision, "f1": f1}


def evaluate_f1(data_list):
    print("\nStep 2/2: Computing overlap metrics (Recall/Precision/F1)")
    all_metrics = []
    by_tag = defaultdict(_new_counts)
    overall = _new_counts()
    for sample in data_list:
        metric = calculate_overlap_single(sample)
        if not metric:
            continue
        all_metrics.append(metric)
        _add(by_tag[metric["tag"]], metric)
        _add(overall, metric)
    print(f"  Computed metrics for {len(all_metrics)} samples")
    return all_metrics, by_tag, overall


def main():
    parser = argparse.ArgumentParser(
        description="Compute overlap metrics only (Recall/Precision/F1)"
    )
    parser.add_argument("input", help="pred_reference.jsonl from adapt_predictions (--out-pred)")
    parser.add_argument("--output", required=True, help="Output result JSON file")
    parser.add_argument("--verbose", action="store_true", help="Save per-sample overlap details")
    args = parser.parse_args()

    data_list = load_data(args.input)
    all_metrics, by_tag, overall = evaluate_f1(data_list)

    result = {
        "overall": _micro(overall),
        "by_tag": {tag: _micro(by_tag[tag]) for tag in sorted(by_tag, key=str)},
        "details": {"overlap": all_metrics if args.verbose else []},
    }

    out_dir = os.path.dirname(args.output)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    print(f"  Results saved to: {args.output}")


if __name__ == "__main__":
    main()
