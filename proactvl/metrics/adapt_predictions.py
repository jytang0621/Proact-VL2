"""Convert streaming-eval shards to the metric input schema read by
``f1_only``, ``llm_score`` and ``mm_trajq_score``.

Input: ``streaming_eval.shard*.json`` from ``proactvl.eval.run_eval_shard``
(one shard file, or a directory whose shards are merged):
    {records: [{dataset_name, tag, video_path, video_begin, video_end,
                persona, history, sample_index, per_second: [
                  {second, gt_active, gt, cocaster, pred_active, pred}], ...}]}

The optional ``--eval-jsonl`` (the ``test_*.jsonl`` the shards were prepared
from) replaces the user queries parsed from the rendered ``cocaster`` text
with the source annotations; every shard record must match a source record,
and every source record must have a prediction (a crashed shard leaves a
partial JSON) unless ``--allow-missing`` is given.

Outputs two JSONL files, one row per clip:

  <out_pred>:   {video_id, begin, end, idx, tag, dataset_name,
                 pred:{sec_str:text}, label:{sec_str:text},
                 query_seconds:[...], persona, query}
                (``query_seconds`` lists the seconds with a user query.)

  <out_label>:  {video_path, video_begin, video_end, duration, dataset_name,
                 tag, idx, active_speaker:{name, persona},
                 annotations:[{start, speaker, text|query}], history}

``active_speaker.name`` is always "ASSISTANT" because shard records do not
carry the speaker name; the judges (``judge_io.speaker_lines``) treat
annotations with that speaker as the evaluated speaker's reference. Peer
annotations are moved back to their source second (``CAUSAL_DELAY_SECONDS``
before the second at which they appear in the prompt).

Usage:
  python -m proactvl.metrics.adapt_predictions \\
      --predictions /path/to/streaming_eval_<ts> \\
      --eval-jsonl  /path/to/test_in_domain.jsonl \\
      --out-pred    out/pred_reference.jsonl \\
      --out-label   out/label_reference.jsonl
"""

from __future__ import annotations

import argparse
import json
import os
import re
from pathlib import Path
from typing import Iterable

from proactvl.eval.peer_timing import CAUSAL_DELAY_SECONDS
from proactvl.utils.constants import ACTIVE_EOS_TOKEN
from proactvl.utils.silence import is_silent_text

ACTIVE_SPEAKER_NAME = "ASSISTANT"


def _strip_trailing(text: str) -> str:
    """Strip whitespace and one trailing ``ACTIVE_EOS_TOKEN`` (the suffix the
    model learns in SFT for unfinished sentences)."""
    if not text:
        return ""
    s = text.strip()
    if s.endswith(ACTIVE_EOS_TOKEN):
        return s[:-len(ACTIVE_EOS_TOKEN)].rstrip()
    return s


def shard_files(path: Path) -> list[Path]:
    """``[path]`` for one shard JSON, or the ``*shard*.json`` files of a directory."""
    if path.is_dir():
        files = sorted(path.glob("*shard*.json"))
        if not files:
            raise ValueError(f"Directory {path} has no shard*.json files")
        return files
    if path.suffix == ".json":
        return [path]
    raise ValueError(f"Expected a shard .json file or a directory: {path}")


def _build_pred_dict_from_per_second(per_second: list[dict]) -> dict[str, str]:
    """``{second: text}`` of the non-silent predicted steps."""
    out = {}
    for r in per_second or []:
        if not r.get("pred_active"):
            continue
        text = _strip_trailing(r.get("pred", ""))
        if is_silent_text(text):
            continue
        out[str(int(r["second"]))] = text
    return out


def _build_label_dict_from_per_second(per_second: list[dict]) -> dict[str, str]:
    """``{second: text}`` of the non-silent reference steps."""
    out = {}
    for r in per_second or []:
        if not r.get("gt_active"):
            continue
        text = (r.get("gt") or "").strip()
        if is_silent_text(text):
            continue
        out[str(int(r["second"]))] = text
    return out


_QUERY_WRAPPER_RE = re.compile(
    r"(?:^|\s)(?:\[user\]:\s*)?<query>(.*?)</query>(?=\s|$)"
)
_SPEAKER_PREFIX_RE = re.compile(r"(?:^|\s)\[([^\]]+)\]:\s*")


def _parse_rendered_cocaster(content: str | None) -> list[dict]:
    """Split one rendered ``cocaster`` cell into peer annotations
    (``[speaker]: text``) and user-query annotations (``<query>...</query>``,
    optionally prefixed with ``[user]:``). Text without a speaker prefix is
    attributed to "SPEAKER"."""
    content = (content or "").strip()
    if not content:
        return []

    annotations = [
        {"speaker": "user", "query": match.group(1)}
        for match in _QUERY_WRAPPER_RE.finditer(content)
        if match.group(1).strip()
    ]
    peer_text = _QUERY_WRAPPER_RE.sub(" ", content).strip()
    if not peer_text:
        return annotations

    prefixes = list(_SPEAKER_PREFIX_RE.finditer(peer_text))
    if not prefixes:
        annotations.insert(0, {"speaker": "SPEAKER", "text": peer_text})
        return annotations

    leading = peer_text[:prefixes[0].start()].strip()
    if leading:
        annotations.insert(0, {"speaker": "SPEAKER", "text": leading})
    peers = []
    for i, match in enumerate(prefixes):
        stop = prefixes[i + 1].start() if i + 1 < len(prefixes) else len(peer_text)
        text = peer_text[match.end():stop].strip()
        if text:
            peers.append({"speaker": match.group(1).strip() or "SPEAKER", "text": text})
    return peers + annotations


def _build_annotations_from_per_second(per_second: list[dict],
                                        active_speaker_name: str = ACTIVE_SPEAKER_NAME) -> list[dict]:
    """Rebuild reference, peer and user-query annotations from ``per_second`` rows."""
    anns = []
    for r in per_second or []:
        sec = int(r["second"])
        gt = (r.get("gt") or "").strip()
        if gt and not is_silent_text(gt):
            anns.append({"start": sec, "speaker": active_speaker_name, "text": gt})
        for annotation in _parse_rendered_cocaster(r.get("cocaster")):
            is_peer = annotation.get("speaker") != "user"
            start = sec - CAUSAL_DELAY_SECONDS if is_peer else sec
            anns.append({"start": start, **annotation})
    anns.sort(key=lambda x: x["start"])
    return anns


def _extract_query_seconds_from_per_second(per_second: list[dict], begin: int, end: int) -> list[int]:
    """Seconds in ``[begin, end)`` whose ``cocaster`` cell holds a user query."""
    out = set()
    for r in per_second or []:
        sec = int(r["second"])
        if sec < begin or sec >= end:
            continue
        if any(annotation.get("query")
               for annotation in _parse_rendered_cocaster(r.get("cocaster"))):
            out.add(sec)
    return sorted(out)


SegmentKey = tuple[str, int, int, str]


def _segment_key(video_path: str, begin, end, dataset_name: str) -> SegmentKey:
    return os.path.basename(video_path), int(begin), int(end), dataset_name


def _shard_segment_key(record: dict) -> SegmentKey:
    return _segment_key(record["video_path"], record["video_begin"],
                        record["video_end"], record["dataset_name"])


def _eval_segment_key(record: dict) -> SegmentKey:
    return _segment_key(record["video_path"], record["video_begin"],
                        record["video_end"], record["metadata"]["dataset_name"])


def _load_eval_records_by_segment(eval_jsonl: Path) -> dict[SegmentKey, dict]:
    records = {}
    with eval_jsonl.open("r", encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            record = json.loads(line)
            key = _eval_segment_key(record)
            if key in records:
                raise ValueError(f"Duplicate eval segment key: {key}")
            records[key] = record
    return records


def _query_annotations_from_eval(record: dict, begin: int, end: int) -> list[dict]:
    """User-query annotations of a source eval record that start in ``[begin, end)``."""
    queries = []
    for annotation in record["annotations"]:
        if annotation.get("speaker") != "user" and annotation.get("role") != "user":
            continue
        query = (annotation.get("query") or "").strip()
        if not query:
            continue
        try:
            sec = int(float(annotation["start"]))
        except (KeyError, TypeError, ValueError):
            continue
        if begin <= sec < end:
            queries.append({"start": sec, "speaker": "user", "query": query})
    return queries


def emit_from_shard_records(
    records: Iterable[dict],
    eval_by_segment: dict[SegmentKey, dict] | None = None,
) -> Iterable[tuple[dict, dict]]:
    """Yield one ``(pred_row, label_row)`` pair per shard record."""
    seen_segment_keys = set()
    for rec in records:
        segment_key = _shard_segment_key(rec)
        if segment_key in seen_segment_keys:
            raise ValueError(f"Duplicate input segment key: {segment_key}")
        seen_segment_keys.add(segment_key)

        begin = int(rec["video_begin"])
        end = int(rec["video_end"])
        video_path = rec["video_path"]
        video_id = os.path.basename(video_path)
        dataset_name = rec["dataset_name"]
        tag = rec["tag"]
        idx = int(rec["sample_index"])
        persona = rec["persona"]
        history = rec["history"]
        per_second = rec["per_second"]

        pred_dict = _build_pred_dict_from_per_second(per_second)
        label_dict = _build_label_dict_from_per_second(per_second)
        annotations = _build_annotations_from_per_second(
            per_second, active_speaker_name=ACTIVE_SPEAKER_NAME
        )
        query_seconds = _extract_query_seconds_from_per_second(per_second, begin, end)
        if eval_by_segment is not None:
            if segment_key not in eval_by_segment:
                raise ValueError(f"No eval source record for segment: {segment_key}")
            source_queries = _query_annotations_from_eval(
                eval_by_segment[segment_key], begin, end
            )
            source_query_set = {(a["start"], a["query"]) for a in source_queries}
            rendered_query_set = {
                (a["start"], a["query"]) for a in annotations if a.get("query")
            }
            extra_queries = rendered_query_set - source_query_set
            if extra_queries:
                raise ValueError(
                    f"Shard queries disagree with eval source for {segment_key}: "
                    f"unexpected {sorted(extra_queries)}"
                )
            annotations = [a for a in annotations if not a.get("query")]
            annotations.extend(source_queries)
            annotations.sort(key=lambda a: a["start"])
            query_seconds = sorted({a["start"] for a in source_queries})
        query_text = " ".join(
            a["query"] for a in annotations if a.get("query")).strip()

        pred_row = {
            "video_id": video_id,
            "begin": begin,
            "end": end,
            "idx": idx,
            "tag": tag,
            "dataset_name": dataset_name,
            "pred": pred_dict,
            "label": label_dict,
            "query_seconds": query_seconds,
            "persona": persona,
            "query": query_text,
        }
        label_row = {
            "video_path": video_path,
            "video_begin": begin,
            "video_end": end,
            "duration": end - begin,
            "dataset_name": dataset_name,
            "tag": tag,
            "idx": idx,
            "active_speaker": {"name": ACTIVE_SPEAKER_NAME, "persona": persona},
            "annotations": annotations,
            "history": history,
        }
        yield pred_row, label_row


def _load_shard_records(path: Path) -> list[dict]:
    """The ``records`` list of one shard JSON."""
    try:
        blob = json.loads(path.read_text())
    except json.JSONDecodeError as exc:
        raise ValueError(f"Failed to parse shard {path}: {exc}") from exc
    if not isinstance(blob, dict):
        raise ValueError(f"Shard {path} must contain a JSON object")
    records = blob.get("records")
    if not isinstance(records, list):
        raise ValueError(f"Shard {path} must contain a records list")
    return records


def _write_outputs_atomically(
    rows: list[tuple[dict, dict]], out_pred: Path, out_label: Path
) -> None:
    tmp_pred = out_pred.with_name(f".{out_pred.name}.tmp-{os.getpid()}")
    tmp_label = out_label.with_name(f".{out_label.name}.tmp-{os.getpid()}")
    try:
        with tmp_pred.open("w", encoding="utf-8") as f_pred, \
             tmp_label.open("w", encoding="utf-8") as f_label:
            for pred_row, label_row in rows:
                f_pred.write(json.dumps(pred_row, ensure_ascii=False) + "\n")
                f_label.write(json.dumps(label_row, ensure_ascii=False) + "\n")
        os.replace(tmp_pred, out_pred)
        os.replace(tmp_label, out_label)
    finally:
        tmp_pred.unlink(missing_ok=True)
        tmp_label.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                      formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--predictions", type=Path, required=True,
                        help="A streaming_eval.shard*.json file or a directory of shards.")
    parser.add_argument("--eval-jsonl", type=Path, default=None,
                        help="Source test_*.jsonl; its user-query annotations replace "
                             "the queries parsed from the shards. Every source record "
                             "must have a prediction unless --allow-missing is set.")
    parser.add_argument("--allow-missing", action="store_true",
                        help="With --eval-jsonl, score the clips that have predictions "
                             "even if some source records have none (e.g. a crashed "
                             "shard) instead of failing.")
    parser.add_argument("--out-pred", type=Path, required=True,
                        help="Metric-input predictions JSONL (input of f1_only, and "
                             "--prediction_jsonl of llm_score / mm_trajq_score).")
    parser.add_argument("--out-label", type=Path, required=True,
                        help="Metric-input labels JSONL (feeds llm_score / "
                             "mm_trajq_score --asr_jsonl).")
    args = parser.parse_args()

    files = shard_files(args.predictions)
    print(f"[adapt] reading {len(files)} shard file(s) from {args.predictions}")
    records = [record for path in files for record in _load_shard_records(path)]

    args.out_pred.parent.mkdir(parents=True, exist_ok=True)
    args.out_label.parent.mkdir(parents=True, exist_ok=True)

    eval_by_segment = (_load_eval_records_by_segment(args.eval_jsonl)
                       if args.eval_jsonl else None)
    rows = list(emit_from_shard_records(records, eval_by_segment))
    if not rows:
        raise ValueError("Adaptation produced no records")
    if eval_by_segment is not None:
        predicted = {_shard_segment_key(record) for record in records}
        missing = [key for key in eval_by_segment if key not in predicted]
        if missing:
            msg = (f"{len(missing)} of {len(eval_by_segment)} clips in "
                   f"{args.eval_jsonl} have no prediction in {args.predictions} "
                   f"(first: {missing[0]}); a worker probably crashed and left a "
                   "partial shard JSON (see _shard_logs/)")
            if not args.allow_missing:
                raise SystemExit(f"[adapt] ERROR: {msg}. Rerun the eval, or pass "
                                 "--allow-missing (ALLOW_MISSING=1 in "
                                 "compute_metrics.sh) to score the partial predictions.")
            print(f"[adapt] WARNING: {msg}; scoring the partial predictions "
                  "(--allow-missing)")
    _write_outputs_atomically(rows, args.out_pred, args.out_label)

    pred_rows = [pred_row for pred_row, _ in rows]
    query_segments = sum(bool(row.get("query_seconds")) for row in pred_rows)
    query_timestamps = sum(len(row.get("query_seconds") or []) for row in pred_rows)
    print(f"[adapt] wrote {len(rows)} segments")
    if eval_by_segment is not None:
        n_missing = len(eval_by_segment) - len(rows)
        print(f"[adapt] source matched={len(rows)} unused={n_missing}")
    print(f"[adapt] queries segments={query_segments} timestamps={query_timestamps}")
    print(f"[adapt]   pred  -> {args.out_pred}")
    print(f"[adapt]   label -> {args.out_label}")


if __name__ == "__main__":
    main()
