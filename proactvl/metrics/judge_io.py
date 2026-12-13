"""Input / output helpers shared by the judge scripts ``llm_score`` and
``mm_trajq_score``.

Both read the two files written by ``proactvl.metrics.adapt_predictions``
(``pred_reference.jsonl`` and ``label_reference.jsonl``), key every clip by
``reference_schema.make_video_event_id``, and append their averages to
``<output_dir>/log.txt``.
"""
from __future__ import annotations

import json
import os

from proactvl.metrics.reference_schema import make_video_event_id


def _read_jsonl(path: str) -> list[dict]:
    with open(path, encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def load_reference_pairs(prediction_jsonl: str,
                         label_jsonl: str) -> tuple[dict[str, dict], dict[str, dict]]:
    """``(pred_rows, label_rows)``, each keyed by video event id; ``pred_rows``
    keeps the order of ``prediction_jsonl``. Raises when the two files
    describe different clips."""
    pred_rows = {}
    for row in _read_jsonl(prediction_jsonl):
        key = make_video_event_id(row["video_id"], row["begin"], row["end"],
                                  row["dataset_name"], row["idx"])
        pred_rows[key] = row
    label_rows = {}
    for row in _read_jsonl(label_jsonl):
        key = make_video_event_id(os.path.basename(row["video_path"]),
                                  row["video_begin"], row["video_end"],
                                  row["dataset_name"], row["idx"])
        label_rows[key] = row
    if set(pred_rows) != set(label_rows):
        raise ValueError(
            f"{prediction_jsonl} and {label_jsonl} describe different "
            "clips; regenerate both with proactvl.metrics.adapt_predictions"
        )
    return pred_rows, label_rows


def speaker_lines(label_row: dict):
    """Yield ``(is_active, annotation, text)`` for every annotation of a label
    row that has nonblank ``text`` and is not a user query. ``is_active`` marks
    the evaluated speaker (``active_speaker.name``); the others are co-hosts."""
    active = ((label_row.get("active_speaker") or {}).get("name") or "ASSISTANT")
    for annotation in label_row.get("annotations", []) or []:
        speaker = annotation.get("speaker", "")
        if speaker == "user":
            continue
        text = (annotation.get("text") or "").strip()
        if text:
            yield speaker == active, annotation, text


def append_log(log_path: str, line: str) -> None:
    """Print ``line`` and append it to ``log_path``."""
    print(line)
    with open(log_path, "a", encoding="utf-8") as fh:
        fh.write(line + "\n")
