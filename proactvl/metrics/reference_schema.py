"""Identifiers shared by the metric input files, the judge outputs, and
``eval/summarize_metrics.py``."""
from __future__ import annotations

# Sub-score names of the LiveU / FinalQ judge replies (``llm_score``).
LIVEU_KEYS = ("Time", "Rate", "TextU")
FINALQ_KEYS = ("Fidelity", "Continuity", "Substance")


def make_video_event_id(
    video_id: str,
    begin: int | float,
    end: int | float,
    dataset_name: str,
    idx: int,
) -> str:
    """Return the stable key shared by predictions, labels, and judge outputs."""
    return f"{video_id}_{begin}_{end}_{dataset_name}_{idx}"
