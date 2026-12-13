"""Resolve which peer-speech text is causally visible to an active turn.

A peer (co-host) line spoken during source second ``t`` is first visible in
the prompt of the active speaker's turn at ``t + CAUSAL_DELAY_SECONDS``.
Records declare in ``peer_timing.stored_time_basis`` whether the stored peer
timestamps are source seconds (``"source"``) or already shifted to the prompt
second (``"prompt_visible"``).
"""
from __future__ import annotations

from copy import deepcopy

CONTRACT = "active_speaker_peer_visibility"
CAUSAL_DELAY_SECONDS = 1
SOURCE = "source"
PROMPT_VISIBLE = "prompt_visible"

PROMPT_VISIBLE_TIMING = {
    "stored_time_basis": PROMPT_VISIBLE,
    "causal_delay_seconds": CAUSAL_DELAY_SECONDS,
}


class PeerTimingError(ValueError):
    pass


def is_named_peer_turn(turn: dict) -> bool:
    """True for a cocaster turn with nonblank text from a named speaker other
    than the user (user turns carry queries instead)."""
    return (
        turn.get("speaker") not in (None, "", "user")
        and bool((turn.get("text") or "").strip())
    )


def _named_peer_turns(record: dict) -> list[dict]:
    return [
        turn for turn in (record.get("cocaster_turns") or [])
        if is_named_peer_turn(turn)
    ]


def timing_metadata(record: dict) -> dict:
    """Validated ``peer_timing`` of a record; ``PROMPT_VISIBLE_TIMING`` when a
    record without named peer turns declares none."""
    declared = record.get("peer_timing")
    peers = _named_peer_turns(record)
    if declared is None:
        if peers:
            raise PeerTimingError(
                "record has named cocaster_turns but no peer_timing metadata"
            )
        return PROMPT_VISIBLE_TIMING
    if not isinstance(declared, dict):
        raise PeerTimingError("peer_timing must be an object")
    basis = declared.get("stored_time_basis")
    if basis not in {SOURCE, PROMPT_VISIBLE}:
        raise PeerTimingError(f"unsupported peer timing basis {basis!r}")
    if declared.get("causal_delay_seconds") != CAUSAL_DELAY_SECONDS:
        raise PeerTimingError("peer_timing must declare causal_delay_seconds=1")
    return declared


def visible_peer_turns(record: dict, active_second: int) -> list[dict]:
    """Copies of the named peer turns visible in the prompt of
    ``assistant(active_second)``, annotated with ``peer_source_second``,
    ``peer_visible_second`` and ``peer_time_basis``."""
    timing = timing_metadata(record)
    basis = timing["stored_time_basis"]
    stored_second = (
        active_second - CAUSAL_DELAY_SECONDS
        if basis == SOURCE
        else active_second
    )
    if stored_second < int(record.get("video_begin", 0)) and basis == SOURCE:
        return []

    visible: list[dict] = []
    for turn in _named_peer_turns(record):
        try:
            start = float(turn["start"])
            end = float(turn["end"])
        except (KeyError, TypeError, ValueError):
            continue
        if not start <= stored_second < end:
            continue
        item = deepcopy(turn)
        item["peer_source_second"] = (
            stored_second if basis == SOURCE else stored_second - CAUSAL_DELAY_SECONDS
        )
        item["peer_visible_second"] = active_second
        item["peer_time_basis"] = basis
        visible.append(item)
    return visible
