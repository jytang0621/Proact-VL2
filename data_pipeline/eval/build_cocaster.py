"""Per-second ground-truth and co-caster helpers used by ``build_sft_eval``.

  * ``slice_gt_turns`` spreads each utterance-level ground-truth turn over
    its seconds, at most ``max_words`` words per second.
  * ``build_cocaster_turns`` returns the other speakers' utterances in the
    window, spread over seconds by word midpoint
    (``common.text.slice_utterance_per_second``, as for the RL partner text).
  * ``repair_boundary_history`` adds to ``history`` the words a co-caster
    spoke before the window of an utterance that continues into it.
"""
from __future__ import annotations

import math

from data_pipeline.common.text import (
    AWPS_CAP,
    WORD_RE,
    slice_utterance_per_second,
    strip_prosody,
)
from data_pipeline.rl.episode_adapter import truncate_history
from proactvl.utils.silence import is_silent_text


class AWPSCapacityError(ValueError):
    """Raised when a ground-truth span cannot satisfy the configured word cap."""


def clean_text(t: str) -> str:
    """Remove ``<|...|>`` prosody tags and strip (inner whitespace is kept)."""
    return strip_prosody(t, collapse_spaces=False)


def is_silent(t: str) -> bool:
    """Whether the prosody-stripped text is a silence marker or blank."""
    return is_silent_text(clean_text(t))


def speaker_utterances(record):
    """Return ``{speaker: [(start, end, text), ...]}`` for one standard record.

    Annotations marked ``active: false``, blank or silent ones are skipped (as
    in the RL ``prepare`` stage and partner indices), duplicates (same speaker,
    integer start/end, and text) are kept once, and lists are sorted.
    """
    out: dict[str, list[tuple[float, float, str]]] = {}
    seen: set = set()
    for a in record.get("annotations") or []:
        if a.get("active", True) is False:
            continue
        spk = a.get("speaker")
        txt = clean_text(a.get("text") or "")
        if not spk or not txt or is_silent(txt):
            continue
        try:
            s = float(a["start"]); e = float(a["end"])
        except (KeyError, ValueError, TypeError):
            continue
        key = (spk, int(s), int(e), txt)
        if key in seen:
            continue
        seen.add(key)
        out.setdefault(spk, []).append((s, e, txt))
    for utterances in out.values():
        utterances.sort()
    return out


def _slice_gt_capped(start: float, end: float, text: str, max_words: int = AWPS_CAP):
    """Split ``text`` evenly over the seconds of ``[floor(start), ceil(end))`` by word.

    Returns ``[(second, chunk), ...]``; text without words stays whole at the
    first second. Raises ``AWPSCapacityError`` if the words cannot fit at
    ``max_words`` per second.
    """
    if max_words <= 0:
        raise ValueError(f"max_words must be positive, got {max_words}")
    if not text.strip():
        return []
    first = int(math.floor(start))
    last = max(first + 1, int(math.ceil(end)))
    seconds = list(range(first, last))
    matches = list(WORD_RE.finditer(text))
    canonical_words = len(matches)
    capacity = max_words * len(seconds)
    if canonical_words > capacity:
        raise AWPSCapacityError(
            f"{canonical_words} canonical words cannot fit in {len(seconds)} second(s) "
            f"at max_words={max_words}"
        )
    if not matches:
        return [(first, text.strip())]

    base, rem = divmod(canonical_words, len(seconds))
    out = []
    text_cursor = token_cursor = 0
    for idx, sec in enumerate(seconds):
        take = base + (1 if idx < rem else 0)
        if not take:
            continue
        token_cursor += take
        text_end = (
            matches[token_cursor].start()
            if token_cursor < canonical_words
            else len(text)
        )
        chunk = text[text_cursor:text_end].strip()
        if chunk:
            out.append((sec, chunk))
        text_cursor = text_end
    return out


def slice_gt_turns(turns, max_words: int = AWPS_CAP):
    """Return one-second turns from slicing every non-silent turn's ground truth.

    Each output turn keeps the source ``turn_id``, ``speaker``, and ``query``.
    Output is sorted by start, and a chunk identical to the previous second's
    chunk is dropped.
    """
    out = []
    for t in turns or []:
        txt = clean_text(t.get("ground_truth") or "")
        try:
            s = float(t.get("start")); e = float(t.get("end"))
        except (TypeError, ValueError):
            continue
        if not txt or is_silent(txt):
            continue
        spk = t.get("speaker")
        tid = t.get("turn_id")
        for sec, chunk in _slice_gt_capped(s, e, txt, max_words=max_words):
            if not chunk.strip():
                continue
            row = {"turn_id": tid, "ground_truth": chunk,
                   "start": sec, "end": sec + 1, "gt_span": [sec, sec + 1],
                   "speaker": spk}
            if t.get("query"):
                row["query"] = t["query"]
            out.append(row)
    out.sort(key=lambda t: t["start"])
    deduped = []
    for turn in out:
        if (deduped
                and int(turn["start"]) == int(deduped[-1]["start"]) + 1
                and turn["ground_truth"] == deduped[-1]["ground_truth"]):
            continue
        deduped.append(turn)
    return deduped


def build_cocaster_turns(rec, cohosts, spk_utts):
    """Return one-second co-host turns ``{start, end, speaker, text}`` inside the window.

    An utterance whose midpoint slicing would land on a second where the
    active speaker talks is spread evenly over the seconds of its span where
    the active speaker is silent (and dropped if there are none).
    """
    vb, ve = int(rec["video_begin"]), int(rec["video_end"])
    active_secs = {
        int(t["start"])
        for t in rec.get("turns", [])
        if not is_silent(t.get("ground_truth") or "")
    }
    coc = []
    for spk in cohosts:
        for s, e, txt in spk_utts[spk]:
            if e <= vb or s >= ve:
                continue
            sliced = [(sec, chunk) for sec, chunk in slice_utterance_per_second(s, e, txt)
                      if vb <= sec < ve and chunk.strip()]
            if any(sec in active_secs for sec, _ in sliced):
                allowed = [sec for sec in range(max(vb, int(math.floor(s))),
                                                min(ve, int(math.ceil(e))))
                           if sec not in active_secs]
                words = txt.split()
                if not allowed:
                    continue
                base, rem = divmod(len(words), len(allowed))
                sliced = []
                cursor = 0
                for idx, sec in enumerate(allowed):
                    take = base + (1 if idx < rem else 0)
                    if take:
                        sliced.append((sec, " ".join(words[cursor:cursor + take])))
                        cursor += take
            for sec, chunk in sliced:
                coc.append({"start": sec, "end": sec + 1, "speaker": spk, "text": chunk})
    coc.sort(key=lambda c: (c["start"], c["speaker"]))
    return coc


def repair_boundary_history(rec, cohosts, spk_utts):
    """Add the pre-window words of co-host utterances that cross ``video_begin`` to ``history``.

    A crossing utterance already in ``history`` in full is replaced by its
    pre-window words plus `` ...``; otherwise a ``[<speaker>]: <words> ...``
    line is appended (skipped when the words are already present). Updates
    ``rec["history"]`` and returns the number of utterances added.
    """
    vb, ve = int(rec["video_begin"]), int(rec["video_end"])
    history = str(rec.get("history") or "")
    patched = 0
    for spk in cohosts:
        for s, e, txt in spk_utts[spk]:
            if not (s < vb < e):
                continue
            sliced = slice_utterance_per_second(s, e, txt)
            before = [chunk for sec, chunk in sliced if sec < vb]
            after = [chunk for sec, chunk in sliced if vb <= sec < ve]
            if not before or not after:
                continue
            prefix = " ".join(before).strip()
            if not prefix or prefix in history:
                continue
            rendered = prefix.rstrip() + " ..."
            if txt in history:
                history = history.replace(txt, rendered, 1)
            else:
                line = f"[{spk}]: {rendered}"
                history = f"{history.rstrip()}\n{line}" if history.strip() else line
            patched += 1
    if patched:
        rec["history"] = truncate_history(history)
    return patched
