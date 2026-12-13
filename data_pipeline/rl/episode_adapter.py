"""Convert packed episodes into the RL episode schema written to ``train.jsonl``."""

import hashlib

HISTORY_MAX_CHARS = 4000
HISTORY_SPEAKER_LABEL = "ASSISTANT"


def truncate_history(text: str) -> str:
    """Keep only the last ``HISTORY_MAX_CHARS`` characters of a longer text,
    prefixed with ``... [truncated] ...``."""
    if len(text) > HISTORY_MAX_CHARS:
        return "... [truncated] ... " + text[-HISTORY_MAX_CHARS:]
    return text


def build_history_text(prior_texts):
    """Join prior utterances into one ``"[ASSISTANT]: ..."`` history string.

    The body is shortened with ``truncate_history``. Returns ``""`` when
    there is no nonblank text."""
    parts = [t.strip() for t in prior_texts if t and t.strip()]
    if not parts:
        return ""
    return f"[{HISTORY_SPEAKER_LABEL}]: {truncate_history(' '.join(parts))}"


def _stable_hash(s: str) -> str:
    return hashlib.sha1(s.encode("utf-8")).hexdigest()[:10]


def compact_number(value):
    """Return ``value`` as a float, or as an int when it is integral."""
    value = float(value)
    return int(value) if value.is_integer() else value


def to_rl_episode(episode: dict, query_idx: int) -> dict:
    """Return the RL-schema episode for a packed episode.

    ``question_id`` is ``<source>_<sha1(video_relpath:video_begin:video_end)[:10]>_<query_idx>``,
    where ``video_relpath`` is the annotation's path relative to the video root
    (``video_path`` if absent), so it does not depend on ``--data-root``.
    Turns get a sequential ``turn_id``; numbers are written as ints when
    integral. ``queries`` and ``history`` are included only when nonempty.
    """
    source = episode.get("source", "unknown")
    video_path = episode["video_path"]
    video_relpath = episode.get("video_relpath") or video_path
    vkey = f"{video_relpath}:{episode.get('video_begin', 0)}:{episode.get('video_end', 0)}"
    question_id = f"{source}_{_stable_hash(vkey)}_{query_idx}"

    turns_out = []
    for i, t in enumerate(episode["turns"]):
        entry = {
            "turn_id": i,
            "ground_truth": t["ground_truth"],
        }
        entry["start"] = compact_number(t["start"])
        entry["end"] = compact_number(t["end"])
        gt_span = t.get("gt_span", [t["start"], t["end"]])
        entry["gt_span"] = [compact_number(gt_span[0]), compact_number(gt_span[1])]
        if "query" in t:
            entry["query"] = t["query"]
        turns_out.append(entry)

    out = {
        "question_id": question_id,
        "task_type": episode["task_type"],
        "source": source,
        "system_prompt": episode["system_prompt"],
        "query": episode.get("query", ""),
        "persona": episode.get("persona", "") or "",
        "video_path": video_path,
        "video_relpath": video_relpath,
        "video_begin": compact_number(episode["video_begin"]),
        "video_end": compact_number(episode["video_end"]),
        "turns": turns_out,
    }
    queries = episode.get("queries")
    if queries:
        out["queries"] = [
            {"query": q["query"], "start_sec": compact_number(q["start_sec"])}
            for q in queries
        ]
    history = episode.get("history")
    if history:
        out["history"] = history
    return out
