"""Cut the in-domain standard-format sources into RL episodes (``<output-dir>/train.jsonl``).

For each record, annotations marked ``active: false`` are skipped, ``<|...|>``
prosody tags are stripped, and the annotations are normalized to the 20-50 s
duration policy (``common.duration``) and greedily packed into windows of at
most ``--max-sec`` seconds; windows shorter than ``--min-emit-sec`` are dropped.

  * Commentary (and slidecast) episodes supervise the record's primary
    speaker (``pick_primary_speaker``); other speakers appear only in
    ``history``. Records without a ``speakers`` map are skipped.
    Guidance episodes supervise every annotation and carry its query;
    guidance records with overlapping annotations are skipped.
  * Every in-domain annotation file of the requested ``--tasks`` must exist
    and be nonempty.
  * ``video_path`` and ``video_relpath`` are both the annotation's own path,
    relative to the video root (kept as-is when absolute), so the outputs do
    not depend on where ``--data-root`` lives; consumers resolve it against
    their own data root (``PROACT_VL_DATA_ROOT`` / ``--data-root``).
    ``question_id`` is derived from ``video_relpath``. Episodes whose video
    file does not exist under ``--data-root`` are dropped unless
    ``--no-require-video`` is given.
  * ``system_prompt`` is built by
    :func:`proactvl.utils.conversations.construct_eval_system_prompt`, the
    deterministic prompt used for evaluation and inference (SFT training
    samples random prompt variants instead).
  * Slidecast history includes the pre-window words of partner utterances
    that cross the episode start (``_add_slidecast_boundary_prefixes``).
  * Each source keeps at most ``--commentary-per-source`` or
    ``--guidance-per-source`` episodes after a seeded shuffle; all kept
    episodes are shuffled again into one ``train.jsonl``.

``data_pipeline.eval.build_sft_eval`` reuses :func:`build_episodes` for the
evaluation splits.
"""

import argparse
import logging
import math
import os
import random
import re
from collections import defaultdict
from pathlib import Path

from data_pipeline.common.duration import (
    DEFAULT_DURATION_POLICY,
    DurationNormalizationError,
    DurationPolicy,
    normalize_annotations,
)
from data_pipeline.common.files import iter_jsonl, write_jsonl
from data_pipeline.common.numbers import finite_integer, require_finite
from data_pipeline.common.text import slice_utterance_per_second, strip_prosody
from data_pipeline.rl.episode_adapter import (
    build_history_text,
    compact_number,
    to_rl_episode,
    truncate_history,
)
from data_pipeline.rl.source_contract import (
    DEFAULT_QUERIES,
    IN_DOMAIN_SOURCE_SPECS,
    SOURCE_SPECS,
    SourceSpec,
    require_source_files,
)
from proactvl.utils.conversations import construct_eval_system_prompt
from proactvl.utils.silence import is_silent_text

logger = logging.getLogger(__name__)

SPEC_BY_SOURCE_DIR = {spec.source_dir: spec for spec in SOURCE_SPECS.values()}


def resolve_video_path(video_path, data_root):
    """Return ``<data_root>/<video_path>``, or ``video_path`` if it is absolute."""
    if os.path.isabs(video_path):
        return video_path
    return os.path.join(str(data_root), video_path)


def episode_task(spec: SourceSpec) -> str:
    """Task passed to :func:`build_episodes`: slidecast is built as ``commentary``."""
    return "commentary" if spec.task == "slidecast" else spec.task


def default_tag(task):
    """``metadata.tag`` assumed for a record of ``task`` that has none."""
    return "Guidance" if task == "guidance" else "Solo commentators"


def _iter_input_files(standard_root, allowed_tasks):
    """Yield ``(path, task, source_dir)`` for each in-domain annotation file
    whose task (``episode_task``) is allowed.

    Raises ``FileNotFoundError`` if any of these files is missing or empty.
    """
    specs = [spec for spec in IN_DOMAIN_SOURCE_SPECS if episode_task(spec) in allowed_tasks]
    paths = require_source_files(Path(standard_root), sources=[spec.source for spec in specs])
    for spec in specs:
        yield str(paths[spec.source]), episode_task(spec), spec.source_dir


def _standard_record_shape_error(record):
    """Return a description of the first schema violation in ``record``, or ``None``."""
    if not isinstance(record, dict):
        return f"record is {type(record).__name__}, expected object"

    video_path = record.get("video_path")
    if not isinstance(video_path, str) or not video_path.strip():
        return "video_path must be a nonblank string"

    annotations = record.get("annotations")
    if not isinstance(annotations, list):
        return "annotations must be a list"
    for index, annotation in enumerate(annotations):
        if not isinstance(annotation, dict):
            return f"annotation {index} must be an object"
        if not isinstance(annotation.get("text"), str):
            return f"annotation {index}.text must be a string"
        if "query" in annotation and not isinstance(annotation["query"], str):
            return f"annotation {index}.query must be a string"
        if "speaker" in annotation and not isinstance(annotation["speaker"], str):
            return f"annotation {index}.speaker must be a string"

    metadata = record.get("metadata")
    if metadata is not None and not isinstance(metadata, dict):
        return "metadata must be an object"

    speakers = record.get("speakers")
    if speakers is not None:
        if not isinstance(speakers, dict):
            return "speakers must be an object"
        for speaker, info in speakers.items():
            if not isinstance(speaker, str):
                return "speaker names must be strings"
            if not isinstance(info, dict):
                return f"speaker {speaker!r} metadata must be an object"
    return None


def pick_primary_speaker(record):
    """Return ``(speaker, persona)`` for the record's primary speaker.

    That is the most frequent annotation speaker with a nonempty persona (ties
    broken by name), else the first speaker in ``speakers`` with a persona,
    else the first speaker with ``""``; ``(None, "")`` without ``speakers``.
    A list persona contributes its first entry.
    """
    speakers_meta = record.get("speakers") or {}
    annotations = record.get("annotations") or []
    if not speakers_meta:
        return None, ""
    counts = {}
    for ann in annotations:
        s = ann.get("speaker")
        if s:
            counts[s] = counts.get(s, 0) + 1
    for speaker, _ in sorted(counts.items(), key=lambda item: (-item[1], item[0])):
        persona = speakers_meta.get(speaker, {}).get("persona", [])
        if persona:
            if isinstance(persona, list):
                return speaker, str(persona[0])
            return speaker, str(persona)
    for speaker, meta in speakers_meta.items():
        persona = meta.get("persona", [])
        if persona:
            if isinstance(persona, list):
                return speaker, str(persona[0])
            return speaker, str(persona)
    return next(iter(speakers_meta), None), ""


def _resolve_dataset_and_tag(record, source_dir, task):
    """Return the source name and ``metadata.tag`` (``default_tag(task)`` if absent)."""
    dataset_name = SPEC_BY_SOURCE_DIR[source_dir].source
    md = record.get("metadata") or {}
    return dataset_name, md.get("tag") or default_tag(task)


def _build_system_prompt(dataset_name, tag, persona):
    """Build the deterministic eval/inference system prompt.

    An unknown tag falls back to ``Solo commentators``. Returns ``None`` when
    the dataset has no prompt prefix for that tag; the caller skips such
    records.
    """
    try:
        return construct_eval_system_prompt(
            dataset_name, tag, persona or "",
        )
    except KeyError as e:
        logger.warning("skip unknown dataset_name=%s (tag=%s): %s", dataset_name, tag, e)
        return None
    except ValueError:
        try:
            return construct_eval_system_prompt(
                dataset_name, default_tag("commentary"), persona or "",
            )
        except KeyError as e:
            logger.warning("skip unknown dataset_name=%s (tag=%s): %s", dataset_name, tag, e)
            return None


def _build_history_text(prior_anns, active_speaker=None):
    """Render the annotations before a window as ``history`` text.

    Annotations are ordered by (start, end, speaker). If no annotation belongs
    to a speaker other than ``active_speaker``, the texts are joined into one
    ``[ASSISTANT]: ...`` block (``episode_adapter.build_history_text``).
    Otherwise each run of consecutive same-speaker texts becomes one line,
    ``[ASSISTANT]: ...`` for the active speaker and ``[<speaker>]: ...`` for
    the others. Text longer than ``HISTORY_MAX_CHARS`` keeps only its tail.
    """

    def _hist_sort_key(a):
        try:
            s = float(a.get("start", 0))
        except (TypeError, ValueError):
            s = 0.0
        try:
            e = float(a.get("end", s))
        except (TypeError, ValueError):
            e = s
        return (s, e, str(a.get("speaker", "")))

    cleaned: list[tuple[str, str]] = []
    for ann in sorted(prior_anns or [], key=_hist_sort_key):
        txt = strip_prosody(ann.get("text") or "")
        if not txt:
            continue
        cleaned.append((ann.get("speaker") or "", txt))

    if not cleaned:
        return ""

    has_partner = bool(
        active_speaker
        and any(spk and spk != active_speaker for spk, _ in cleaned)
    )
    if not has_partner:
        return build_history_text(txt for _, txt in cleaned)

    merged: list[tuple[str, str]] = []
    prev_label = None
    prev_chunks: list[str] = []
    for spk, txt in cleaned:
        label = "ASSISTANT" if spk == active_speaker else (spk or "ASSISTANT")
        if label == prev_label:
            prev_chunks.append(txt)
            continue
        if prev_label is not None and prev_chunks:
            merged.append((prev_label, " ".join(prev_chunks)))
        prev_label = label
        prev_chunks = [txt]
    if prev_label is not None and prev_chunks:
        merged.append((prev_label, " ".join(prev_chunks)))

    return truncate_history("\n".join(
        f"[{label}]: {text}" for label, text in merged if text
    ))


def persona_key(persona):
    """Lowercased, whitespace-collapsed persona with any text from
    "speaking cadence" on removed, so a cadence-labelled episode persona
    matches its source persona."""
    text = persona or ""
    cut = text.lower().find("speaking cadence")
    if cut != -1:
        text = text[:cut]
    return re.sub(r"\s+", " ", text.strip()).lower()


def add_persona_speakers(persona_to_speaker, speakers):
    """Map each ``persona_key`` of ``speakers`` (a standard ``speakers`` map) to
    its speaker; keys already in ``persona_to_speaker`` are kept."""
    for speaker, info in (speakers or {}).items():
        personas = (info or {}).get("persona") or []
        if not isinstance(personas, list):
            personas = [personas]
        for value in personas:
            normalized = persona_key(value)
            if normalized:
                persona_to_speaker.setdefault(normalized, speaker)
    return persona_to_speaker


def speaker_for_persona(persona_to_speaker, persona):
    """Return the speaker whose persona matches ``persona`` under ``persona_key``
    (exactly, else by prefix in either direction), or ``None``."""
    key = persona_key(persona)
    if not key:
        return None
    if key in persona_to_speaker:
        return persona_to_speaker[key]
    for candidate, speaker in persona_to_speaker.items():
        if candidate and (key.startswith(candidate) or candidate.startswith(key)):
            return speaker
    return None


def _add_slidecast_boundary_prefixes(history, record, persona, video_begin, video_end):
    """Add the pre-window words of partner utterances that cross ``video_begin``.

    The partner track reveals a crossing utterance's in-window words second by
    second (word-midpoint slicing), so the history must carry the words spoken
    before the window starts. A crossing utterance already present in full is
    trimmed to that prefix; otherwise the prefix is appended as a new
    ``[SPEAKER_XX]: ... ...`` line.
    """
    active = speaker_for_persona(add_persona_speakers({}, record.get("speakers")), persona)
    if not active:
        return history
    utterances = []
    for ann in record.get("annotations") or []:
        speaker = ann.get("speaker")
        text = strip_prosody(ann.get("text") or "")
        if not speaker or not text or is_silent_text(text):
            continue
        try:
            start = float(ann["start"])
            end = float(ann["end"])
        except (KeyError, ValueError, TypeError):
            continue
        if end <= start:
            continue
        utterances.append((start, end, speaker, text))
    utterances.sort()

    history = str(history or "")
    patched = False
    for start, end, speaker, text in utterances:
        if speaker == active or not (start < video_begin < end):
            continue
        sliced = slice_utterance_per_second(start, end, text)
        before = [chunk for sec, chunk in sliced if sec < video_begin]
        after = [chunk for sec, chunk in sliced if video_begin <= sec < video_end]
        if not before or not after:
            continue
        prefix = " ".join(before).strip()
        if not prefix:
            continue
        rendered = prefix if prefix.endswith("...") else prefix.rstrip() + " ..."
        if text in history:
            history = history.replace(text, rendered, 1)
        elif prefix in history:
            continue
        else:
            line = f"[{speaker}]: {rendered}"
            history = history.rstrip()
            history = f"{history}\n{line}" if history else line
        patched = True
    return truncate_history(history) if patched else history


def _span_from_annotation(ann):
    """Return the turn of a normalized annotation, or ``None`` if it has no text
    or timing. The span is never clipped, so the packed window must contain it."""
    text = strip_prosody(ann.get("text") or "")
    if not text:
        return None
    try:
        start = float(ann["start"])
        end = float(ann["end"])
    except (KeyError, TypeError, ValueError):
        return None
    return {
        "start": compact_number(start),
        "end": compact_number(end),
        "gt_span": [compact_number(start), compact_number(end)],
        "ground_truth": text,
    }


def _require_episode_contract(episode):
    """Raise ``ValueError`` unless the episode meets the RL episode contract.

    The contract: duration within ``DEFAULT_DURATION_POLICY``; a nonblank
    ``query`` equal to ``queries[0].query``; ``queries[0]`` starting at
    ``video_begin`` and every query starting at an integer second inside the
    window; at least one turn, each with nonblank ``ground_truth`` and
    ``start``/``end``/``gt_span`` inside the window.
    """

    DEFAULT_DURATION_POLICY.require_episode(episode)
    video_begin = int(episode["video_begin"])
    video_end = int(episode["video_end"])
    turns = episode.get("turns")
    if not isinstance(turns, list) or not turns:
        raise ValueError("episode must contain at least one turn")

    top_query = episode.get("query")
    queries = episode.get("queries")
    if not isinstance(top_query, str) or not top_query.strip():
        raise ValueError("episode query must be a nonblank string")
    if not isinstance(queries, list) or not queries:
        raise ValueError("episode queries must be a nonempty list")
    for idx, query in enumerate(queries):
        if not isinstance(query, dict):
            raise ValueError(f"query {idx} must be an object")
        query_text = query.get("query")
        if not isinstance(query_text, str) or not query_text.strip():
            raise ValueError(f"query {idx}.query must be a nonblank string")
        query_start = finite_integer(query.get("start_sec"), numbers_only=True)
        if query_start is None:
            raise ValueError(f"query {idx}.start_sec must be an integer number")
        if query_start < video_begin or query_start >= video_end:
            raise ValueError(
                f"query {idx}.start_sec {query_start} is outside "
                f"{video_begin}..{video_end}"
            )
    if int(queries[0]["start_sec"]) != video_begin:
        raise ValueError("first query must start at video_begin")
    if queries[0]["query"].strip() != top_query.strip():
        raise ValueError("episode query must match queries[0].query")

    for idx, turn in enumerate(turns):
        if not isinstance(turn, dict):
            raise ValueError(f"turn {idx} must be an object")
        text = turn.get("ground_truth")
        if not isinstance(text, str) or not text.strip():
            raise ValueError(f"turn {idx} has blank ground_truth")

        start = require_finite(turn.get("start"), f"turn {idx}.start")
        end = require_finite(turn.get("end"), f"turn {idx}.end")
        if end <= start or start < video_begin or end > video_end:
            raise ValueError(
                f"turn {idx} span {start}..{end} is invalid or outside "
                f"{video_begin}..{video_end}"
            )

        gt_span = turn.get("gt_span")
        if not isinstance(gt_span, (list, tuple)) or len(gt_span) != 2:
            raise ValueError(f"turn {idx}.gt_span must contain two endpoints")
        gt_start = require_finite(gt_span[0], f"turn {idx}.gt_span[0]")
        gt_end = require_finite(gt_span[1], f"turn {idx}.gt_span[1]")
        if gt_end <= gt_start or gt_start < video_begin or gt_end > video_end:
            raise ValueError(
                f"turn {idx} gt_span {gt_start}..{gt_end} is invalid or outside "
                f"{video_begin}..{video_end}"
            )


def _has_overlap(anns):
    """Whether any two annotation spans strictly overlap (touching spans do not).

    Guidance records with overlapping annotations (nested steps or
    alternatives) are skipped."""
    if not anns:
        return False
    ordered = sorted(anns, key=lambda a: (float(a.get("start", 0)), float(a.get("end", 0))))
    prev_end = float(ordered[0].get("end", ordered[0].get("start", 0)))
    for a in ordered[1:]:
        s = float(a.get("start", 0))
        e = float(a.get("end", s))
        if s < prev_end:
            return True
        prev_end = max(prev_end, e)
    return False


def _enrich_ann(ann):
    """Wrap a normalized annotation with float ``start``/``end`` for packing."""
    start = float(ann.get("start", 0))
    return {
        "raw": ann,
        "start": start,
        "end": float(ann.get("end", start)),
    }


def _propagate_query(enriched, task, default_query):
    """Set ``query_text`` and ``query_id`` on every item, in order.

    Commentary items all get ``default_query`` and id 0. A guidance item takes
    the most recent nonblank ``query`` (prosody stripped) up to and including
    itself; each new query increments the id, starting at 0. Items before the
    first query get ``default_query`` and id 0.
    """
    if task != "guidance":
        for e in enriched:
            e["query_text"] = default_query
            e["query_id"] = 0
        return enriched
    cur_q = None
    cur_id = -1
    out = []
    for e in enriched:
        raw_q = (e["raw"].get("query") or "").strip()
        if raw_q:
            cur_q = strip_prosody(raw_q)
            cur_id += 1
        e["query_text"] = cur_q if cur_q else default_query
        e["query_id"] = cur_id if cur_id >= 0 else 0
        out.append(e)
    return out


def _pack_windows(enriched, *, max_sec, target_min_sec):
    """Greedily pack start-sorted items into windows.

      * A window's emitted span, ``ceil(max end) - floor(first start)``, never
        exceeds ``max_sec``; an item that would exceed it starts a new window.
        An item that alone exceeds ``max_sec`` raises ``ValueError``.
      * At a ``query_id`` change, the window is closed if its span is already
        at least ``target_min_sec``.
      * Items are never clipped.

    The maximum end is tracked because commentary annotations sorted by start
    can overlap, so the last item does not always end last.
    """

    def _emit_span(first_start, max_end):
        return math.ceil(float(max_end)) - math.floor(float(first_start))

    windows: list[list[dict]] = []
    cur: list[dict] = []
    cur_max_end = None
    for a in enriched:
        if _emit_span(a["start"], a["end"]) > max_sec:
            raise ValueError(
                f"annotation exceeds max_sec after normalization: "
                f"{a['start']}..{a['end']} > {max_sec}s"
            )
        if not cur:
            cur = [a]
            cur_max_end = a["end"]
            continue
        new_max_end = max(cur_max_end, a["end"])
        new_span = _emit_span(cur[0]["start"], new_max_end)
        cur_span = _emit_span(cur[0]["start"], cur_max_end)
        crosses_query = a["query_id"] != cur[-1]["query_id"]
        if new_span > max_sec:
            windows.append(cur)
            cur = [a]
            cur_max_end = a["end"]
            continue
        if crosses_query and cur_span >= target_min_sec:
            windows.append(cur)
            cur = [a]
            cur_max_end = a["end"]
            continue
        cur.append(a)
        cur_max_end = new_max_end
    if cur:
        windows.append(cur)
    return windows


def _episode_from_window(window, *, history_anns, task_type, source, video_path,
                         system_prompt, persona,
                         default_query, window_idx, min_emit_sec,
                         active_speaker=None):
    """Build the episode of one packed window, or ``None`` if it is too short.

    ``history_anns`` are the record's normalized annotations; those ending by
    the window's first start form ``history``. Windows shorter than
    ``max(policy minimum, min_emit_sec)`` return ``None``. The episode is
    checked with ``_require_episode_contract``.
    """
    turns = []
    for a in window:
        span = _span_from_annotation(a["raw"])
        if span is None:
            continue
        span["query"] = a["query_text"]
        turns.append(span)
    if not turns:
        return None
    turns.sort(key=lambda t: (float(t["start"]), float(t["end"])))

    video_begin = int(math.floor(float(turns[0]["start"])))
    video_end = int(math.ceil(max(float(t["end"]) for t in turns)))

    emit_duration = video_end - video_begin
    hard_min = max(DEFAULT_DURATION_POLICY.min_seconds, min_emit_sec)
    if emit_duration < hard_min:
        return None
    if emit_duration > DEFAULT_DURATION_POLICY.max_seconds:
        raise ValueError(
            f"packer produced {emit_duration}s episode above canonical maximum"
        )

    queries: list[dict] = []
    seen_qids = set()
    for a in window:
        if a["query_id"] in seen_qids:
            continue
        seen_qids.add(a["query_id"])
        queries.append({
            "query": a["query_text"],
            "start_sec": int(math.floor(float(a["start"]))),
        })
    if queries:
        queries[0]["start_sec"] = video_begin

    window_start_sec = float(window[0]["start"])
    prior_anns = [a for a in history_anns
                  if float(a.get("end", a.get("start", 0))) <= window_start_sec]

    ep = {
        "task_type": task_type,
        "system_prompt": system_prompt,
        "query": queries[0]["query"] if queries else default_query,
        "queries": queries,
        "video_path": video_path,
        "video_begin": compact_number(video_begin),
        "video_end": compact_number(video_end),
        "source": source,
        "persona": persona,
        "history": _build_history_text(prior_anns, active_speaker=active_speaker),
        "turns": turns,
        "_query_idx": window_idx,
    }
    _require_episode_contract(ep)
    return ep


def build_episodes(record, task, source_dir, *, data_root,
                   max_sec=DEFAULT_DURATION_POLICY.max_seconds,
                   target_min_sec=DEFAULT_DURATION_POLICY.min_seconds,
                   min_emit_sec=DEFAULT_DURATION_POLICY.min_seconds):
    """Build the episodes of one standard-format record (``task`` is
    ``commentary`` or ``guidance``).

    Windows do not overlap, turns are never clipped (``gt_span`` is the
    normalized annotation span), and ``queries`` lists every query active in
    the window, the first moved to ``video_begin``. A malformed record, or one
    whose annotations cannot be normalized, is logged and returns ``[]``.
    """
    shape_error = _standard_record_shape_error(record)
    if shape_error is not None:
        logger.warning(
            "drop malformed standard-format record for source=%s: %s",
            source_dir,
            shape_error,
        )
        return []

    video_path = record["video_path"]
    dataset_name, tag = _resolve_dataset_and_tag(record, source_dir, task)

    if task == "commentary":
        speaker, raw_persona = pick_primary_speaker(record)
        if speaker is None:
            return []
        persona = strip_prosody(raw_persona)
        if dataset_name == "synth_slidecast":
            default_query = DEFAULT_QUERIES["slidecast"]
        else:
            default_query = DEFAULT_QUERIES["commentary"]
    else:
        _, raw_persona = pick_primary_speaker(record)
        persona = strip_prosody(raw_persona)
        default_query = DEFAULT_QUERIES["guidance"]

    system_prompt = _build_system_prompt(dataset_name, tag, persona)
    if system_prompt is None:
        return []

    if max_sec > DEFAULT_DURATION_POLICY.max_seconds:
        raise ValueError(
            f"max_sec={max_sec} exceeds canonical maximum "
            f"{DEFAULT_DURATION_POLICY.max_seconds}"
        )
    if min_emit_sec < DEFAULT_DURATION_POLICY.min_seconds:
        raise ValueError(
            f"min_emit_sec={min_emit_sec} is below canonical minimum "
            f"{DEFAULT_DURATION_POLICY.min_seconds}"
        )
    policy = DurationPolicy(
        min_seconds=DEFAULT_DURATION_POLICY.min_seconds,
        max_seconds=max_sec,
    )

    raw_anns_all = []
    for source_ann in record.get("annotations") or []:
        if source_ann.get("active", True) is False:
            continue
        copied_ann = dict(source_ann)
        copied_ann["text"] = strip_prosody(copied_ann.get("text") or "")
        raw_anns_all.append(copied_ann)
    try:
        raw_anns_all = normalize_annotations(raw_anns_all, policy)
    except DurationNormalizationError as exc:
        logger.warning(
            "drop record %s: duration normalization failed atomically: %s",
            record.get("video_path", "<unknown>"), exc,
        )
        return []

    if task == "commentary":
        raw_anns_model = [a for a in raw_anns_all if a.get("speaker") == speaker]
        history_anns = raw_anns_all
    else:
        raw_anns_model = raw_anns_all
        history_anns = raw_anns_all

    raw_anns_model.sort(key=lambda a: float(a.get("start", 0)))
    history_anns.sort(key=lambda a: float(a.get("start", 0)))
    if not raw_anns_model:
        return []

    if task == "guidance" and _has_overlap(raw_anns_model):
        return []

    enriched = [_enrich_ann(a) for a in raw_anns_model]
    enriched = _propagate_query(enriched, task, default_query)
    windows = _pack_windows(enriched, max_sec=max_sec, target_min_sec=target_min_sec)

    episodes = []
    for w_idx, w in enumerate(windows):
        ep = _episode_from_window(
            w,
            history_anns=history_anns,
            task_type=task,
            source=dataset_name,
            video_path=video_path,
            system_prompt=system_prompt,
            persona=persona,
            default_query=default_query,
            window_idx=w_idx,
            min_emit_sec=min_emit_sec,
            active_speaker=speaker if task == "commentary" else None,
        )
        if ep is not None:
            ep["video_relpath"] = record["video_path"]
            episodes.append(ep)
    if dataset_name == "synth_slidecast":
        for ep in episodes:
            ep["history"] = _add_slidecast_boundary_prefixes(
                ep["history"], record, persona,
                int(ep["video_begin"]), int(ep["video_end"]),
            )
    return episodes


def _collect_for_source(paths, task, source_dir, *, data_root, max_sec, target_min_sec,
                        min_emit_sec, require_video, missing_counter):
    """Return ``(episodes, videos_seen)`` for one source.

    With ``require_video``, records whose video file is missing are dropped
    and counted in ``missing_counter``. Each episode's ``_query_idx`` becomes
    ``record_index * 1000 + window_index``.
    """
    out = []
    seen_videos = set()
    for path in paths:
        for record_idx, record in enumerate(iter_jsonl(path)):
            episodes = build_episodes(
                record, task, source_dir,
                data_root=data_root,
                max_sec=max_sec,
                target_min_sec=target_min_sec,
                min_emit_sec=min_emit_sec,
            )
            if not episodes:
                continue
            video_path = resolve_video_path(episodes[0]["video_path"], data_root)
            seen_videos.add(video_path)
            if require_video and not os.path.exists(video_path):
                missing_counter[(task, source_dir)] += 1
                continue
            for ep in episodes:
                ep["_query_idx"] = (record_idx * 1000) + ep.get("_query_idx", 0)
                out.append(ep)
    return out, seen_videos


def _emit(episodes, out_path):
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    count = write_jsonl(
        out_path,
        (to_rl_episode(ep, query_idx=ep.pop("_query_idx", 0)) for ep in episodes),
    )
    logger.info("Wrote %d episodes -> %s", count, out_path)


def run(args):
    rng = random.Random(args.seed)
    missing = defaultdict(int)

    files_by_source = defaultdict(list)
    for path, task, src in _iter_input_files(args.standard_root, allowed_tasks=tuple(args.tasks)):
        files_by_source[(task, src)].append(path)

    cap_by_task = {
        "commentary": args.commentary_per_source,
        "guidance": args.guidance_per_source,
    }
    train_emit = []
    summary_rows = []
    for (task, src), paths in sorted(files_by_source.items()):
        available, seen = _collect_for_source(
            paths, task, src,
            data_root=args.data_root,
            max_sec=args.max_sec,
            target_min_sec=args.target_min_sec,
            min_emit_sec=args.min_emit_sec,
            require_video=args.require_video,
            missing_counter=missing,
        )
        logger.info("%s/%s -> available=%d videos_seen=%d (missing_videos=%d)",
                    task, src, len(available), len(seen), missing.get((task, src), 0))
        kept_eps = list(available)
        rng.shuffle(kept_eps)
        cap = cap_by_task.get(task)
        if cap is not None and len(kept_eps) > cap:
            kept_eps = kept_eps[:cap]
        train_emit.extend(kept_eps)
        summary_rows.append((task, src, len(available), len(kept_eps), missing.get((task, src), 0)))

    rng.shuffle(train_emit)

    print("\n===== Per-source summary =====")
    print(f"  {'task':10s} {'source':22s} {'available':>9s} {'kept':>6s} {'missing':>7s}")
    for task, src, available, kept, missing_videos in summary_rows:
        print(f"  {task:10s} {src:22s} {available:9d} {kept:6d} {missing_videos:7d}")
    print(f"\n  TOTAL: train={len(train_emit)}")

    if args.dry_run:
        logger.info("Dry run: not writing.")
        return

    _emit(train_emit, os.path.join(args.output_dir, "train.jsonl"))


def main():
    logging.basicConfig(level=logging.INFO, format="[%(asctime)s] %(levelname)s: %(message)s")
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--standard-root", type=Path, required=True)
    p.add_argument("--data-root", type=Path, required=True)
    p.add_argument("--tasks", nargs="+", default=["commentary", "guidance"],
                   choices=["commentary", "guidance"])
    p.add_argument("--output-dir", required=True)
    p.add_argument("--max-sec", type=int, default=DEFAULT_DURATION_POLICY.max_seconds,
                   help="Hard upper bound on every episode duration (seconds).")
    p.add_argument("--target-min-sec", type=int, default=DEFAULT_DURATION_POLICY.min_seconds,
                   help="Minimum span at which the packer closes a window at a "
                        "query change; it does not drop short windows.")
    p.add_argument("--min-emit-sec", type=int, default=DEFAULT_DURATION_POLICY.min_seconds,
                   help="Minimum emitted episode duration; values below the "
                        "policy minimum are rejected.")
    p.add_argument("--commentary-per-source", type=int, default=1500,
                   help="Maximum episodes kept per commentary or slidecast source.")
    p.add_argument("--guidance-per-source", type=int, default=3500,
                   help="Maximum episodes kept per guidance source.")
    p.add_argument("--no-require-video", dest="require_video", action="store_false",
                   help="Keep episodes whose video file does not exist under --data-root.")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args()
    args.data_root = args.data_root.resolve()
    args.standard_root = args.standard_root.resolve()
    run(args)


if __name__ == "__main__":
    main()
