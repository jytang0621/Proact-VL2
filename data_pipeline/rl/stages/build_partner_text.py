"""Build the co-host (partner) text tracks for multi-speaker RL episodes.

Outputs, published together:

  * ``--source-out``: per episode, the partner text at the second it was
    spoken (source track).
  * ``--out`` (``partner_text_per_episode.json``): the prompt-visible track the
    model sees; source turn ``t`` becomes visible at turn
    ``t + CAUSAL_DELAY_SECONDS`` (1 s). Lines shifted past the episode end are
    dropped; lines that land on the same turn are merged.
  * ``--manifest-out``: the peer-timing contract and each track's sha256 and
    episode/turn counts.

Both tracks map ``question_id -> {str(turn_id): "<history>[SPEAKER_XX]: text</history>"}``;
`` ...`` is appended to a line that does not end in ``.``, ``!``, or ``?``.

Partner text comes from two indexes:

1. Multi-commentary sources read their standard annotation files below
   ``--annotation-root``. The active speaker of an episode is the primary
   speaker (``pick_primary_speaker``) of the records covering the episode
   window, and every other speaker is a partner.
2. ``synth_slidecast`` reads its standard annotation file below
   ``--annotation-root``. The active speaker is the one whose persona matches
   the episode persona (``speaker_for_persona``).

Both skip annotations marked ``active: false``.

Slidecast utterances are spread over the seconds they span by word midpoint
(``common.text.slice_utterance_per_second``). Multi-commentary text sits at
its start second, except that identical text repeated at consecutive seconds
is spread over that run in the same way.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

from data_pipeline.common.files import iter_jsonl, staged_outputs
from data_pipeline.common.text import AWPS_CAP, slice_utterance_per_second, strip_prosody
from data_pipeline.rl.source_contract import (
    IN_DOMAIN_SOURCES_BY_CLASS,
    MULTI_COMMENTARY,
    MULTI_COMMENTARY_SOURCES,
    require_source_files,
)
from data_pipeline.rl.stages.prepare_data_standard_format import (
    add_persona_speakers,
    pick_primary_speaker,
    resolve_video_path,
    speaker_for_persona,
)
from data_pipeline.rl.stages.validate_rl_episodes import (
    EpisodeValidationError,
    load_validated_episode_files,
)
from proactvl.eval.peer_timing import (
    CAUSAL_DELAY_SECONDS as PEER_VISIBILITY_DELAY_SECONDS,
    CONTRACT as PEER_TIMING_CONTRACT,
)
from proactvl.utils.silence import is_silent_text

SLIDECAST_SRC = "synth_slidecast"


def with_continuation_suffix(line: str) -> str:
    """Append `` ...`` unless the line is empty or ends in ``.``, ``!``, or ``?``."""
    if not line:
        return line
    if line[-1] in (".", "!", "?"):
        return line
    return line + " ..."


class MultiCommentaryIndex:
    """Per-video speaker windows and utterances of the multi-commentary sources.

    ``per_video_windows[video]`` lists ``(video_begin, video_end, primary
    speaker)`` per record; ``per_video_utts[video][second][speaker]`` holds the
    text of the speaker's utterances starting at that integer second, joined
    in start order. Annotations marked ``active: false`` are skipped.
    """

    def __init__(self, annotation_root: Path, data_root: Path) -> None:
        self.annotation_root = annotation_root
        self.data_root = data_root
        self.per_video_windows: dict = defaultdict(list)
        self.per_video_utts: dict = defaultdict(lambda: defaultdict(dict))

    def scan(self) -> None:
        print("[multi] scanning multi-commentary standard annotations ...", file=sys.stderr)
        n_files = n_records = 0
        pending: dict = defaultdict(list)
        paths = require_source_files(
            self.annotation_root, sources=IN_DOMAIN_SOURCES_BY_CLASS[MULTI_COMMENTARY]
        )
        for fp in paths.values():
            n_files += 1
            for d in iter_jsonl(fp):
                if not d.get("video_path"):
                    continue
                vp = resolve_video_path(d["video_path"], self.data_root)
                active_name, _ = pick_primary_speaker(d)
                try:
                    vb = int(d.get("video_begin", 0))
                    ve = int(d.get("video_end", 0))
                except (ValueError, TypeError):
                    continue
                if active_name:
                    self.per_video_windows[vp].append((vb, ve, active_name))
                n_records += 1
                for ann in d.get("annotations") or []:
                    if ann.get("active", True) is False:
                        continue
                    spk = ann.get("speaker")
                    txt = strip_prosody(ann.get("text") or "")
                    if not spk or not txt or is_silent_text(txt):
                        continue
                    try:
                        start = float(ann["start"])
                    except (KeyError, ValueError, TypeError):
                        continue
                    pending[vp, int(start), spk].append((start, txt))
        for (vp, s, spk), utts in pending.items():
            self.per_video_utts[vp][s][spk] = " ".join(txt for _, txt in sorted(set(utts)))
        for vp in self.per_video_windows:
            self.per_video_windows[vp].sort()
        print(
            f"[multi]   scanned {n_files} files, {n_records} records, "
            f"{len(self.per_video_windows)} videos, "
            f"{sum(len(sec_map) for sec_map in self.per_video_utts.values())} "
            f"(vp,sec) partner slots",
            file=sys.stderr,
        )

    def resolve_active(self, vp: str, vb: int, ve: int) -> str | None:
        """Return the most common primary speaker among the records that
        contain ``[vb, ve)``, else among those overlapping it, else ``None``."""
        wins = self.per_video_windows.get(vp, [])
        if not wins:
            return None
        contained = [a for (w_vb, w_ve, a) in wins
                     if w_vb <= vb and w_ve >= ve]
        pool = contained or [a for (w_vb, w_ve, a) in wins
                             if not (w_ve <= vb or w_vb >= ve)]
        if not pool:
            return None
        return Counter(pool).most_common(1)[0][0]

    def partner_for_window(self, vp: str, vb: int, ve: int,
                           active: str) -> dict[int, str]:
        """Return ``{turn_id: "<history>[SPEAKER_XX]: text</history>"}`` for the
        partner speakers in ``[vb, ve)``.

        Each utterance sits at its start second. A run of identical text from
        one speaker at consecutive seconds is treated as one utterance over the
        run and spread across it with ``slice_utterance_per_second``; other
        entries are kept whole. Same-second lines are sorted by speaker.
        """
        vp_utts = self.per_video_utts.get(vp)
        if not vp_utts:
            return {}
        per_spk: dict[str, dict[int, str]] = defaultdict(dict)
        for sec in range(vb, ve):
            for spk, txt in (vp_utts.get(sec) or {}).items():
                if spk == active or not txt:
                    continue
                per_spk[spk][sec] = txt
        by_sec: dict[int, list[tuple[str, str]]] = defaultdict(list)
        for spk, sec_map in per_spk.items():
            secs = sorted(sec_map)
            i = 0
            while i < len(secs):
                j = i
                while (j + 1 < len(secs) and secs[j + 1] == secs[j] + 1
                       and sec_map[secs[j + 1]] == sec_map[secs[i]]):
                    j += 1
                run_start, run_end, txt = secs[i], secs[j] + 1, sec_map[secs[i]]
                if run_end - run_start > 1:
                    for sec, chunk in slice_utterance_per_second(run_start, run_end, txt):
                        if chunk:
                            by_sec[sec].append((spk, chunk))
                else:
                    by_sec[secs[i]].append((spk, txt))
                i = j + 1
        out: dict[int, str] = {}
        for sec in range(vb, ve):
            items = by_sec.get(sec)
            if not items:
                continue
            co_lines = [with_continuation_suffix(f"[{spk}]: {txt}")
                        for spk, txt in sorted(items)]
            out[sec - vb] = "<history>" + " ".join(co_lines) + "</history>"
        return out


class SlidecastIndex:
    """Per-video utterances and speaker personas of the synth_slidecast annotations."""

    def __init__(self, annotation_root: Path, data_root: Path) -> None:
        self.annotation_path = require_source_files(
            annotation_root, sources=[SLIDECAST_SRC]
        )[SLIDECAST_SRC]
        self.data_root = data_root
        self.per_video_utts: dict = defaultdict(list)
        self.persona_to_speaker: dict = defaultdict(dict)

    def scan(self) -> None:
        print(f"[slidecast] scanning {self.annotation_path} ...", file=sys.stderr)
        n_records = n_utts = 0
        for r in iter_jsonl(self.annotation_path):
            if not r.get("video_path"):
                continue
            vp = resolve_video_path(r["video_path"], self.data_root)
            n_records += 1
            add_persona_speakers(self.persona_to_speaker[vp], r.get("speakers"))
            for ann in r.get("annotations") or []:
                if ann.get("active", True) is False:
                    continue
                spk = ann.get("speaker")
                txt = strip_prosody(ann.get("text") or "")
                if not spk or not txt or is_silent_text(txt):
                    continue
                try:
                    st = float(ann["start"])
                    et = float(ann["end"])
                except (KeyError, ValueError, TypeError):
                    continue
                if et <= st:
                    continue
                self.per_video_utts[vp].append((st, et, spk, txt))
                n_utts += 1
        for vp in self.per_video_utts:
            self.per_video_utts[vp].sort()
        print(
            f"[slidecast]   scanned {n_records} records, {n_utts} utterances "
            f"across {len(self.per_video_utts)} videos",
            file=sys.stderr,
        )

    def resolve_active(self, vp: str, persona: str) -> str | None:
        """Return the speaker of ``vp`` matching ``persona`` (``speaker_for_persona``), or ``None``."""
        return speaker_for_persona(self.persona_to_speaker.get(vp, {}), persona)

    def partner_for_window(self, vp: str, vb: int, ve: int,
                           active: str) -> dict[int, str]:
        """Return ``{turn_id: "<history>...</history>"}`` with every partner
        utterance overlapping ``[vb, ve)`` spread over its seconds by word midpoint."""
        utts = self.per_video_utts.get(vp)
        if not utts:
            return {}
        per_sec: dict[int, list[tuple[str, str]]] = defaultdict(list)
        for (st, et, spk, txt) in utts:
            if spk == active:
                continue
            if et <= vb or st >= ve:
                continue
            for sec, chunk in slice_utterance_per_second(st, et, txt):
                if sec < vb or sec >= ve:
                    continue
                per_sec[sec].append((spk, chunk))
        out: dict[int, str] = {}
        for sec, items in per_sec.items():
            items.sort()
            lines = [with_continuation_suffix(f"[{spk}]: {chunk}")
                     for spk, chunk in items if chunk]
            if not lines:
                continue
            out[sec - vb] = "<history>" + " ".join(lines) + "</history>"
        return out


def _history_body(line: str) -> str:
    s = (line or "").strip()
    if s.startswith("<history>") and s.endswith("</history>"):
        return s[len("<history>"): -len("</history>")].strip()
    return s


def _merge_history_lines(a: str, b: str) -> str:
    pa = _history_body(a)
    pb = _history_body(b)
    if pa and pb:
        return f"<history>{pa} {pb}</history>"
    if pa:
        return f"<history>{pa}</history>"
    if pb:
        return f"<history>{pb}</history>"
    return ""


def source_to_prompt_visible(
    source_by_turn: dict[int, str], episode_duration: int,
) -> tuple[dict[int, str], dict[str, int]]:
    """Shift each source turn ``r`` to prompt turn ``r + CAUSAL_DELAY_SECONDS``.

    Returns the shifted track and counters: ``shifted`` lines,
    ``tail_dropped`` lines that would land at or past ``episode_duration``,
    and ``collisions_merged`` lines merged into an occupied turn.
    """
    visible: dict[int, str] = {}
    counters = {"shifted": 0, "tail_dropped": 0, "collisions_merged": 0}
    for source_turn, line in sorted(source_by_turn.items()):
        destination = int(source_turn) + PEER_VISIBILITY_DELAY_SECONDS
        if destination >= episode_duration:
            counters["tail_dropped"] += 1
            continue
        if destination in visible:
            visible[destination] = _merge_history_lines(visible[destination], line)
            counters["collisions_merged"] += 1
        else:
            visible[destination] = line
        counters["shifted"] += 1
    return visible, counters


def _json_bytes(payload: dict) -> bytes:
    return (
        json.dumps(payload, indent=2, ensure_ascii=False, sort_keys=True) + "\n"
    ).encode("utf-8")


def _track_summary(payload: dict, path: Path, content: bytes) -> dict:
    return {
        "path": path.name,
        "sha256": hashlib.sha256(content).hexdigest(),
        "episodes": len(payload),
        "turns": sum(len(turns) for turns in payload.values()),
    }


def build(
    rl_files: list[Path],
    out_path: Path,
    *,
    source_out_path: Path,
    manifest_out_path: Path,
    data_root: Path,
    annotation_root: Path,
    dry_run: bool,
    awps_cap: int = AWPS_CAP,
) -> int:
    validated = load_validated_episode_files(rl_files, awps_cap=awps_cap)

    multi = MultiCommentaryIndex(annotation_root, data_root)
    multi.scan()
    slide = SlidecastIndex(annotation_root, data_root)
    slide.scan()

    source_partner: dict[str, dict[str, str]] = {}
    visible_partner: dict[str, dict[str, str]] = {}
    stats: dict[str, dict] = defaultdict(lambda: {
        "total": 0,
        "with_source_partner": 0,
        "with_visible_partner": 0,
        "active_resolved": 0,
        "active_unresolved": 0,
        "causal_shifted": 0,
        "causal_tail_dropped": 0,
        "causal_collisions_merged": 0,
    })
    for path, episodes in validated:
        print(f"[walk] {path}", file=sys.stderr)
        for ep in episodes:
            qid = ep["question_id"]
            src = ep.get("source", "unknown")
            vp = resolve_video_path(ep["video_path"], data_root)
            vb = int(ep["video_begin"])
            ve = int(ep["video_end"])

            if src in MULTI_COMMENTARY_SOURCES:
                active = multi.resolve_active(vp, vb, ve)
                extractor = multi
            elif src == SLIDECAST_SRC:
                active = slide.resolve_active(vp, ep.get("persona") or "")
                extractor = slide
            else:
                continue

            stats[src]["total"] += 1
            if active:
                stats[src]["active_resolved"] += 1
            else:
                stats[src]["active_unresolved"] += 1
                continue

            sec_to_lines_source = extractor.partner_for_window(vp, vb, ve, active)
            if not sec_to_lines_source:
                continue
            duration = max(0, ve - vb)
            sec_to_lines_visible, causal_stats = source_to_prompt_visible(
                sec_to_lines_source, duration
            )
            stats[src]["with_source_partner"] += 1
            stats[src]["causal_shifted"] += causal_stats["shifted"]
            stats[src]["causal_tail_dropped"] += causal_stats["tail_dropped"]
            stats[src]["causal_collisions_merged"] += causal_stats["collisions_merged"]
            source_partner[qid] = {
                str(tid): line
                for tid, line in sorted(sec_to_lines_source.items())
            }
            if sec_to_lines_visible:
                stats[src]["with_visible_partner"] += 1
                visible_partner[qid] = {
                    str(tid): line
                    for tid, line in sorted(sec_to_lines_visible.items())
                }

    print(
        f"  partner episodes: source={len(source_partner)} "
        f"prompt_visible={len(visible_partner)}",
        file=sys.stderr,
    )
    print("  per-source stats:", file=sys.stderr)
    for s in sorted(stats):
        st = stats[s]
        print(
            f"    {s:<22} total={st['total']:4d}  "
            f"source={st['with_source_partner']:4d}  "
            f"visible={st['with_visible_partner']:4d}  "
            f"active_resolved={st['active_resolved']:4d}  "
            f"unresolved={st['active_unresolved']:4d}  "
            f"shifted={st['causal_shifted']:4d}  "
            f"tail_dropped={st['causal_tail_dropped']:4d}  "
            f"merged={st['causal_collisions_merged']:4d}",
            file=sys.stderr,
        )

    if not source_partner:
        print("ERROR: refusing to write an empty partner source index", file=sys.stderr)
        return 1

    if dry_run:
        print(
            f"[dry-run] would write source={source_out_path}, "
            f"prompt_visible={out_path}, manifest={manifest_out_path}",
            file=sys.stderr,
        )
        return 0

    visible_content = _json_bytes(visible_partner)
    source_content = _json_bytes(source_partner)
    manifest = {
        "contract": PEER_TIMING_CONTRACT,
        "causal_delay_seconds": PEER_VISIBILITY_DELAY_SECONDS,
        "inputs": [str(Path(path)) for path in rl_files],
        "tracks": {
            "source": _track_summary(
                source_partner, source_out_path, source_content
            ),
            "prompt_visible": _track_summary(
                visible_partner, out_path, visible_content
            ),
        },
    }
    manifest_content = _json_bytes(manifest)

    with staged_outputs(source_out_path, out_path, manifest_out_path) as staged:
        for path, content in zip(staged, (source_content, visible_content, manifest_content)):
            path.write_bytes(content)

    for path in (source_out_path, out_path, manifest_out_path):
        print(f"  wrote {path} ({path.stat().st_size:,} bytes)", file=sys.stderr)
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data-root", type=Path, required=True)
    ap.add_argument("--annotation-root", type=Path, required=True,
                    help="Standard-format source root (same layout as --standard-root).")
    ap.add_argument("--rl-files", nargs="+", type=Path, required=True,
                    help="RL episode JSONL files (e.g. train.jsonl) to build partner text for.")
    ap.add_argument("--out", type=Path, required=True,
                    help="Output prompt-visible partner_text_per_episode.json path.")
    ap.add_argument("--source-out", type=Path, required=True,
                    help="Output source-time track path.")
    ap.add_argument("--manifest-out", type=Path, required=True,
                    help="Output timing manifest path.")
    ap.add_argument("--awps-max", type=int, default=AWPS_CAP,
                    help="AWPS cap the input episodes are validated against "
                         "(default: %(default)s).")
    ap.add_argument("--dry-run", action="store_true",
                    help="Scan and report without writing.")
    args = ap.parse_args(argv)

    try:
        return build(
            args.rl_files,
            args.out,
            source_out_path=args.source_out,
            manifest_out_path=args.manifest_out,
            data_root=args.data_root.resolve(),
            annotation_root=args.annotation_root.resolve(),
            dry_run=args.dry_run,
            awps_cap=args.awps_max,
        )
    except EpisodeValidationError as exc:
        ap.error(str(exc))


if __name__ == "__main__":
    raise SystemExit(main())
