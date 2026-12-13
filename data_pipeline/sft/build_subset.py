"""Select the SFT train subset from ``<ann-dir>/<source>_final_train.jsonl``.

Steps
=====
1. **Load and filter.** Only sources in the ``--quota`` table are read
   (``--target-train`` rescales the quotas). Clips whose video
   (``canonical_video_uid``) appears in an ``--exclude-jsonl`` file are
   dropped, then clips with any 1-second wps >
   ``--max-wps`` (default 6), fewer than ``--min-active-seconds`` active
   seconds (default 3), or a history longer than ``--max-history-chars``
   (default 4000). Clips are deduplicated globally by (video_path,
   video_begin, video_end); the first clip in file order that passes these
   filters wins, so multi-speaker sources keep one speaker per clip window.
   ``clip_builder.split_clips`` writes clips grouped by active-rate band,
   lowest first, so the kept speaker is the one in the lowest band that
   passes the filters (within a band, the first in the record's ``speakers``).
2. **Stratified train selection** per source over 8 cells
   (silence bucket x density bucket):
   - silence buckets: [0, 0.3), [0.3, 0.6), [0.6, 0.9), [0.9, 1.0]
   - density buckets: clip-mean wps < 2 vs >= 2
   The source quota is split equally across cells. Each cell takes its
   highest quality_score clips; quota left by underfilled cells goes to the
   best remaining clips across the source's cells. quality_score combines
   density_match (mean wps in [1, 4]), transition_richness (silent/active
   flips per second), text_diversity (unique / total lowercased tokens),
   not_extreme (silent_rate in (0.05, 0.95)) and has_history.
3. **Padding.** A source still below its quota is padded by resampling its
   own selected clips (seeded by ``--seed``).
4. **Silence balancing.** Whole clips are removed from the extreme end
   (lowest or highest silent_rate) until the pooled silent-second rate is
   within 0.50 +/- 0.05.

Output
======
- ``<out_dir>/sft_train_<N>k.jsonl``  training subset (N = round(rows / 1000);
  ``sft_train_<rows>.jsonl`` below 1000 rows); other ``sft_train_*.jsonl``
  files in ``<out_dir>`` are removed
- ``<out_dir>/sft_audit.csv``         per-(dataset, bucket) audit
  (``selected``: clips taken from the cell before leftover quota is
  redistributed; ``source_selected_total``: the source's selection after stratified
  sampling, before padding and silence balancing)
- ``<out_dir>/sft_quality.csv``       clip-level quality stats

Every JSONL row is the clip record plus ``_sft`` statistics (dataset,
silent_rate, mean_wps, max_wps, transitions, quality_score).
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

from data_pipeline.common.files import iter_jsonl, staged_outputs, write_jsonl
from data_pipeline.common.text import AWPS_CAP, WORD_RE, spread_words, turn_seconds, word_count
from data_pipeline.rl.episode_adapter import HISTORY_MAX_CHARS
from data_pipeline.rl.stages.build_rl_unique_candidate_pool import canonical_video_uid
from proactvl.utils.silence import is_silent_text


SILENCE_BUCKETS = [
    (0.0, 0.3),
    (0.3, 0.6),
    (0.6, 0.9),
    (0.9, 1.0001),
]
DENSITY_BUCKETS = [(0.0, 2.0), (2.0, 9999.0)]

SILENT_BALANCE_TARGET = 0.50
SILENT_BALANCE_TOL = 0.05


@dataclass
class ClipStats:
    record: dict
    dataset: str
    clip_len: int
    active_sec: int
    silent_sec: int
    silent_rate: float
    mean_wps: float
    max_wps: int
    transitions: int
    history_chars: int
    text_diversity: float
    quality_score: float
    dedup_key: str


def compute_stats(record: dict, dataset: str) -> ClipStats | None:
    """Compute the selection statistics of an SFT-schema clip (``None`` if it is empty).

    Only non-silent assistant annotations count; their words are spread
    evenly over their seconds.
    """
    begin = int(record.get("video_begin", 0))
    end = int(record.get("video_end", begin))
    clip_len = end - begin
    if clip_len <= 0:
        return None

    seconds_wps = [0] * clip_len
    seconds_silent = [True] * clip_len
    text_tokens: list[str] = []
    for seg in record.get("annotations", []):
        if seg.get("role") != "assistant":
            continue
        text = seg.get("text", "")
        seg_start = float(seg.get("start", begin))
        s, duration = turn_seconds(seg_start, seg.get("end", seg_start + 1))
        if is_silent_text(text):
            continue
        spread_words(seconds_wps, begin, s, duration, word_count(text))
        for sec in range(s, s + duration):
            if 0 <= sec - begin < clip_len:
                seconds_silent[sec - begin] = False
        text_tokens.extend(t.lower() for t in WORD_RE.findall(text))

    silent_sec = sum(1 for v in seconds_silent if v)
    active_sec = clip_len - silent_sec
    silent_rate = silent_sec / clip_len
    mean_wps = sum(seconds_wps) / clip_len
    max_wps = max(seconds_wps) if seconds_wps else 0
    transitions = sum(
        1 for i in range(1, clip_len) if seconds_silent[i] != seconds_silent[i - 1]
    )
    history = record.get("history") or ""
    history_chars = len(history)
    diversity = (
        len(set(text_tokens)) / len(text_tokens) if text_tokens else 0.0
    )

    density_match = 1.0 if 1.0 <= mean_wps <= 4.0 else 0.0
    transition_norm = transitions / max(clip_len, 1)
    not_extreme = 1.0 if 0.05 < silent_rate < 0.95 else 0.0
    has_history = 1.0 if history_chars > 0 else 0.0
    quality_score = (
        0.30 * density_match
        + 0.25 * min(transition_norm * 6, 1.0)
        + 0.20 * diversity
        + 0.15 * not_extreme
        + 0.10 * has_history
    )

    dedup_key = (
        f"{record.get('video_path')}|{begin}|{end}"
    )

    return ClipStats(
        record=record,
        dataset=dataset,
        clip_len=clip_len,
        active_sec=active_sec,
        silent_sec=silent_sec,
        silent_rate=silent_rate,
        mean_wps=mean_wps,
        max_wps=max_wps,
        transitions=transitions,
        history_chars=history_chars,
        text_diversity=diversity,
        quality_score=quality_score,
        dedup_key=dedup_key,
    )


def bucket_index(value: float, buckets: list[tuple[float, float]]) -> int:
    for i, (lo, hi) in enumerate(buckets):
        if lo <= value < hi:
            return i
    return len(buckets) - 1


def hard_filter_reason(s: ClipStats, max_wps_cap: int, min_active: int, max_history_chars: int) -> str | None:
    """Return why the clip fails a hard filter, or ``None`` if it passes."""
    if s.max_wps > max_wps_cap:
        return f"max_wps>{max_wps_cap}"
    if s.active_sec < min_active:
        return f"active<{min_active}"
    if s.history_chars > max_history_chars:
        return "history_overflow"
    return None


def infer_dataset_name(path: Path) -> str:
    return path.stem.removesuffix("_final_train")


def deterministic_rank(key: str) -> int:
    return int(hashlib.md5(key.encode("utf-8")).hexdigest(), 16)


def allocate_quota(total: int, n_cells: int) -> list[int]:
    base = total // n_cells
    rem = total - base * n_cells
    return [base + (1 if i < rem else 0) for i in range(n_cells)]


def select_for_dataset(
    pool: list[ClipStats],
    quota: int,
) -> tuple[list[ClipStats], dict]:
    """Stratified selection within one dataset by (silence x density) cells."""
    cells: dict[tuple[int, int], list[ClipStats]] = defaultdict(list)
    for s in pool:
        si = bucket_index(s.silent_rate, SILENCE_BUCKETS)
        di = bucket_index(s.mean_wps, DENSITY_BUCKETS)
        cells[(si, di)].append(s)

    n_cells = len(SILENCE_BUCKETS) * len(DENSITY_BUCKETS)
    cell_keys = [(si, di) for si in range(len(SILENCE_BUCKETS)) for di in range(len(DENSITY_BUCKETS))]
    quotas = dict(zip(cell_keys, allocate_quota(quota, n_cells)))

    selected: list[ClipStats] = []
    audit_rows: list[dict] = []

    leftovers = 0
    short_cells: list[tuple[int, int]] = []
    for k in cell_keys:
        bucket = cells.get(k, [])
        bucket.sort(key=lambda s: (-s.quality_score, deterministic_rank(s.dedup_key)))
        q = quotas[k]
        take = bucket[:q]
        selected.extend(take)
        diff = q - len(take)
        if diff > 0:
            leftovers += diff
            short_cells.append(k)
        audit_rows.append({
            "silence_bucket": k[0],
            "density_bucket": k[1],
            "available": len(bucket),
            "quota": q,
            "selected": len(take),
        })

    if leftovers > 0:
        donors = []
        for k in cell_keys:
            bucket = cells.get(k, [])
            taken_count = quotas[k]
            extra = bucket[taken_count:]
            donors.extend(extra)
        donors.sort(key=lambda s: (-s.quality_score, deterministic_rank(s.dedup_key)))
        for s in donors:
            if leftovers <= 0:
                break
            selected.append(s)
            leftovers -= 1

    for row in audit_rows:
        row["source_selected_total"] = len(selected)

    return selected, {
        "audit_rows": audit_rows,
        "pool_size": len(pool),
    }


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--ann-dir", type=Path, required=True,
                   help="Directory containing <dataset>_final_train.jsonl files.")
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument(
        "--exclude-jsonl",
        type=Path,
        action="append",
        default=[],
        help="JSONL (RL- or SFT-schema, e.g. externally held-out data) whose videos "
             "must not be used for SFT (repeatable). No file is excluded implicitly.",
    )
    p.add_argument(
        "--target-train", type=int,
        help="Total train size (default: sum of the explicit per-dataset quotas).",
    )
    p.add_argument(
        "--quota", required=True,
        help="JSON object containing the complete per-dataset train quota table.",
    )
    p.add_argument(
        "--require-all-train-sources",
        action="store_true",
        help="Fail unless every quota source remains represented in final train output.",
    )
    p.add_argument("--max-wps", type=int, default=AWPS_CAP)
    p.add_argument("--min-active-seconds", type=int, default=3)
    p.add_argument("--max-history-chars", type=int, default=HISTORY_MAX_CHARS)
    p.add_argument("--seed", type=int, default=42,
                   help="Seed for padding under-filled sources by resampling.")
    p.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate inputs and print the publication plan without writing anything.",
    )
    return p.parse_args()


def load_train_pool(
    ann_dir: Path,
    quotas: dict,
    args: argparse.Namespace,
    seen_global: set[str],
    drop_reasons: Counter,
    forbidden_uids: set[str] | None = None,
) -> dict[str, list[ClipStats]]:
    """Load + filter all clips from <ann_dir>/<ds>_final_train.jsonl per dataset.

    Updates seen_global with kept dedup_keys. Drops are accumulated into
    drop_reasons under keys like 'train:max_wps>6'.

    ``forbidden_uids`` (optional) holds the ``canonical_video_uid`` of every
    video in the ``--exclude-jsonl`` files; clips of those videos are skipped."""
    out: dict[str, list[ClipStats]] = defaultdict(list)
    for path in sorted(ann_dir.glob("*_final_train.jsonl")):
        ds = infer_dataset_name(path)
        if ds not in quotas:
            print(f"[skip] {ds}:train not in quota table")
            continue
        for record in iter_jsonl(path):
            if forbidden_uids and canonical_video_uid(record, sft=True) in forbidden_uids:
                drop_reasons["train:excluded_video"] += 1
                continue
            stats = compute_stats(record, ds)
            if stats is None:
                drop_reasons["train:zero_clip_len"] += 1
                continue
            if stats.dedup_key in seen_global:
                drop_reasons["train:duplicate"] += 1
                continue
            reason = hard_filter_reason(
                stats,
                args.max_wps,
                args.min_active_seconds,
                args.max_history_chars,
            )
            if reason is not None:
                drop_reasons[f"train:{reason}"] += 1
                continue
            seen_global.add(stats.dedup_key)
            out[ds].append(stats)
    return out


def serialize_clip(s: ClipStats, ds: str) -> dict:
    r = s.record
    return {**r, "_sft": {
        "dataset": ds,
        "silent_rate": round(s.silent_rate, 4),
        "mean_wps": round(s.mean_wps, 3),
        "max_wps": s.max_wps,
        "transitions": s.transitions,
        "quality_score": round(s.quality_score, 4),
    }}


def collect_forbidden_uids(exclude_jsonl: Iterable[Path]) -> set[str]:
    """Return the ``canonical_video_uid`` of every video in the exclusion files.

    Rows may be RL- or SFT-schema (SFT when they carry ``_sft`` statistics).
    SFT uses none of these videos.
    """
    forbidden: set[str] = set()
    for path in exclude_jsonl:
        if not path.is_file():
            raise FileNotFoundError(f"--exclude-jsonl file not found: {path}")
        for r in iter_jsonl(path):
            if r.get("video_path"):
                forbidden.add(canonical_video_uid(r, sft=isinstance(r.get("_sft"), dict)))
    return forbidden


def resolve_train_quotas(quota_json: str) -> dict[str, int]:
    try:
        parsed = json.loads(quota_json)
    except json.JSONDecodeError as exc:
        raise ValueError(f"--quota must be valid JSON: {exc.msg}") from exc
    if not isinstance(parsed, dict) or not parsed:
        raise ValueError("--quota must be a non-empty JSON object")

    quotas: dict[str, int] = {}
    for dataset, quota in parsed.items():
        if not isinstance(dataset, str) or not dataset.strip():
            raise ValueError("--quota dataset names must be non-empty strings")
        if isinstance(quota, bool) or not isinstance(quota, int) or quota <= 0:
            raise ValueError(
                f"--quota for {dataset!r} must be a positive integer"
            )
        quotas[dataset] = quota
    return quotas


def rescale_quotas(quotas: dict[str, int], target: int) -> dict[str, int]:
    """Scale ``quotas`` to sum exactly to ``target`` (largest remainder, at
    least one clip per source; ties go to the earlier source)."""
    total = sum(quotas.values())
    floors = {k: max(1, (v * target) // total) for k, v in quotas.items()}
    remaining = target - sum(floors.values())
    order = sorted(
        quotas,
        key=lambda k: (-((quotas[k] * target) % total), list(quotas).index(k)),
    )
    if remaining > 0:
        for key in order[:remaining]:
            floors[key] += 1
    while remaining < 0:
        # Raising sources to the one-clip minimum overshot; take the excess
        # from the largest quotas.
        key = max((k for k in floors if floors[k] > 1), key=lambda k: floors[k])
        floors[key] -= 1
        remaining += 1
    return floors


def main() -> None:
    args = parse_args()

    train_quotas = resolve_train_quotas(args.quota)
    raw_total = sum(train_quotas.values())
    target_train = args.target_train if args.target_train is not None else raw_total
    if target_train < len(train_quotas):
        raise ValueError(
            f"--target-train must be at least {len(train_quotas)} (one clip per source), "
            f"got {target_train}"
        )
    if raw_total != target_train:
        train_quotas = rescale_quotas(train_quotas, target_train)

    drop_reasons: Counter = Counter()
    seen_global: set[str] = set()

    exclude_paths = [path.resolve() for path in args.exclude_jsonl]
    excluded_uids = collect_forbidden_uids(exclude_paths)
    print(
        f"[forbidden] {len(excluded_uids)} video uids excluded from SFT pool "
        f"(exclude_jsonl={[str(p) for p in exclude_paths]})"
    )

    train_pool = load_train_pool(args.ann_dir, train_quotas, args,
                                 seen_global, drop_reasons,
                                 forbidden_uids=excluded_uids)
    if args.require_all_train_sources:
        missing = sorted(ds for ds in train_quotas if not train_pool.get(ds))
        if missing:
            raise ValueError(
                "No eligible train clips after load/filter for quota sources: "
                + ", ".join(missing)
            )

    train_selected: list[tuple[str, ClipStats]] = []
    audit_payload: list[dict] = []
    quality_payload: list[dict] = []
    missing_after_select: list[str] = []

    for ds, q_train in train_quotas.items():
        pool = train_pool.get(ds, [])
        if not pool:
            print(f"[warn] no train clips for {ds}")
            continue

        chosen, summary = select_for_dataset(pool, q_train)
        if not chosen:
            missing_after_select.append(ds)
        train_selected.extend((ds, s) for s in chosen)

        for row in summary["audit_rows"]:
            audit_payload.append({
                "dataset": ds,
                **row,
                "quota_target": q_train,
                "pool_size": summary["pool_size"],
            })

        for s in chosen:
            quality_payload.append({"dataset": ds,
                                    "video_path": s.record["video_path"],
                                    "video_begin": s.record["video_begin"],
                                    "video_end": s.record["video_end"],
                                    "clip_len": s.clip_len,
                                    "silent_rate": s.silent_rate,
                                    "mean_wps": s.mean_wps,
                                    "max_wps": s.max_wps,
                                    "transitions": s.transitions,
                                    "history_chars": s.history_chars,
                                    "text_diversity": s.text_diversity,
                                    "quality_score": s.quality_score})

        print(f"[{ds}] pool={len(pool)} -> train={len(chosen)}"
              f" (train quota={q_train})")

    if args.require_all_train_sources and missing_after_select:
        raise ValueError(
            "No train clips selected for quota sources: "
            + ", ".join(sorted(missing_after_select))
        )

    rng = random.Random(args.seed)

    by_src_train: dict[str, list[ClipStats]] = defaultdict(list)
    for ds, s in train_selected:
        by_src_train[ds].append(s)

    padded_train: list[tuple[str, ClipStats]] = []
    pad_counts = Counter()
    for ds, q_train in train_quotas.items():
        eps = by_src_train.get(ds, [])
        if not eps:
            continue
        for s in eps:
            padded_train.append((ds, s))
        deficit = q_train - len(eps)
        for _ in range(max(0, deficit)):
            padded_train.append((ds, eps[rng.randrange(len(eps))]))
            pad_counts[ds] += 1

    train_selected = padded_train

    target = SILENT_BALANCE_TARGET
    tol = SILENT_BALANCE_TOL
    idxs = sorted(range(len(train_selected)),
                  key=lambda i: train_selected[i][1].silent_rate)
    sil_tot = sum(s.silent_sec for _, s in train_selected)
    tot = sum(s.clip_len for _, s in train_selected)
    kept_mask = [True] * len(train_selected)
    while idxs and tot > 0:
        cur = sil_tot / tot
        if abs(cur - target) <= tol:
            break
        i = idxs.pop(0 if cur < target else -1)
        kept_mask[i] = False
        _, s = train_selected[i]
        sil_tot -= s.silent_sec
        tot -= s.clip_len
    before = len(train_selected)
    train_selected = [train_selected[i] for i in range(len(train_selected)) if kept_mask[i]]
    print(f"[silent-balance] train {before} -> {len(train_selected)}  "
          f"pooled silent ~ {sil_tot/max(1,tot)*100:.1f}%")

    src_cnt = Counter()
    for ds, s in train_selected:
        src_cnt[ds] += 1
    if args.require_all_train_sources:
        missing = sorted(ds for ds in train_quotas if not src_cnt.get(ds))
        if missing:
            raise ValueError(
                "Final train output is missing quota sources after silent balance: "
                + ", ".join(missing)
            )
    print(f"\n[final train] {len(train_selected)} clips")
    print("[per-source]")
    for ds in sorted(src_cnt, key=lambda d: -src_cnt[d]):
        dup_str = f" (incl. up to {pad_counts[ds]} padded)" if pad_counts[ds] else ""
        print(f"  {ds:24s} {src_cnt[ds]:>5d}{dup_str}")

    n_train = len(train_selected)
    train_label = f"{round(n_train / 1000)}k" if n_train >= 1000 else str(n_train)

    out_train = args.out_dir / f"sft_train_{train_label}.jsonl"
    out_audit = args.out_dir / "sft_audit.csv"
    out_quality = args.out_dir / "sft_quality.csv"
    outputs = (out_train, out_audit, out_quality)

    if args.dry_run:
        print("\n[dry-run] validated inputs; would publish one generation:")
        for output in outputs:
            print(f"  {output}")
    else:
        other_train_outputs = tuple(
            path
            for path in args.out_dir.glob("sft_train_*.jsonl")
            if path != out_train
        )
        with staged_outputs(*outputs, obsolete=other_train_outputs) as staged:
            staged_train, staged_audit, staged_quality = staged
            write_jsonl(
                staged_train,
                (serialize_clip(s, ds) for ds, s in train_selected),
            )

            with staged_audit.open("w", newline="", encoding="utf-8") as h:
                w = csv.DictWriter(h, fieldnames=[
                    "dataset", "silence_bucket", "density_bucket",
                    "available", "quota", "selected",
                    "source_selected_total", "pool_size", "quota_target",
                ])
                w.writeheader()
                for row in audit_payload:
                    w.writerow({k: row.get(k, "") for k in w.fieldnames})

            with staged_quality.open("w", newline="", encoding="utf-8") as h:
                w = csv.DictWriter(h, fieldnames=[
                    "dataset", "video_path", "video_begin", "video_end",
                    "clip_len", "silent_rate", "mean_wps", "max_wps", "transitions",
                    "history_chars", "text_diversity", "quality_score",
                ])
                w.writeheader()
                for row in quality_payload:
                    w.writerow(row)

    print()
    print(f"[done] train: {n_train} -> {out_train}")
    print(f"       audit: {out_audit}")
    print(f"       quality: {out_quality}")
    print()
    print("Drop reasons:")
    for k, v in drop_reasons.most_common():
        print(f"  {k:32s} {v}")


if __name__ == "__main__":
    main()
