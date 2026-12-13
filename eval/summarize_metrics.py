#!/usr/bin/env python3
"""Summarize evaluation metrics for evaluated checkpoints (RL or SFT).

For each `*.eval_ref` dir produced by compute_metrics.sh it reports each metric
per setting, as in the paper, then Overall. In-domain clips are grouped into
Solo Commentary, Collaborative Commentary, Guidance and Collaborative
Presentation (Tables 1-2); out-of-domain clips by source: TFT, COA and
EgoExoLearn (Table 4). Only settings present in the eval set are printed.
  F1                          <- pred_reference.jsonl (pooled over 1-s steps;
                                 clips without reference speech excluded)
  LiveU  FinalQ               <- judges/llm_score_{liveu,finalq}_*.jsonl
  MM-TrajQ                    <- judges/llm_score_mm_trajq_*.jsonl
                                 (per-row "mm_trajq_score")
  Overlength (%)              <- pred_reference.jsonl (Table 3: percentage of
                                 speaking steps over 6 words)
  P  R                        <- precision / recall behind F1 (not in the paper)

Usage:
  python eval/summarize_metrics.py <dir> [dir ...]          # eval dir(s) or run dir(s)
  python eval/summarize_metrics.py <dir> --csv out.csv     # also dump CSV
Each <dir> is either
  * an eval dir written by compute_metrics.sh (`*.eval_ref` by default, or any
    dir holding a pred_reference.jsonl),
  * a `*streaming_eval_<timestamp>` dir written by eval/scripts/run_eval_parallel.sh
    (Overall F1/P/R only, from the shard aggregates, until compute_metrics.sh
    has produced its .eval_ref), or
  * any parent dir (e.g. a run dir holding checkpoints), searched recursively
    for the two kinds above.
"""
import sys, os, re, glob, json, math, statistics, argparse

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from proactvl.metrics.f1_only import calculate_overlap_single, prf  # noqa: E402
from proactvl.metrics.reference_schema import FINALQ_KEYS, LIVEU_KEYS  # noqa: E402
from proactvl.metrics.task_type import REPORT_GROUPS, report_group  # noqa: E402
from proactvl.utils.silence import is_silent_text as is_silent  # noqa: E402

COLS = ["F1", "LiveU", "FinalQ", "MM-TrajQ", "Overlength (%)", "P", "R"]
OVERALL = "Overall"
TASKS = list(REPORT_GROUPS)

LENGTH_WORD_LIMIT = 6


def _latest(paths):
    """Most recently modified of ``paths`` (None if empty). Several candidates
    mean an earlier run with a different MODEL_ID wrote into the same dir; warn
    so a stale file is not mistaken for the current result."""
    if not paths:
        return None
    ordered = sorted(paths, key=lambda p: (os.path.getmtime(p), p), reverse=True)
    if len(ordered) > 1:
        print(f"[summarize_metrics] WARNING: {len(ordered)} candidates, using the "
              f"newest {ordered[0]}; ignoring {', '.join(ordered[1:])}",
              file=sys.stderr)
    return ordered[0]


def empty_metrics():
    return {c: None for c in COLS}


def _reference_key(row):
    """Clip key of a pred_reference.jsonl row: (video_id, begin, end, dataset, idx)."""
    required = ("video_id", "begin", "end", "dataset_name", "idx")
    missing = [key for key in required if row.get(key) is None]
    if missing:
        raise ValueError(f"missing required fields {missing}")
    video_id = os.path.basename(str(row["video_id"]).strip())
    if not video_id:
        raise ValueError("empty video_id")
    try:
        begin = int(row["begin"])
        end = int(row["end"])
        idx = int(row["idx"])
    except (TypeError, ValueError) as exc:
        raise ValueError("begin/end/idx must be integers") from exc
    return video_id, begin, end, str(row["dataset_name"]).strip().lower(), idx


def _load_reference_index(path):
    """pred_reference.jsonl rows keyed by ``_reference_key``; raises on
    malformed or duplicate rows."""
    rows = {}
    with open(path, encoding="utf-8") as fh:
        for line_number, line in enumerate(fh, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{line_number}: invalid JSON: {exc}") from exc
            if not isinstance(row, dict):
                raise ValueError(f"{path}:{line_number}: expected a JSON object")
            try:
                key = _reference_key(row)
            except ValueError as exc:
                raise ValueError(f"{path}:{line_number}: {exc}") from exc
            if key in rows:
                raise ValueError(f"{path}:{line_number}: duplicate reference key {key}")
            rows[key] = row
    return rows


def overlength_rates(eval_dir):
    """Overlength (percentage of speaking steps over the word limit) by setting
    and overall.

    Word counts are whitespace tokens, approximating the RL reward's per-frame
    length trigger (which also charges extra words for mid-text ellipses).
    """
    pred_path = os.path.join(eval_dir, "pred_reference.jsonl")
    if not os.path.isfile(pred_path):
        return {}

    counts = {task: [] for task in TASKS + [OVERALL]}
    for key, row in _load_reference_index(pred_path).items():
        pred = row.get("pred")
        if not isinstance(pred, dict):
            raise ValueError(f"prediction reference {key} pred must be an object")
        task = report_group(row.get("tag"), row.get("dataset_name"))
        for text in pred.values():
            if text is not None and not isinstance(text, str):
                raise ValueError(f"prediction reference {key} pred text must be a string")
            if is_silent(text):
                continue
            word_count = len((text or "").split())
            counts[OVERALL].append(word_count)
            if task:
                counts[task].append(word_count)

    return {
        task: 100.0 * sum(value > LENGTH_WORD_LIMIT for value in values) / len(values)
        for task, values in counts.items()
        if values
    }


def overlap_by_group(eval_dir):
    """{setting: (P, R, F1)} plus Overall, pooled over the 1-s steps of
    pred_reference.jsonl with the rules of ``proactvl.metrics.f1_only``
    (clips without reference speech are excluded)."""
    pred_path = os.path.join(eval_dir, "pred_reference.jsonl")
    if not os.path.isfile(pred_path):
        return {}
    sums = {}
    for row in _load_reference_index(pred_path).values():
        metric = calculate_overlap_single(row)
        if not metric:
            continue
        task = report_group(row.get("tag"), row.get("dataset_name"))
        for key in (task, OVERALL):
            if key is None:
                continue
            acc = sums.setdefault(key, [0, 0, 0])
            acc[0] += metric["tp"]
            acc[1] += metric["predict_count"]
            acc[2] += metric["label_count"]
    return {key: prf(*acc) for key, acc in sums.items()}


def step_id(eval_dir):
    """(sort key, label) from the first .../global_step_N or .../checkpoint-N
    path part; otherwise (10**9, name of the checkpoint dir holding the eval,
    i.e. the parent dir, or the grandparent for an eval_ref inside a
    streaming_eval dir)."""
    for part in eval_dir.split(os.sep):
        m = re.search(r"(?:global_step_|checkpoint-)(\d+)", part)
        if m:
            return int(m.group(1)), part
    parent = os.path.dirname(eval_dir)
    if STREAMING_EVAL_DIR_RE.search(os.path.basename(parent)):
        parent = os.path.dirname(parent)
    return 10**9, os.path.basename(parent)


def _mean_of_subscores(subkeys):
    """Row-value function: mean of the numeric ``subkeys`` of a score dict
    (None if it has none)."""
    def value(score):
        scores = [score[k] for k in subkeys
                  if isinstance((score or {}).get(k), (int, float))]
        return statistics.mean(scores) if scores else None
    return value


def _finite_scalar(score):
    """Row-value function: the score if it is a finite number, else None."""
    return score if isinstance(score, (int, float)) and math.isfinite(score) else None


def judge_avgs(eval_dir, kind, score_field, row_value):
    """Mean per-row judge value by task and overall, from the newest
    ``judges/llm_score_<kind>_*.jsonl``; rows where ``row_value`` returns None
    (missing or unparsable scores) are skipped."""
    f = _latest(glob.glob(f"{eval_dir}/judges/llm_score_{kind}_*.jsonl"))
    if not f:
        return {}
    vals = {task: [] for task in TASKS + [OVERALL]}
    with open(f, encoding="utf-8") as fh:
        for line_num, line in enumerate(fh, 1):
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{f}:{line_num}: invalid JSON ({exc.msg})") from exc
            value = row_value(row.get(score_field))
            if value is None:
                continue
            vals[OVERALL].append(value)
            task = report_group(row.get("tag"), row.get("dataset_name"))
            if task:
                vals[task].append(value)
    return {task: statistics.mean(task_vals) for task, task_vals in vals.items() if task_vals}


def sample_f1(eval_dir):
    """(P, R, F1) pooled over the tp/fp/fn of the streaming_eval.shard*.json
    aggregates, or None when the shards hold no speaking steps."""
    tp = fp = fn = 0
    for s in glob.glob(f"{eval_dir}/streaming_eval.shard*.json"):
        try:
            with open(s, encoding="utf-8") as fh:
                agg = json.load(fh).get("aggregate") or {}
        except (OSError, json.JSONDecodeError):
            continue
        if all(isinstance(agg.get(k), int) for k in ("tp", "fp", "fn")):
            tp += agg["tp"]; fp += agg["fp"]; fn += agg["fn"]
    if not tp + fp + fn:
        return None
    return prf(tp, tp + fp, tp + fn)


def collect(eval_dir):
    metrics = {task: empty_metrics() for task in TASKS + [OVERALL]}

    overlap = overlap_by_group(eval_dir)
    if not overlap and (s := sample_f1(eval_dir)):
        overlap = {OVERALL: s}
    for task, (p, r, f1) in overlap.items():
        metrics[task].update({"F1": f1, "P": p, "R": r})

    for task, value in overlength_rates(eval_dir).items():
        metrics[task]["Overlength (%)"] = value

    for kind, score_field, row_value, col in (
        ("liveu", "liveu_score", _mean_of_subscores(LIVEU_KEYS), "LiveU"),
        ("finalq", "finalq_score", _mean_of_subscores(FINALQ_KEYS), "FinalQ"),
        ("mm_trajq", "mm_trajq_score", _finite_scalar, "MM-TrajQ"),
    ):
        for task, value in judge_avgs(eval_dir, kind, score_field, row_value).items():
            metrics[task][col] = value
    return metrics


STREAMING_EVAL_DIR_RE = re.compile(r"(?:^|__)streaming_eval_\d{8}_\d{6}$")


def _is_streaming_eval_dir(path):
    """Output dir of eval/scripts/run_eval_parallel.sh:
    ${CKPT}/streaming_eval_<ts> or ${EVAL_ROOT}/<label>__streaming_eval_<ts>."""
    return os.path.isdir(path) and bool(STREAMING_EVAL_DIR_RE.search(os.path.basename(path)))


def _is_eval_dir(path):
    """Output dir of compute_metrics.sh: `*.eval_ref`, or any dir with a pred_reference.jsonl."""
    return os.path.isdir(path) and (
        path.endswith(".eval_ref")
        or os.path.isfile(os.path.join(path, "pred_reference.jsonl"))
    )


def _source_streaming_dir(eval_ref):
    """The streaming_eval dir a compute_metrics.sh ``*.eval_ref`` was computed
    from: OUT_DIR defaults to ``<PREDICTIONS minus .json/.jsonl>.eval_ref``, so
    it is ``<dir>.eval_ref`` for PREDICTIONS=<dir> and lives inside the
    streaming dir for PREDICTIONS=<dir>/streaming_eval.shard<g>.json."""
    sibling = eval_ref[: -len(".eval_ref")]
    if _is_streaming_eval_dir(sibling):
        return sibling
    parent = os.path.dirname(eval_ref)
    if _is_streaming_eval_dir(parent):
        return parent
    return None


def eval_set_name(eval_dir):
    """Stem of the eval JSONL (e.g. ``test_ood``) recorded as ``"jsonl"`` in
    the shard outputs' ``config`` block, or None if it cannot be found."""
    candidates = [eval_dir]
    if eval_dir.endswith(".eval_ref"):
        src = _source_streaming_dir(eval_dir)
        if src:
            candidates.append(src)
    for d in candidates:
        for shard in sorted(glob.glob(f"{d}/streaming_eval.shard*.json")):
            try:
                with open(shard, encoding="utf-8") as fh:
                    jsonl = (json.load(fh).get("config") or {}).get("jsonl")
            except (OSError, json.JSONDecodeError, AttributeError):
                continue
            if isinstance(jsonl, str) and jsonl:
                return os.path.splitext(os.path.basename(jsonl))[0]
    return None


def gather(run_dirs):
    """One ``(run, step, label, metrics)`` row per eval dir, from eval dirs
    given directly or found under the given dirs. Rows are keyed by the eval
    dir's real path, so evals of different runs, checkpoints or eval sets never
    overwrite each other. A ``*.eval_ref`` supersedes the streaming_eval dir it
    was computed from (see `_source_streaming_dir`).

    ``run`` is the eval dir relative to the common parent of all rows, and
    ``label`` is the checkpoint label plus ``:<eval set>`` when the eval JSONL
    is recorded in the shard outputs."""
    found = {}  # realpath -> is_eval_ref
    for run in run_dirs:
        run = run.rstrip("/") or "/"
        if _is_eval_dir(run) or _is_streaming_eval_dir(run):
            found[os.path.realpath(run)] = not _is_streaming_eval_dir(run)
            continue
        for ed in glob.glob(f"{run}/**/*.eval_ref", recursive=True):
            if os.path.isdir(ed):
                found[os.path.realpath(ed)] = True
        for ed in glob.glob(f"{run}/**/*streaming_eval_*", recursive=True):
            if _is_streaming_eval_dir(ed):
                found.setdefault(os.path.realpath(ed), False)

    superseded = set()
    for path, is_ref in found.items():
        if is_ref and path.endswith(".eval_ref"):
            src = _source_streaming_dir(path)
            if src:
                superseded.add(src)
    paths = [p for p, is_ref in found.items() if is_ref or p not in superseded]
    if not paths:
        return []

    common = os.path.commonpath([os.path.dirname(p) for p in paths])
    rows = []
    for path in paths:
        sid, label = step_id(path)
        eval_set = eval_set_name(path)
        if eval_set:
            label = f"{label}:{eval_set}"
        rel = os.path.relpath(path, common)
        rows.append((rel, sid, label, collect(path)))
    rows.sort(key=lambda r: (os.path.dirname(r[0]).split(os.sep)[0], r[1], r[0]))
    return rows


def _present(metrics):
    """Settings with at least one metric, in paper order, then Overall."""
    return [task for task in TASKS if any(v is not None for v in metrics[task].values())] + [OVERALL]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+",
                    help="*.eval_ref dir(s), streaming_eval_<ts> dir(s), or "
                         "parent dirs to search recursively")
    ap.add_argument("--csv")
    a = ap.parse_args()
    rows = gather(a.runs)
    if not rows:
        print("no eval dirs (*.eval_ref or streaming_eval_<ts>) found",
              file=sys.stderr)
        sys.exit(1)
    fmt = {
        "F1": 4, "P": 4, "R": 4, "LiveU": 2, "FinalQ": 2, "MM-TrajQ": 2,
        "Overlength (%)": 2,
    }
    print("\t".join(["run", "ckpt", "setting", *COLS]))
    for run, _sid, label, metrics in rows:
        for task in _present(metrics):
            m = metrics[task]
            cells = [f"{m[c]:.{fmt[c]}f}" if isinstance(m[c], (int, float)) else "" for c in COLS]
            print("\t".join([run, label, task, *cells]))
    if a.csv:
        with open(a.csv, "w") as fh:
            fh.write("run,ckpt,setting," + ",".join(COLS) + "\n")
            for run, _s, label, metrics in rows:
                for task in _present(metrics):
                    m = metrics[task]
                    fh.write(f"{run},{label},{task}," + ",".join(
                        "" if m[c] is None else f"{m[c]:.6f}" for c in COLS) + "\n")
        print(f"\nCSV -> {a.csv}", file=sys.stderr)


if __name__ == "__main__":
    main()
