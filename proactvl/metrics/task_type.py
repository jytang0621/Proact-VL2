"""Task-type taxonomy shared by the evaluation judges, the RL reward, the
talkativeness labels, and ``eval/summarize_metrics.py``.

Three coarse task types drive prompt selection for LiveU (`llm_score.py`),
FinalQ (`finalq_prompts.py`) and MM-TrajQ (`mm_trajq_judge.py`,
`mm_trajq_eval_prompts.py`, and the RL reward):

  * commentary — live streaming commentary (gaming, esports, sports). Includes
                 solo and multi-commentator sub-modes.
  * guidance   — first-person instructional assistance (cooking, repair,
                 assembly, in-game tutorial). Driven by [USER] questions.
  * slidecast  — two hosts co-presenting a slide deck (synth_slidecast).
                 Slide-anchored, lecture-style narration. Its string value is
                 ``"ppt_podcast"``, which the LiveU prompt shows to the judge.

Resolution is `tag` → `dataset_name` → fallback `"commentary"`
(``normalize_task_type``). ``report_category`` gives the four in-domain
reporting settings of the paper (Tables 1-2) instead, and ``report_group``
adds the per-source out-of-domain columns of Table 4; both are used by
``eval/summarize_metrics.py``. The dataset groups come
from ``data_pipeline.rl.source_contract``.
"""

from __future__ import annotations

import re
from typing import Optional

from data_pipeline.rl.source_contract import (
    GUIDANCE,
    MULTI_COMMENTARY,
    OOD_SOURCES,
    SLIDECAST,
    SOLO_COMMENTARY,
    SOURCES_BY_CLASS,
)


SOLO_COMMENTARY_DATASETS = frozenset(SOURCES_BY_CLASS[SOLO_COMMENTARY])
MULTI_COMMENTARY_DATASETS = frozenset(SOURCES_BY_CLASS[MULTI_COMMENTARY])
COMMENTARY_DATASETS = SOLO_COMMENTARY_DATASETS | MULTI_COMMENTARY_DATASETS
GUIDANCE_DATASETS = frozenset(SOURCES_BY_CLASS[GUIDANCE])
SLIDECAST_DATASETS = frozenset(SOURCES_BY_CLASS[SLIDECAST])


TASK_COMMENTARY = "commentary"
TASK_GUIDANCE = "guidance"
TASK_SLIDECAST = "ppt_podcast"


def normalize_task_type(tag: Optional[str] = None,
                        dataset_name: Optional[str] = None) -> str:
    """Map a (tag, dataset_name) pair to one of the three task types.

    Priority: explicit tag wording > dataset_name lookup > default "commentary".
    Release tags are "Solo commentators", "Multiple commentators", "Guidance"
    and "Slidecast hosts" / "Slidecast"; raw task strings such as
    "commentary" / "guidance" / "slidecast" are accepted too.
    """
    t = (tag or "").strip().lower()
    if t:
        if "guidance" in t or t == "guide":
            return TASK_GUIDANCE
        if "podcast" in t or "ppt" in t or "slide" in t:
            return TASK_SLIDECAST
        if ("commentator" in t or "commentary" in t
                or t in {"solo", "multi", "multiple"}):
            return TASK_COMMENTARY

    d = (dataset_name or "").strip().lower()
    if d in SLIDECAST_DATASETS:
        return TASK_SLIDECAST
    if d in GUIDANCE_DATASETS:
        return TASK_GUIDANCE
    if d in COMMENTARY_DATASETS:
        return TASK_COMMENTARY

    return TASK_COMMENTARY


# Reporting settings, named as in the paper.
REPORT_SOLO_COMMENTARY = "Solo Commentary"
REPORT_COLLAB_COMMENTARY = "Collaborative Commentary"
REPORT_GUIDANCE = "Guidance"
REPORT_COLLAB_PRESENTATION = "Collaborative Presentation"
IN_DOMAIN_REPORT_CATEGORIES = (
    REPORT_SOLO_COMMENTARY,
    REPORT_COLLAB_COMMENTARY,
    REPORT_GUIDANCE,
    REPORT_COLLAB_PRESENTATION,
)
# Out-of-domain sources, reported one column each (paper Table 4).
OOD_REPORT_NAMES = {"tft": "TFT", "coa": "COA", "egoexolearn": "EgoExoLearn"}
assert set(OOD_REPORT_NAMES) == set(OOD_SOURCES)
REPORT_GROUPS = IN_DOMAIN_REPORT_CATEGORIES + tuple(OOD_REPORT_NAMES[s] for s in OOD_SOURCES)


def report_category(tag, dataset_name=None) -> Optional[str]:
    """One of the paper's in-domain settings ``IN_DOMAIN_REPORT_CATEGORIES``
    (Solo Commentary, Collaborative Commentary, Guidance, Collaborative
    Presentation), or None if neither ``tag`` nor ``dataset_name`` identifies
    one.

    Unlike ``normalize_task_type`` this splits solo / multi (collaborative)
    commentary and has no default. Without ``dataset_name`` the tag itself is
    also looked up as a dataset name.
    """
    raw_tag = str(tag or "").strip().lower()
    words = re.sub(r"[_-]+", " ", raw_tag)
    if "guidance" in words:
        return REPORT_GUIDANCE
    if any(x in words for x in ("slide", "podcast", "ppt")):
        return REPORT_COLLAB_PRESENTATION
    if "multi" in words:
        return REPORT_COLLAB_COMMENTARY
    if "solo" in words or "commentar" in words:
        return REPORT_SOLO_COMMENTARY

    dataset = str(dataset_name or raw_tag).strip().lower()
    if dataset in MULTI_COMMENTARY_DATASETS:
        return REPORT_COLLAB_COMMENTARY
    if dataset in GUIDANCE_DATASETS:
        return REPORT_GUIDANCE
    if dataset in SLIDECAST_DATASETS:
        return REPORT_COLLAB_PRESENTATION
    if dataset in SOLO_COMMENTARY_DATASETS:
        return REPORT_SOLO_COMMENTARY
    return None


def report_group(tag, dataset_name=None) -> Optional[str]:
    """Reporting column of one clip, as in the paper: the out-of-domain source
    name (TFT, COA, EgoExoLearn; Table 4) for an OOD clip, otherwise its
    in-domain setting (``report_category``; Tables 1-2)."""
    dataset = str(dataset_name or "").strip().lower()
    if dataset in OOD_REPORT_NAMES:
        return OOD_REPORT_NAMES[dataset]
    return report_category(tag, dataset_name)
