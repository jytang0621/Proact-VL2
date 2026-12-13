# Data pipeline

Builds the SFT, RL, and evaluation splits from standard-format annotations.

## Input

One annotation file per source under `SRC`, at the paths in [`rl/source_contract.py`](rl/source_contract.py):

```text
SRC/
  commentary/<Dir>/ann/<source>_standard_format.jsonl   # MLB, Soccer, Street_Fighter, CSGO, Delta_Force,
                                                        # KPL, LOL, PGC, VCT; TFT, COA (OOD)
  guidance/<Dir>/ann/<source>_standard_format.jsonl     # Ego4D, EpicKitchens, HoloAssist, Minecraft;
                                                        # EgoExoLearn (OOD)
  synth_slidecast/ann/synth_slidecast_standard_format.jsonl
```

Each line is one video: `video_path` (relative to `VIDEOS`), `video_begin`, `video_end`, `speakers`, `metadata` (`dataset_name`, `tag`), and `annotations` (`speaker`, `start`, `end`, `text`, optional `query` and `active`). The builders also require:

- `metadata.dataset_name` is the source's name in [`rl/source_contract.py`](rl/source_contract.py), in lowercase: `mlb`, `soccer`, `street_fighter`, `csgo`, `delta_force`, `kpl`, `lol`, `pgc`, `vct`, `ego4d`, `epic_kitchens`, `holoassist`, `minecraft`, `synth_slidecast`, `tft`, `coa`, `egoexolearn`.
- `metadata.tag` is one of `Solo commentators`, `Multiple commentators`, `Guidance`, or `Slidecast hosts` (`Slidecast` is accepted as an alias).
- `speakers` maps each speaker name to an object with a `persona` string.
- Every annotation has a `speaker`.

## Run

```bash
# 1. SFT train split
python -m data_pipeline.sft --source-root SRC --output-root OUT/sft

# 2. RL episodes and evaluation splits (reads the SFT output)
python -m data_pipeline.rl --data-root VIDEOS --standard-root SRC --sft-root OUT/sft --output-root OUT/rl \
  --eval-in-domain-total 2000 --eval-ood-per-source 200
```

`2000` and `200` are the paper's evaluation sizes (OOD sources with fewer usable clips contribute all of them). `--eval-in-domain-total` is split equally over the four interaction classes, so it must be divisible by 4; omit both flags to skip the evaluation splits.

| Output | Used by |
| --- | --- |
| `OUT/sft/sft_train_<N>k.jsonl` (`sft_train_<rows>.jsonl` below 1000 rows) | SFT |
| `OUT/rl/train.jsonl` and the provider indices in `OUT/rl/` | RL |
| `OUT/rl/eval/test_in_domain.jsonl`, `test_ood.jsonl` | Evaluation |

Add `--dry-run` to print the plan, or `--help` for all options. The selection rules are documented in [`sft/build_subset.py`](sft/build_subset.py) and the RL stage modules.
