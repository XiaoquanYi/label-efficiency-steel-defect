# Label efficiency of few-shot adaptation for steel surface defect detection

Code, configuration and split lists for the paper

> *Label efficiency of few-shot adaptation for steel surface defect detection:
> eight annotation budgets and the crossover with zero-shot baselines*

We measure how far a few-shot adaptation of an open-vocabulary detector gets as the
per-class annotation budget grows from 5 to 50 images, on NEU-DET and GC10-DET, and
compare the resulting curve with a zero-shot baseline on the classes that never appear
in training. Nothing here is a new detector: the contribution is the measurement and the
protocol it needs to be honest.

## What is in this repository

- training and evaluation code for the article-level detector and for the fine-tuning
  grid (`train_ov.py`, `test_ov.py`, `engine/`, `models/`, `losses/`, `data/`, `tools/`);
- the exact command lines used for every table (`run_*.ps1`, ASCII-only PowerShell);
- the image lists of every fold and every split (`splits/`), which are the controlled
  seen/unseen protocol analysed in Section 3 of the paper;
- the two baseline drivers (YOLO-World, Grounding DINO) used as zero-shot references.

Not in this repository: the datasets (public, see below) and the trained checkpoints.
An archived snapshot of this release is available on Zenodo:
DOI [10.5281/zenodo.25418268](https://doi.org/10.5281/zenodo.25418268).
Checkpoints of the main protocol are available from the corresponding author.

## Requirements

Tested on Windows 11 with Python 3.13.2, PyTorch 2.6.0+cu124, Ultralytics 8.4.216,
NVIDIA RTX 4060 Laptop (8 GB). Linux works too; nothing is Windows-specific except the
`run_*.ps1` drivers, whose `python` invocations can be copied verbatim into a shell.

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements.txt          # ultralytics and friends
pip install --no-deps -r requirements-ov.txt   # open_clip_torch, timm, huggingface_hub, ...
```

`requirements-ov.txt` is installed with `--no-deps` on purpose: a plain install pulls a
newer torch and breaks the pinned environment.

## Data preparation

Download [NEU-DET](https://faculty.neu.edu.cn/songkechen/zh_CN/zdylm/263270/list/index.htm)
and [GC10-DET](https://github.com/lvxiaomingld/GC10-DET) yourself and unpack them to
`datasets/NEU-DET/` and `datasets/GC10-DET/` in YOLO layout.

```bash
# 1. five stratified folds, 1296/144/360 images (train/val/test)
python data/make_cv_folds.py            # -> datasets/NEU-DET_cv/fold0..4
python data/make_cv_folds_gc10.py       # -> datasets/GC10-DET_cv/fold0..4

# 2. remap class ids into the seen/unseen views of the paper
powershell -ExecutionPolicy Bypass -File scripts/make_ov_views.ps1
#    -> datasets/OV/neu_fold0..4, datasets/OV/gc10_fold0..4
```

`data/ov_split.py` writes `ov_meta.json` into each view, which records the visible and
unseen class sets, the image count per split and the overlap policy that removes
image-level leakage between support and query sets. If you do not want to rebuild the
views, `splits/` lists, one file name per line, exactly which images belong to each
split of each fold.

## Reproducing the tables

Each driver is self-contained, resume-safe (it skips outputs that already exist) and
records its own command line. Run them from the repository root.

| Paper item | Driver |
|---|---|
| Detector training per fold, 10 seeds | `run_rebuild.ps1`, `run_folds_1to4.ps1`, `run_seed_fold0.ps1` |
| k = 5/10/20/50 curves | `run_grid_fold0.ps1`, `run_seed_k50.ps1`, `run_repro_k5.ps1`, `run_repro_k10.ps1` |
| Dense sampling around the crossover (k = 12/14/16/18) | `run_dense_crossover.ps1` (`tools/dense_crossover.py`, `tools/merge_dense.py`) |
| Zero-shot baselines, name and full prompt sets | `run_baseline_5fold.ps1`, `run_gd_5fold.ps1` (`probe_baselines.py`, `eval_yolo_world.py`, `yw_recall.py`) |
| Leakage ablation (image-level vs. class-level split) | `run_altproto.ps1` (`tools/leak_ablation.py`, `scripts/audit_overlap.py`) |
| Head-only adaptation | `run_headonly_5fold.ps1`, `run_headonly_k20.ps1` (`tools/headonly_stats.py`) |
| COCO-pretrained starting point, learning-rate check | `run_exp_coco.ps1`, `run_coco_lr_probe.ps1`, `run_lr_sweep.ps1` |
| GC10-DET, within-domain and cross-domain | `run_gc10_train.ps1`, `run_gc10_finetune.ps1`, `run_gc10_stage.ps1`, `run_cross_finetune.ps1`, `run_cross10.ps1` |

Aggregated JSON of every run lands in `runs/<run name>/summary.json`; the statistics in
the tables (paired t-tests, bootstrap intervals) are computed by `tools/` scripts from
those summaries.

## Evaluation protocol

A prediction is scored only if its class matches the requested unseen class and its IoU
with a ground-truth box exceeds the usual threshold; mAP50 is reported on `test_unseen`
only, so no query image is ever seen during training or support selection. The zero-shot
baseline is the same detector with the requested class names as text prompts and no
fine-tuning at all. Numbers are means over seeds or folds, and the paper states the
spread of every number.

Code comments are in Chinese; identifiers, configuration keys and outputs are in English.

## Licence

AGPL-3.0, because the detector is built on [Ultralytics](https://github.com/ultralytics/ultralytics)
(AGPL-3.0). The open-vocabulary components follow
[YOLO-World](https://github.com/AILab-CVC/YOLO-World),
[Grounding DINO](https://github.com/IDEA-Research/GroundingDINO) and
[OpenCLIP](https://github.com/mlfoundations/open_clip); please cite them as well.

## Citation

```bibtex
@article{yi2026label,
  title  = {Label efficiency of few-shot adaptation for steel surface defect detection:
            eight annotation budgets and the crossover with zero-shot baselines},
  author = {Yi, Xiaoquan and Deng, Xianghong and Zhang, Sichao},
  year   = {2026},
  note   = {Manuscript submitted to Machine Vision and Applications}
}
```
