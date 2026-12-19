"""
构建 GC10-DET 全量 5 折交叉验证划分（跨数据集复现用）。

数据来源：HuggingFace 镜像 dronefreak/GC10-DET（YOLO txt 格式，原图 2048x1000）
  datasets/GC10-DET_yolo_raw/data/{images,labels}/{train,valid,test}

与 NEU-DET 的协议保持一致：
    每折 test≈20%、val≈8%、train≈72%，flat 目录 + 硬链接，fold{k}/fold.json 记 counts

GC10-DET 与 NEU-DET 的差别（决定了划分方式）：
  1. 类别不均衡：silk_spot 648 张 vs rolled_pit 31 张，不能按"每类等量"切；
  2. 多类共存：475 张图同时含 ≥2 类，不能按单一类硬分层。
因此用"迭代分层（iterative stratification）"：按标签稀有度从低到高逐个分配，
每个样本落到"该标签已分配数最少"的那一折，既保证每折总量均衡，也保证
10 个类在每折里按比例出现。

用法：
    python data/make_cv_folds_gc10.py            # 生成 datasets/GC10-DET_cv/fold0..4
    python data/make_cv_folds_gc10.py --check    # 只核对
"""
from __future__ import annotations

import argparse
import collections
import json
import os
import random
import shutil
from pathlib import Path

SRC = Path("datasets/GC10-DET_yolo_raw/data")
DST = Path("datasets/GC10-DET_cv")
IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp"}
N_FOLDS = 5
NAMES = ["crease", "crescent_gap", "inclusion", "oil_spot", "punching_hole",
         "rolled_pit", "silk_spot", "waist_folding", "water_spot", "welding_line"]


def link_or_copy(src: Path, dst: Path):
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        return
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def collect():
    """返回 [(img_path, label_path, [cls ids])]，只保留至少 1 个框的图。"""
    items = []
    skipped = 0
    for s in ("train", "valid", "test"):
        for img in sorted((SRC / "images" / s).iterdir()):
            if img.suffix.lower() not in IMG_EXTS:
                continue
            lab = SRC / "labels" / s / f"{img.stem}.txt"
            cls_ids = []
            if lab.exists():
                for line in lab.read_text().strip().splitlines():
                    p = line.split()
                    if len(p) >= 5:
                        cls_ids.append(int(p[0]))
            if not cls_ids:
                skipped += 1
                continue
            items.append((img, lab, sorted(set(cls_ids))))
    return items, skipped


def iterative_stratify(items, k_folds, seed=20261128):
    """经典迭代分层：稀有标签优先，样本落到该标签最少的折。"""
    lab_count = collections.Counter()
    for _, _, cs in items:
        for c in cs:
            lab_count[c] += 1
    assign = [None] * len(items)
    fold_sizes = [0] * k_folds
    fold_lab = [[0] * len(NAMES) for _ in range(k_folds)]
    target_lab = {c: n / k_folds for c, n in lab_count.items()}

    for c in sorted(lab_count, key=lambda k: lab_count[k]):          # 稀有类优先
        pool = [i for i in range(len(items)) if c in items[i][2] and assign[i] is None]
        pool.sort(key=lambda i: (-len(items[i][2]), items[i][0].name) )  # 多标签优先
        for i in pool:
            def score(k):
                # 该折在此类上的缺口（越大越该收），缺口相同再看总规模
                return (fold_lab[k][c] - target_lab[c], fold_sizes[k])
            k = min(range(k_folds), key=score)
            assign[i] = k
            fold_sizes[k] += 1
            for cc in items[i][2]:
                fold_lab[k][cc] += 1

    # 极端情况兜底：仍未分配的（理论上不会有）
    for i in range(len(items)):
        if assign[i] is None:
            k = min(range(k_folds), key=lambda k: fold_sizes[k])
            assign[i] = k
            fold_sizes[k] += 1
            for cc in items[i][2]:
                fold_lab[k][cc] += 1
    return assign


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()

    items, skipped = collect()
    print(f"可用图片 {len(items)} 张（跳过无框图 {skipped} 张）")
    lab_count = collections.Counter()
    for _, _, cs in items:
        for c in cs:
            lab_count[c] += 1
    print("各类图片数：", {NAMES[c]: n for c, n in sorted(lab_count.items())})

    if a.check:
        for k in range(N_FOLDS):
            j = DST / f"fold{k}" / "fold.json"
            if j.exists():
                print(f"fold{k}: {json.loads(j.read_text())['counts']}")
            else:
                print(f"fold{k} 未生成")
        return

    assign = iterative_stratify(items, N_FOLDS)
    folds = [[i for i in range(len(items)) if assign[i] == k] for k in range(N_FOLDS)]

    meta = {"dataset": "GC10-DET", "n_folds": N_FOLDS, "total": len(items),
            "classes": NAMES, "assign": {}}
    for k in range(N_FOLDS):
        fdir = DST / f"fold{k}"
        test_idx = folds[k]
        pool_idx = [i for j in range(N_FOLDS) if j != k for i in folds[j]]

        # val：按主类（第一个框的类别）分层取 8%
        by_primary = collections.defaultdict(list)
        for i in pool_idx:
            by_primary[items[i][2][0]].append(i)
        rng = random.Random(20261128 + k)
        val_idx = []
        for c, lst in sorted(by_primary.items()):
            lst = sorted(lst, key=lambda i: items[i][0].name)
            rng.shuffle(lst)
            n_val = max(1, int(round(0.10 * len(lst))))     # 池内 10% ≈ 全量 8%
            val_idx += lst[:n_val]
        val_set = set(val_idx)
        train_idx = [i for i in pool_idx if i not in val_set]

        counts = {"train": len(train_idx), "val": len(val_idx), "test": len(test_idx)}
        for s, idxs in (("train", train_idx), ("val", val_idx), ("test", test_idx)):
            for i in idxs:
                img, lab, _ = items[i]
                link_or_copy(img, fdir / "images" / s / img.name)
                link_or_copy(lab, fdir / "labels" / s / f"{img.stem}.txt")

        per_class = collections.Counter()
        for i in test_idx:
            for c in items[i][2]:
                per_class[NAMES[c]] += 1
        (fdir / "fold.json").write_text(json.dumps(
            {"fold": k, "counts": counts, "test_per_class": dict(sorted(per_class.items()))},
            indent=2, ensure_ascii=False), encoding="utf-8")
        meta["assign"][str(k)] = [items[i][0].name for i in test_idx]
        print(f"fold{k} -> train={counts['train']} val={counts['val']} test={counts['test']}"
              f"  test 各类={dict(sorted(per_class.items()))}")

    (DST / "cv_meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"完成：{DST}")


if __name__ == "__main__":
    main()
