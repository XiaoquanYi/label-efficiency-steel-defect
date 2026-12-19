"""
构建 NEU-DET 全量 5 折交叉验证划分（1800 张，6 类 × 300 张）。

原官方划分是 1260/360/180 的单次划分，测试集只有 180 张，图像级 bootstrap 的
95% CI 宽度约 ±3 个点，2.5 个点的提升无法与抽样噪声区分。改为 5 折交叉验证后：
每一折的测试集是 360 张（60/类），5 折合计评估 1800 张，配对检验 df=4。

每折（按类分层）：
    test  = 60/类   (360 张，占 20%)
    val   = 24/类   (144 张，占 8%，仅用于挑 best checkpoint)
    train = 216/类  (1296 张，与官方 train 规模相当)

图像/标签用硬链接（NTFS 同卷即时完成、不占额外空间），失败时退化为复制。

用法：
    python data/make_cv_folds.py                # 生成 datasets/NEU-DET_cv/fold0..4
    python data/make_cv_folds.py --check        # 只核对已有划分
"""
from __future__ import annotations

import argparse
import json
import os
import random
import shutil
import zlib
from pathlib import Path

SRC = Path("datasets/NEU-DET")
DST = Path("datasets/NEU-DET_cv")
IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp"}
N_FOLDS = 5
SPLITS = ("train", "val", "test")


def cls_of(stem: str) -> str:
    return stem.rsplit("_", 1)[0]


def link_or_copy(src: Path, dst: Path):
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        return
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()

    # 收集全量图片（原 train/val/test 三个目录合并）
    all_imgs = []
    for s in SPLITS:
        d = SRC / "images" / s
        if d.exists():
            all_imgs += [p for p in d.iterdir() if p.suffix.lower() in IMG_EXTS]
    by_cls: dict[str, list[Path]] = {}
    for p in sorted(all_imgs):
        by_cls.setdefault(cls_of(p.stem), []).append(p)
    counts = {k: len(v) for k, v in by_cls.items()}
    print(f"全量图片 {len(all_imgs)} 张，类别分布 {counts}")
    assert len(all_imgs) == 1800, "期望 1800 张"
    for cname, files in counts.items():
        assert files == 300, f"{cname} 应为 300 张，实际 {files}"

    if a.check:
        for k in range(N_FOLDS):
            fdir = DST / f"fold{k}"
            if not fdir.exists():
                print(f"fold{k} 未生成")
                continue
            cnt = {}
            for s in SPLITS:
                files = list((fdir / "images" / s).rglob("*.*"))
                cnt[s] = len(files)
            print(f"fold{k}: {cnt}")
        return

    meta = {"n_folds": N_FOLDS, "per_class": 300, "assign": {}}
    for k in range(N_FOLDS):
        fdir = DST / f"fold{k}"
        assign = {s: 0 for s in SPLITS}
        for cname, files in sorted(by_cls.items()):
            # 固定种子、按类独立打乱，保证可复现且每折分层（不用 hash()，避免 PYTHONHASHSEED 影响）
            rng = random.Random(zlib.crc32(f"{cname}-cv".encode()))
            order = sorted(files)
            rng.shuffle(order)
            blocks = [order[i * 60:(i + 1) * 60] for i in range(5)]
            test = blocks[k]
            pool = [p for i, b in enumerate(blocks) if i != k for p in b]   # 240 张
            val, train = pool[:24], pool[24:]
            for s, items in (("train", train), ("val", val), ("test", test)):
                assign[s] += len(items)
                for p in items:
                    # 注意：YoloDataset 期望 flat 目录（images/<split>/xxx.jpg），不能再套类别子目录
                    dst_img = fdir / "images" / s / p.name
                    link_or_copy(p, dst_img)
                    lab = SRC / "labels" / p.relative_to(SRC / "images").parent / f"{p.stem}.txt"
                    if lab.exists():
                        link_or_copy(lab, fdir / "labels" / s / f"{p.stem}.txt")
        (fdir / "fold.json").write_text(json.dumps({"fold": k, "counts": assign}, indent=2),
                                        encoding="utf-8")
        print(f"fold{k} -> train={assign['train']} val={assign['val']} test={assign['test']}")

    (DST / "cv_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"完成：{DST}")


if __name__ == "__main__":
    main()
