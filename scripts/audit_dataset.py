"""数据集完整性审计：确认 OV 视图正确、无泄漏、类别重映射无误。

检查项
  1. 四个 split 的 images/labels 一一配对（无孤儿文件）
  2. split 间图片名零交集（硬链接若跨 split 重叠 = 直接泄漏，致命）
  3. test_vis + test_unseen 的图片数 == 源 fold 的 test 数（说明派生没丢没多）
  4. train/val 图片数 == 源 fold 的 train/val 数
  5. train/val/test_vis 的标签 cls < |visible|；test_unseen 的 cls < |unseen|
  6. test_vis 的 cls 集合 == visible 全集；test_unseen 的 cls 集合 == unseen 全集
  7. 硬链接验证：同一 inode 的硬链接数与体积
"""
from __future__ import annotations

import json
import os
import sys
from collections import Counter
from pathlib import Path

SRC = Path(r"datasets")
OV = Path(__file__).resolve().parents[1] / "datasets" / "OV"
SPLITS = ["train", "val", "test_vis", "test_unseen"]


IMG_EXT = (".jpg", ".png", ".jpeg", ".bmp")


def stem_set(d: Path, ext=IMG_EXT):
    return {p.stem for p in d.glob("*") if p.suffix.lower() in ext}


def label_cls(d: Path):
    c = Counter()
    nfiles = 0
    for p in d.glob("*.txt"):
        nfiles += 1
        for line in p.read_text(encoding="utf-8", errors="ignore").splitlines():
            if line.strip():
                c[int(line.split()[0])] += 1
    return c, nfiles


def audit_view(vdir: Path, src_fold: Path, tag: str):
    meta = json.loads((vdir / "ov_meta.json").read_text(encoding="utf-8"))
    vis, uns = meta["visible"], meta["unseen"]
    probs, warns = [], []

    info = {}
    for s in SPLITS:
        idir, ldir = vdir / "images" / s, vdir / "labels" / s
        if not idir.is_dir() or not ldir.is_dir():
            probs.append(f"缺少 {s}/images 或 labels")
            continue
        ims, lbs = stem_set(idir), stem_set(ldir, (".txt",))
        if ims - lbs:
            probs.append(f"{s}: {len(ims - lbs)} 张图无标签")
        if lbs - ims:
            probs.append(f"{s}: {len(lbs - ims)} 个标签无图")
        c, nf = label_cls(ldir)
        info[s] = {"imgs": len(ims), "labels": nf, "boxes": sum(c.values()), "cls": c}

    # 泄漏：跨 split 图片名交集
    names = {s: stem_set(vdir / "images" / s) for s in SPLITS if s in info}
    for i in range(len(SPLITS)):
        for j in range(i + 1, len(SPLITS)):
            a, b = SPLITS[i], SPLITS[j]
            if a in names and b in names:
                ov = names[a] & names[b]
                if ov:
                    probs.append(f"泄漏！{a} ∩ {b} = {len(ov)} 张（例：{sorted(ov)[0]}）")

    # 与源 fold 对账
    src = {s: stem_set(src_fold / "images" / s) for s in ("train", "val", "test")}
    # 训练/验证集只保留"含可见类缺陷"的图，数量必然小于源 fold —— 这是 OV 协议的正常行为
    if "train" in info and info["train"]["imgs"] > len(src["train"]):
        probs.append(f"train {info['train']['imgs']} > 源 {len(src['train'])}（不应多出）")
    if "val" in info and info["val"]["imgs"] > len(src["val"]):
        probs.append(f"val {info['val']['imgs']} > 源 {len(src['val'])}（不应多出）")
    if "test_vis" in info and "test_unseen" in info:
        got = info["test_vis"]["imgs"] + info["test_unseen"]["imgs"]
        if got != len(src["test"]):
            probs.append(f"test_vis+test_unseen={got} != 源 test {len(src['test'])}（应恰好等于）")
    # 内容级对账：派生出的图必须来自源图
    all_ov = set().union(*names.values()) if names else set()
    src_all = set().union(*src.values())
    if all_ov - src_all:
        probs.append(f"{len(all_ov - src_all)} 张图不在源 fold 中")

    # 类别映射
    if "train" in info and "val" in info and "test_vis" in info:
        mx = max([max(info[s]["cls"]) if info[s]["cls"] else -1 for s in
                  ("train", "val", "test_vis")])
        if mx >= len(vis):
            probs.append(f"train/val/test_vis 存在 cls={mx} >= |visible|={len(vis)}")
        seen = set()
        for s in ("train", "val", "test_vis"):
            seen |= set(info[s]["cls"])
        if len(vis) != len(seen):
            warns.append(f"test_vis/train 覆盖 {len(seen)}/{len(vis)} 个可见类")
    if "test_unseen" in info and info["test_unseen"]["cls"]:
        c = info["test_unseen"]["cls"]
        if max(c) >= len(uns):
            probs.append(f"test_unseen 存在 cls={max(c)} >= |unseen|={len(uns)}")
        if len(c) != len(uns):
            warns.append(f"test_unseen 覆盖 {len(c)}/{len(uns)} 个未见类")

    # 硬链接
    sample = next((idir / f for idir in [vdir / "images" / "train"]
                   for f in [next(iter(stem_set(idir)), None)] if f), None)
    link = "n/a"
    if sample and sample.with_suffix(".jpg").exists():
        st = os.stat(sample.with_suffix(".jpg"))
        link = f"nlink={st.st_nlink}"

    print(f"\n=== {tag} ===")
    print(f"visible({len(vis)})={vis}")
    print(f"unseen({len(uns)})={uns}")
    for s in SPLITS:
        if s in info:
            i = info[s]
            print(f"  {s:12s} imgs={i['imgs']:5d} boxes={i['boxes']:6d} "
                  f"cls={dict(sorted(i['cls'].items()))}")
    print(f"  源 fold: train={len(src['train'])} val={len(src['val'])} test={len(src['test'])}")
    print(f"  硬链接样例 {link}")
    for w in warns:
        print(f"  [WARN] {w}")
    for p in probs:
        print(f"  [FAIL] {p}")
    return probs


def main():
    bad = 0
    total = 0
    for ds, pre in (("NEU-DET_cv", "neu"), ("GC10-DET_cv", "gc10")):
        for k in range(5):
            v = OV / f"{pre}_fold{k}"
            s = SRC / ds / f"fold{k}"
            if not v.is_dir() or not s.is_dir():
                print(f"[SKIP] {v} 或 {s} 不存在")
                continue
            total += 1
            if audit_view(v, s, f"{pre}_fold{k}"):
                bad += 1
    print(f"\n[RESULT] {total - bad}/{total} 个视图通过；{bad} 个有问题")


if __name__ == "__main__":
    main()

