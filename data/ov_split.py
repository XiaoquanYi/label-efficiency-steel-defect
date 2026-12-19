"""
开放词汇（Open-Vocabulary）协议生成器。

思路：不改动第一篇的 YoloDataset，也不动原始数据。而是在磁盘上派生一棵
"OV 视图"目录，把可见类标签重映射到 0..K-1，未见类的框直接在训练/可见测试
里被丢弃；未见类单独出一份 test_unseen 视图（标签重映射到 0..M-1）。
图片用硬链接，不占额外空间（跨盘时自动退化为复制）。

目录布局（与 YoloDataset 期望的 root/images/<split>、root/labels/<split> 一致）：

    <out_root>/
        images/train        labels/train          # 仅可见类框，cls 0..K-1
        images/val          labels/val            # 仅可见类框
        images/test_vis     labels/test_vis       # 仅可见类框
        images/test_unseen  labels/test_unseen    # 仅未见类框，cls 0..M-1
        ov_meta.json                              # 类名映射，论文附录直接用

用法：
    python -m data.ov_split --src datasets/NEU-DET_cv/fold0 --out datasets/OV/neu_fold0
    python -m data.ov_split --src datasets/GC10-DET_cv/fold0 --out datasets/OV/gc10_fold0 \
        --profile gc10
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
from pathlib import Path

IMG_EXTS = (".jpg", ".jpeg", ".png", ".bmp")

# NEU-DET 官方 6 类（顺序必须与 prepare_neudet.py / 第一篇 configs 一致）
NEU_CLASSES = ["crazing", "inclusion", "patches",
               "pitted_surface", "rolled_in_scale", "scratches"]

# 固定划分（写进论文，不要随机抽类，否则审稿人会质疑划分偏向）
#
# 划分依据不是"哪组指标好看"，而是 scripts/protocol_check.py 算出的类间文本原型
# 可分性（OpenCLIP ViT-B/16，full prompt）：
#   crazing / inclusion / pitted_surface 三者互相 0.85~0.88，构成一个高度相似簇；
#   patches / rolled_in_scale / scratches 三者互相 ≈0.0，与上一簇也≈0.0，几乎正交。
# 因此任何 3/3 划分若把整个相似簇放进未见侧，zero-shot 就不可解（sep_unseen≈0.86，
# 教师自己都分不开）。默认协议取「未见侧每个形态族各一个」，sep_unseen≈0.007：
#   未见：pitted_surface（点状麻坑）+ rolled_in_scale（片状压入）+ scratches（线状划伤）
#   可见：crazing + inclusion + patches
# 代价：可见侧 crazing/inclusion 互相 0.875，训练时容易混淆，已知类 mAP 不会很高。
# 这是"开放词汇可解性"换"已知类精度"的取舍，正文要如实交待。
# 备选（HARD_PROTOCOL）：可见 = rolled_in_scale/patches/scratches（训练最容易），
# 未见 = 整簇（zero-shot 极低），用于 limitation 讨论与"协议难度敏感性"附录。
NEU_VISIBLE = ["crazing", "inclusion", "patches"]
NEU_UNSEEN = ["pitted_surface", "rolled_in_scale", "scratches"]
NEU_VISIBLE_HARD = ["rolled_in_scale", "patches", "scratches"]
NEU_UNSEEN_HARD = ["pitted_surface", "inclusion", "crazing"]

# GC10-DET 10 类（prepare_generic.py 的字母序，与第一篇 gc10 配置保持一致）
# 注意：GC10 的类间文本相似度整体偏高（任意 6/4 划分 sep_unseen 都 >0.82），
# zero-shot top-1 在该数据集上不具备可比性。因此 GC10 只承担两件事：
#   (1) 跨域检测（NEU 权重 → GC10 图像分布）
#   (2) 开放集拒绝（GC10 全部类当作"未知"，测 AUROC / best-F1）
# 论文里不要把 GC10 的 zero-shot top-1 当主结果。
GC10_CLASSES = ["crease", "crescent_gap", "inclusion", "oil_spot", "punching_hole",
                "rolled_pit", "silk_spot", "waist_folding", "water_spot", "welding_line"]
GC10_VISIBLE = ["crease", "crescent_gap", "oil_spot", "punching_hole",
                "rolled_pit", "water_spot"]
GC10_UNSEEN = ["inclusion", "silk_spot", "waist_folding", "welding_line"]

PROFILES = {
    "neu": dict(classes=NEU_CLASSES, visible=NEU_VISIBLE, unseen=NEU_UNSEEN),
    "neu_hard": dict(classes=NEU_CLASSES, visible=NEU_VISIBLE_HARD, unseen=NEU_UNSEEN_HARD),
    "gc10": dict(classes=GC10_CLASSES, visible=GC10_VISIBLE, unseen=GC10_UNSEEN),
}


def _link_or_copy(src: Path, dst: Path):
    """优先硬链接（同盘、零开销），失败退回复制。"""
    if dst.exists():
        return "exists"
    try:
        os.link(src, dst)
        return "hardlink"
    except OSError:
        shutil.copy2(src, dst)
        return "copy"


def _read_labels(path: Path):
    out = []
    if not path.exists():
        return out
    for line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        p = line.split()
        if len(p) == 5:
            out.append((int(float(p[0])), p[1], p[2], p[3], p[4]))
    return out


def _prepare_split(src_root: Path, split: str, out_root: Path, out_split: str,
                   keep_old: list[int], remap: dict[int, int],
                   exclude: set[int] | None = None,
                   prune_empty: bool = True,
                   clean: bool = False) -> dict:
    """把 src_root/{images,labels}/<split> 按 keep_old 过滤 + remap 后写到 out_split。

    exclude：若一张图的**原始标注**中出现这些类，则整张图丢弃（图级互斥）。
             用于让 test_vis 只保留"纯可见类"图像，避免同一张图同时进入
             已知类与未知类测试集（否则 test_vis ∩ test_unseen ≠ ∅，属协议缺陷）。
    prune_empty：保留框为空时是否丢图。test_unseen 需要 prune_empty=False，
             以便把"混合图中没有未见类框"的情况排除掉——实际上用 exclude 已够，
             这里保留开关以防后续改动。
    """
    src_img = src_root / "images" / split
    src_lab = src_root / "labels" / split
    dst_img = out_root / "images" / out_split
    dst_lab = out_root / "labels" / out_split
    if clean:
        # 只对 test_vis / test_unseen 清空重建；train/val 绝不清空，
        # 因为训练进程可能正在按需读取 images/train 下的硬链接。
        for d in (dst_img, dst_lab):
            if d.exists():
                shutil.rmtree(d)
    dst_img.mkdir(parents=True, exist_ok=True)
    dst_lab.mkdir(parents=True, exist_ok=True)
    if not src_img.exists():
        raise FileNotFoundError(f"缺少源划分目录：{src_img}")
    exclude = set(exclude or ())

    n_img = n_kept = n_box = n_excluded = 0
    for img in sorted(p for p in src_img.iterdir() if p.suffix.lower() in IMG_EXTS):
        n_img += 1
        lab = src_lab / f"{img.stem}.txt"
        raw = _read_labels(lab)
        if exclude and any(c in exclude for c, *_ in raw):
            n_excluded += 1
            continue
        lines = []
        for c, x, y, w, h in raw:
            if c in remap:
                lines.append(f"{remap[c]} {x} {y} {w} {h}")
                n_box += 1
        if not lines and prune_empty:
            continue          # 该图不含保留类，整张丢掉，避免纯背景干扰
        n_kept += 1
        _link_or_copy(img, dst_img / img.name)
        (dst_lab / f"{img.stem}.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return {"split": out_split, "src": split, "images_seen": n_img,
            "images_kept": n_kept, "images_excluded": n_excluded, "boxes": n_box}


def make_ov_protocol(src_root: str | Path, out_root: str | Path,
                     profile: str = "neu",
                     classes: list[str] | None = None,
                     visible: list[str] | None = None,
                     unseen: list[str] | None = None,
                     src_splits: dict[str, str] | None = None) -> dict:
    """
    src_splits: 源划分名 -> 说明。默认 {"train":"train","val":"val","test":"test"}；
    GC10 若只有 train/val 两段，传 {"train":"train","val":"val"}（val 兼作测试）。
    """
    src_root, out_root = Path(src_root), Path(out_root)
    prof = PROFILES[profile]
    classes = classes or prof["classes"]
    visible = visible or prof["visible"]
    unseen = unseen or prof["unseen"]
    src_splits = src_splits or {"train": "train", "val": "val", "test": "test"}

    idx = {n: i for i, n in enumerate(classes)}
    vis_map = {idx[n]: k for k, n in enumerate(visible)}     # 原 cls -> 新 cls(0..K-1)
    uns_map = {idx[n]: k for k, n in enumerate(unseen)}

    stats = []
    for src_split in src_splits:
        # 输出命名：train / val 保持原名，test 统一叫 test_vis（"可见类测试集"），
        # 与 test_unseen 成对，评估脚本按名字取划分
        out_split = {"train": "train", "val": "val"}.get(src_split, "test_vis")
        # test_vis 做**图级**排除：只要原图标注里出现任何未见类，整张图不进 test_vis。
        # 否则同一张多缺陷图会同时出现在 test_vis 与 test_unseen（标签互补但图像重叠），
        # 造成两个测试集不可比、且已知类 mAP 被未标注的未见类缺陷污染成 FP。
        excl = set(uns_map) if out_split == "test_vis" else None
        stats.append(_prepare_split(src_root, src_split, out_root, out_split, [],
                                    vis_map, exclude=excl,
                                    clean=(out_split == "test_vis")))
    # 未见类测试视图（GC10 只有 train/val 时用 val）
    unseen_src = "test" if (src_root / "images" / "test").exists() else "val"
    # test_unseen 接收"纯未见图 + 混合图"，只保留未见类框
    stats.append(_prepare_split(src_root, unseen_src, out_root, "test_unseen", [],
                                uns_map, clean=True))

    meta = {
        "profile": profile,
        "src_root": str(src_root.resolve()),
        "all_classes": classes,
        "visible": visible,
        "unseen": unseen,
        "nc_visible": len(visible),
        "nc_unseen": len(unseen),
        "split_seen_from": unseen_src,
        "split_vis_name": "test_vis",
        "stats": stats,
        "overlap_policy": ("test_vis 对图像做图级排除：任何标注含未见类的图整张不进 test_vis；"
                           "该图只出现在 test_unseen（仅保留未见类框）。"
                           "因此 test_vis ∩ test_unseen = ∅，且 test_vis ∪ test_unseen = 源 test 全集。"),
        "note": "test_unseen 的类别索引是独立命名空间（0..M-1），仅用于开放词汇评测",
    }
    (out_root / "ov_meta.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    return meta


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, help="源数据根（含 images/ labels/）")
    ap.add_argument("--out", required=True, help="OV 视图输出根")
    ap.add_argument("--profile", default="neu", choices=list(PROFILES))
    ap.add_argument("--visible", nargs="*", default=None, help="覆盖默认可见类名")
    ap.add_argument("--unseen", nargs="*", default=None, help="覆盖默认未见类名")
    a = ap.parse_args()
    meta = make_ov_protocol(a.src, a.out, a.profile, visible=a.visible, unseen=a.unseen)
    print(json.dumps({k: meta[k] for k in ("visible", "unseen", "nc_visible", "nc_unseen")},
                     ensure_ascii=False, indent=2))
    for s in meta["stats"]:
        print(f"  {s['split']:<12} 图 {s['images_kept']}/{s['images_seen']}  框 {s['boxes']}")
    print(f"[DONE] OV 视图：{Path(a.out).resolve()}")


if __name__ == "__main__":
    main()
