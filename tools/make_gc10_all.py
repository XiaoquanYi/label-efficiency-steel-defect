"""构建 GC10 全 10 类测试视图（跨数据集评估用）。

背景：OV 视图把 GC10 的 test 拆成 test_vis(可见 6 类, idx 0..5) 和
test_unseen(未见 4 类, idx 0..3 独立命名空间)，两者图级互斥、合起来正好是
源 test 全集 461 张。本脚本把它们合并成一个 10 类空间的测试集：

    idx 0..5  <- test_vis   (crease, crescent_gap, oil_spot, punching_hole,
                             rolled_pit, water_spot)          类别号不变
    idx 6..9  <- test_unseen(inclusion, silk_spot, waist_folding,
                             welding_line)                   类别号 +6

输出：datasets/OV/gc10_all/{images,labels}/test_unseen
图像用硬链接，标签改写后另存。
"""
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "datasets" / "OV" / "gc10_fold0"
DST = ROOT / "datasets" / "OV" / "gc10_all"

NAMES = ["crease", "crescent_gap", "oil_spot", "punching_hole", "rolled_pit",
         "water_spot", "inclusion", "silk_spot", "waist_folding", "welding_line"]

for sub in ("images", "labels"):
    (DST / sub / "test_unseen").mkdir(parents=True, exist_ok=True)

n_img = 0
per_img = {i: 0 for i in range(10)}
per_box = {i: 0 for i in range(10)}

for split, offset in (("test_vis", 0), ("test_unseen", 6)):
    img_dir = SRC / "images" / split
    lab_dir = SRC / "labels" / split
    for lab in sorted(lab_dir.glob("*.txt")):
        stem = lab.stem
        # 找对应图像（扩展名可能不同）
        src_img = None
        for ext in (".jpg", ".png", ".bmp", ".JPG", ".PNG"):
            p = img_dir / (stem + ext)
            if p.exists():
                src_img = p
                break
        if src_img is None:
            print(f"  [warn] 找不到图像 {stem}")
            continue

        dst_img = DST / "images" / "test_unseen" / src_img.name
        if not dst_img.exists():
            os.link(src_img, dst_img)

        out = []
        seen_cls = set()
        for line in lab.read_text().splitlines():
            if not line.strip():
                continue
            parts = line.split()
            c = int(float(parts[0])) + offset
            seen_cls.add(c)
            per_box[c] += 1
            out.append(" ".join([str(c)] + parts[1:]))
        (DST / "labels" / "test_unseen" / (stem + ".txt")).write_text(
            "\n".join(out) + ("\n" if out else ""), encoding="utf-8")
        for c in seen_cls:
            per_img[c] += 1
        n_img += 1

meta = {
    "profile": "gc10_all",
    "src": "datasets/OV/gc10_fold0 (test_vis + test_unseen 合并)",
    "classes": NAMES,
    "nc": 10,
    "n_images": n_img,
    "per_class_images": {NAMES[i]: per_img[i] for i in range(10)},
    "per_class_boxes": {NAMES[i]: per_box[i] for i in range(10)},
    "note": "类号 0..5 来自 test_vis（未改），6..9 来自 test_unseen（+6）。"
            "图像硬链接，标签重写。用于 NEU->GC10 跨数据集冷启动评估。",
}
(DST / "ov_meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False),
                                  encoding="utf-8")

print(f"图像 {n_img} 张")
for i in range(10):
    print(f"  {i} {NAMES[i]:15s} 图={per_img[i]:4d} 框={per_box[i]:4d}")
print(f"[DONE] {DST}")
