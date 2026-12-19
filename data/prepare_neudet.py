"""
NEU-DET 原始数据（Pascal VOC 风格 XML 标注）转 YOLO 格式，并做固定划分。

用法（原始数据目录里应包含 train/validation，或扁平的 IMAGES/ + ANNOTATIONS/）：

    python data/prepare_neudet.py --src "D:/datasets/NEU-DET" --dst datasets/NEU-DET-YOLO

输出结构：
    datasets/NEU-DET-YOLO/
        images/{train,val,test}/*.jpg
        labels/{train,val,test}/*.txt
        data.yaml
        split.json          # 固定划分清单，论文里要公开这个文件

论文写作提示：一定要在论文中声明“划分清单 + 随机种子”，这是审稿人最常追问的
数据泄漏问题（见《八大拒稿理由》第 8 条）。
"""
from __future__ import annotations

import argparse
import json
import random
import shutil
import xml.etree.ElementTree as ET
from pathlib import Path

CLASSES = ["crazing", "inclusion", "patches", "pitted_surface", "rolled_in_scale", "scratches"]
# 兼容原始 XML 里可能出现的写法差异
ALIASES = {
    "crazing": "crazing",
    "inclusion": "inclusion",
    "patches": "patches",
    "pitted_surface": "pitted_surface",
    "pitted-surface": "pitted_surface",
    "rolled-in_scale": "rolled_in_scale",
    "rolled_in_scale": "rolled_in_scale",
    "scratches": "scratches",
    "scratch": "scratches",
}


def parse_voc(xml_path: Path):
    """返回 [(cls_id, x1, y1, x2, y2)]，坐标为原图像素。"""
    tree = ET.parse(xml_path)
    root = tree.getroot()
    size = root.find("size")
    if size is None:
        raise ValueError(f"{xml_path} 缺少 <size>，无法归一化")
    w = float(size.findtext("width"))
    h = float(size.findtext("height"))
    out = []
    for obj in root.findall("object"):
        name = (obj.findtext("name") or "").strip().lower()
        cls_name = ALIASES.get(name)
        if cls_name is None:
            # 有的版本名字里带前缀，用包含匹配兜底
            for k, v in ALIASES.items():
                if k in name:
                    cls_name = v
                    break
        if cls_name is None:
            continue
        box = obj.find("bndbox")
        x1 = float(box.findtext("xmin"))
        y1 = float(box.findtext("ymin"))
        x2 = float(box.findtext("xmax"))
        y2 = float(box.findtext("ymax"))
        x1, x2 = sorted([max(0.0, x1), min(w, x2)])
        y1, y2 = sorted([max(0.0, y1), min(h, y2)])
        if x2 - x1 < 1 or y2 - y1 < 1:
            continue
        cx, cy = (x1 + x2) / 2 / w, (y1 + y2) / 2 / h
        bw, bh = (x2 - x1) / w, (y2 - y1) / h
        out.append((CLASSES.index(cls_name), cx, cy, bw, bh))
    return out


def collect_pairs(src: Path):
    """兼容两种常见目录布局。"""
    pairs = []
    for split_dir in ["train", "validation", "val", "test"]:
        d = src / split_dir
        if not d.exists():
            continue
        imgs = sorted((d / "images").glob("*.jpg")) if (d / "images").exists() else []
        for img in imgs:
            xml = d / "annotations" / f"{img.stem}.xml"
            if not xml.exists():
                xml = d / "annotations" / f"{img.stem}.XML"
            if xml.exists():
                pairs.append((img, xml, split_dir))
    if not pairs:
        # 扁平布局（Windows/macOS 大小写不敏感，IMAGES 与 images 可能是同一目录，必须去重）
        roots = {p.resolve() for p in [(src / "IMAGES"), (src / "images")] if p.exists()}
        imgs = sorted({q for r in roots for q in r.glob("*") if q.suffix.lower() in (".jpg", ".png", ".bmp")},
                      key=lambda p: p.name)
        for img in imgs:
            for ann in [src / "ANNOTATIONS", src / "annotations"]:
                xml = ann / f"{img.stem}.xml"
                if xml.exists():
                    pairs.append((img, xml, "flat"))
                    break
    if not pairs:
        raise FileNotFoundError(f"在 {src} 下没有找到 image/xml 配对，请检查目录结构")
    return pairs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, help="NEU-DET 原始根目录")
    ap.add_argument("--dst", default="datasets/NEU-DET-YOLO", help="输出目录")
    ap.add_argument("--split", default="0.7,0.2,0.1", help="train,val,test 比例")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--keep-official", action="store_true",
                    help="使用官方 train/validation 划分：train 再切 8:2 成 train/val，validation 作 test")
    args = ap.parse_args()

    src, dst = Path(args.src), Path(args.dst)
    pairs = collect_pairs(src)
    print(f"[INFO] 找到 {len(pairs)} 个 image/xml 对")

    records = []
    for img, xml, origin in pairs:
        labels = parse_voc(xml)
        records.append({"img": str(img), "labels": labels, "origin": origin})

    if args.keep_official and any(r["origin"] != "flat" for r in records):
        tr = [r for r in records if r["origin"] == "train"]
        va = [r for r in records if r["origin"] in ("validation", "val")]
        random.seed(args.seed)
        random.shuffle(tr)
        cut = int(len(tr) * 0.8)
        splits = {"train": tr[:cut], "val": tr[cut:], "test": va or tr[cut:]}
    else:
        random.seed(args.seed)
        random.shuffle(records)
        n = len(records)
        r_tr, r_va, _ = [float(x) for x in args.split.split(",")]
        i1 = int(n * r_tr)
        i2 = i1 + int(n * r_va)
        splits = {"train": records[:i1], "val": records[i1:i2], "test": records[i2:]}

    for sub in ["images/train", "images/val", "images/test",
                "labels/train", "labels/val", "labels/test"]:
        (dst / sub).mkdir(parents=True, exist_ok=True)

    manifest = {}
    for split, items in splits.items():
        names = []
        for r in items:
            img = Path(r["img"])
            shutil.copy2(img, dst / "images" / split / img.name)
            lines = []
            for (c, cx, cy, bw, bh) in r["labels"]:
                lines.append(f"{c} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")
            (dst / "labels" / split / f"{img.stem}.txt").write_text("\n".join(lines), encoding="utf-8")
            names.append(img.name)
        manifest[split] = names
        print(f"[INFO] {split}: {len(names)} 张")

    (dst / "split.json").write_text(
        json.dumps({"seed": args.seed, "classes": CLASSES, "files": manifest}, ensure_ascii=False, indent=2),
        encoding="utf-8")

    yaml_text = (
        f"path: {dst.resolve().as_posix()}\n"
        "train: images/train\n"
        "val: images/val\n"
        "test: images/test\n"
        "nc: 6\n"
        "names: [" + ", ".join(CLASSES) + "]\n"
    )
    (dst / "data.yaml").write_text(yaml_text, encoding="utf-8")

    # 类别分布，可直接用于论文 3.1 节的数据集描述
    counts = {c: 0 for c in CLASSES}
    for split in splits:
        for i in range(6):
            cnt = sum(1 for r in splits[split] if any(l[0] == i for l in r["labels"]))
            counts[CLASSES[i]] += cnt
    print("[INFO] 类别出现次数（按图像计）:", counts)
    print(f"[INFO] 完成，data.yaml 已写入 {dst/'data.yaml'}")


if __name__ == "__main__":
    main()
