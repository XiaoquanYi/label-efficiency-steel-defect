"""
通用缺陷数据集转换器：把 VOC-XML / LabelMe-JSON / COCO-JSON 标注转成 YOLO 格式并做固定划分。

为什么需要它：
    NEU-DET 用 `prepare_neudet.py`（类名写死、6 类）；
    GC10-DET（10 类，XML 风格与 VOC 接近）与 APDDD（铝型材，标注格式需先探测）用本脚本，
    只需用 --classes 指定类名顺序即可，避免为每个数据集改一份硬编码脚本。

用法（先把类名按你希望的网络输出顺序写死，论文里的类序必须与 data.yaml 一致）：

    # GC10-DET（10 类，按官方缩写）
    python data/prepare_generic.py --src "D:/datasets/GC10-DET" --dst datasets/GC10-YOLO \
        --classes "Pu,Wl,Cg,Ws,Os,Ss,In,Rp,Cr,Wf"

    # APDDD（10 类，按天池标注里的英文/中文名）
    python data/prepare_generic.py --src "D:/datasets/APDDD" --dst datasets/APDDD-YOLO \
        --classes "NC,Scratch,CL,OP,Leakage,Jet,PB,Crater,PC,DP" --format auto

    # 只想知道标注里到底有哪些类名（不转换）
    python data/prepare_generic.py --src "D:/datasets/GC10-DET" --probe

支持的标注：
    1) Pascal VOC XML（<object><name>/<bndbox><xmin..ymax>），GC10-DET 即此类
    2) LabelMe JSON（shapes: [{label, points:[[x,y],...]}]，取外接矩形）
    3) COCO JSON（images + annotations，bbox 为 [x,y,w,h]）
    4) 目录结构为 {images,annotations} 或扁平的 IMAGES/ANNOTATIONS，或 train/val 子目录
输出：
    dst/images/{train,val,test}/*.jpg
    dst/labels/{train,val,test}/*.txt
    dst/data.yaml, dst/split.json, dst/stats.json
"""
from __future__ import annotations

import argparse
import json
import random
import shutil
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from pathlib import Path

IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


# --------------------------------------------------------------------------- 标注解析
def parse_voc(xml_path: Path):
    """返回 [(raw_name, x1, y1, x2, y2)]，像素坐标。"""
    root = ET.parse(xml_path).getroot()
    size = root.find("size")
    w = float(size.findtext("width")) if size is not None and size.findtext("width") else None
    h = float(size.findtext("height")) if size is not None and size.findtext("height") else None
    boxes = []
    for obj in root.iter("object"):
        name = (obj.findtext("name") or "").strip()
        box = obj.find("bndbox")
        if box is None:
            continue
        x1, y1 = float(box.findtext("xmin")), float(box.findtext("ymin"))
        x2, y2 = float(box.findtext("xmax")), float(box.findtext("ymax"))
        boxes.append((name, x1, y1, x2, y2))
    return boxes, (w, h)


def parse_labelme(json_path: Path):
    data = json.loads(json_path.read_text(encoding="utf-8"))
    w, h = data.get("imageWidth"), data.get("imageHeight")
    boxes = []
    for sh in data.get("shapes", []):
        pts = sh.get("points") or []
        if len(pts) < 2:
            continue
        xs = [p[0] for p in pts]
        ys = [p[1] for p in pts]
        boxes.append((sh.get("label", ""), min(xs), min(ys), max(xs), max(ys)))
    return boxes, (w, h)


def load_coco(json_path: Path):
    """返回 {file_stem: [(name, x1,y1,x2,y2)]} 与 {file_stem: (w,h)}"""
    data = json.loads(json_path.read_text(encoding="utf-8"))
    cats = {c["id"]: c["name"] for c in data.get("categories", [])}
    per_img = defaultdict(list)
    for a in data.get("annotations", []):
        x, y, w, h = a["bbox"]
        cname = cats.get(a.get("category_id"), str(a.get("category_id")))
        per_img[a["image_id"]].append((cname, x, y, x + w, y + h))
    by_stem, sizes = {}, {}
    for im in data.get("images", []):
        stem = Path(im["file_name"]).stem
        by_stem[stem] = per_img.get(im["id"], [])
        sizes[stem] = (im.get("width"), im.get("height"))
    return by_stem, sizes


# --------------------------------------------------------------------------- 收集
def collect_images(src: Path):
    imgs = {}
    for p in src.rglob("*"):
        if p.is_file() and p.suffix.lower() in IMG_EXT:
            imgs.setdefault(p.stem, p)  # 同名取第一个，避免 IMAGES/images 重复
    return imgs


def find_xml(src: Path):
    idx = {}
    for p in src.rglob("*"):
        if p.is_file() and p.suffix.lower() == ".xml":
            idx.setdefault(p.stem, p)
    return idx


def find_labelme(src: Path):
    idx = {}
    for p in src.rglob("*.json"):
        if p.name in ("split.json", "stats.json") or p.suffix not in (".json",):
            continue
        try:
            if '"shapes"' in p.read_text(encoding="utf-8", errors="ignore")[:200000]:
                idx.setdefault(p.stem, p)
        except Exception:
            pass
    return idx


def find_coco(src: Path):
    for p in sorted(src.rglob("*.json")):
        try:
            head = p.read_text(encoding="utf-8", errors="ignore")[:200000]
        except Exception:
            continue
        if '"annotations"' in head and '"categories"' in head:
            return p
    return None


def probe(src: Path):
    imgs = collect_images(src)
    print(f"[PROBE] 图像 {len(imgs)} 张")
    xmls, lms = find_xml(src), find_labelme(src)
    print(f"[PROBE] VOC XML {len(xmls)} 个 / LabelMe JSON {len(lms)} 个 / COCO {find_coco(src)}")
    names = Counter()
    sample = None
    for stem in list(imgs)[:5]:
        if stem in xmls:
            boxes, _ = parse_voc(xmls[stem])
            sample = (xmls[stem], boxes)
            for b in boxes:
                names[b[0]] += 1
            break
        if stem in lms:
            boxes, _ = parse_labelme(lms[stem])
            sample = (lms[stem], boxes)
            for b in boxes:
                names[b[0]] += 1
            break
    if sample:
        print(f"[PROBE] 标注样例 {sample[0]}")
        print(f"[PROBE] 解析结果 {sample[1][:3]}")
    print(f"[PROBE] 类名（前 20）: {dict(list(names.items())[:20])}")


# --------------------------------------------------------------------------- 主流程
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--dst")
    ap.add_argument("--classes", default="", help="逗号分隔的类名顺序，必须与论文一致")
    ap.add_argument("--format", default="auto", choices=["auto", "voc", "labelme", "coco"])
    ap.add_argument("--split", default="0.7,0.2,0.1")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--probe", action="store_true", help="只打印标注概况，不转换")
    ap.add_argument("--normalize", action="store_true",
                    help="把类名统一为小写并用下划线替换 - / . / 空格（如 rolled-in_scale -> rolled_in_scale）")
    args = ap.parse_args()

    def norm(s: str) -> str:
        if not args.normalize:
            return s
        out = "".join(ch if (ch.isalnum() or ch in "_-") else "_" for ch in s.strip().lower())
        return out.replace("-", "_")

    src = Path(args.src)
    if args.probe or not args.dst:
        probe(src)
        return

    dst = Path(args.dst)
    imgs = collect_images(src)
    xmls, lms, coco = find_xml(src), find_labelme(src), find_coco(src)

    fmt = args.format
    if fmt == "auto":
        fmt = "voc" if xmls else ("labelme" if lms else ("coco" if coco else "voc"))
    print(f"[INFO] 图像 {len(imgs)} 张，标注格式 {fmt}")

    coco_boxes, coco_sizes = (load_coco(coco) if (fmt == "coco" and coco) else ({}, {}))

    raw = []  # (img_path, [(name,x1,y1,x2,y2)], (w,h))
    for stem, img in imgs.items():
        if fmt == "voc" and stem in xmls:
            boxes, size = parse_voc(xmls[stem])
        elif fmt == "labelme" and stem in lms:
            boxes, size = parse_labelme(lms[stem])
        elif fmt == "coco" and stem in coco_boxes:
            boxes, size = coco_boxes[stem], coco_sizes.get(stem, (None, None))
        else:
            continue
        if not size or not size[0] or not size[1]:
            try:
                from PIL import Image
                size = Image.open(img).size
            except Exception:
                continue
        raw.append((img, boxes, size))
    if not raw:
        raise SystemExit(f"[ERR] 没有解析出任何标注，请先运行 --probe 检查格式")

    # 类名：命令行优先；否则用出现频次从高到低（不推荐，论文必须固定顺序）
    if args.classes.strip():
        classes = [norm(c) for c in args.classes.split(",") if c.strip()]
    else:
        cnt = Counter(norm(b[0]) for _, bx, _ in raw for b in bx)
        classes = [k for k, _ in cnt.most_common()]
        print(f"[WARN] 未指定 --classes，自动按频次排序：{classes}（论文中请显式固定顺序）")
    name2id = {n: i for i, n in enumerate(classes)}

    random.seed(args.seed)
    random.shuffle(raw)
    n = len(raw)
    r_tr, r_va, _ = [float(x) for x in args.split.split(",")]
    i1, i2 = int(n * r_tr), int(n * r_tr) + int(n * r_va)
    splits = {"train": raw[:i1], "val": raw[i1:i2], "test": raw[i2:]}

    for sub in ["images/train", "images/val", "images/test", "labels/train", "labels/val", "labels/test"]:
        (dst / sub).mkdir(parents=True, exist_ok=True)

    manifest, stats = {}, {"classes": classes, "seed": args.seed, "format": fmt, "per_split": {}, "boxes": {}}
    skipped = Counter()
    for split, items in splits.items():
        names = []
        for img, boxes, (w, h) in items:
            lines = []
            for (cname, x1, y1, x2, y2) in boxes:
                cname = norm(cname)
                if cname not in name2id:
                    skipped[cname] += 1
                    continue
                x1, x2 = sorted([max(0.0, x1), min(w, x2)])
                y1, y2 = sorted([max(0.0, y1), min(h, y2)])
                if x2 - x1 < 1 or y2 - y1 < 1:
                    continue
                lines.append(f"{name2id[cname]} {(x1 + x2) / 2 / w:.6f} {(y1 + y2) / 2 / h:.6f} "
                             f"{(x2 - x1) / w:.6f} {(y2 - y1) / h:.6f}")
            shutil.copy2(img, dst / "images" / split / img.name)
            (dst / "labels" / split / f"{img.stem}.txt").write_text("\n".join(lines), encoding="utf-8")
            names.append(img.name)
        manifest[split] = names
        stats["per_split"][split] = len(names)
        print(f"[INFO] {split}: {len(names)} 张")

    # 统计（按图像计，可直接进论文 Table 1）
    for idx, c in enumerate(classes):
        imgs_with = sum(1 for _, bx, _ in raw if any(name2id.get(norm(b[0])) == idx for b in bx))
        boxes_n = sum(1 for _, bx, _ in raw for b in bx if name2id.get(norm(b[0])) == idx)
        stats["boxes"][c] = {"images": imgs_with, "boxes": boxes_n}
        print(f"[INFO] {c:<16} 含该类图像 {imgs_with:5d}  框数 {boxes_n:5d}")

    if skipped:
        print(f"[WARN] 以下标注类名不在 --classes 中，已跳过：{dict(skipped)}")

    (dst / "split.json").write_text(
        json.dumps({"seed": args.seed, "classes": classes, "files": manifest}, ensure_ascii=False, indent=2),
        encoding="utf-8")
    (dst / "stats.json").write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
    (dst / "data.yaml").write_text(
        f"path: {dst.resolve().as_posix()}\n"
        "train: images/train\nval: images/val\ntest: images/test\n"
        f"nc: {len(classes)}\nnames: [" + ", ".join(classes) + "]\n", encoding="utf-8")
    print(f"[OK] 完成：{dst/'data.yaml'}")


if __name__ == "__main__":
    main()
