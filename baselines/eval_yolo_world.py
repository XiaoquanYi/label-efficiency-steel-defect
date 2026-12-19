"""
基线 1：YOLO-World v2-s（CVPR 2024，ultralytics 原生零样本检测）。

为什么用它替代 OV-YOLO：
  * OV-YOLO 需要 LVIS 伪标签重训，工程量大且与本文主干不同源，对比不干净；
  * YOLO-World 的主干就是 YOLOv8s（与本文完全相同），零样本、不微调，
    是"同容量、同架构、有开放词汇能力"的最强对照，审稿人挑不出结构差异。

用法：
    python baselines/eval_yolo_world.py --root datasets/OV/neu_fold0 --split test_unseen
    python baselines/eval_yolo_world.py --root datasets/OV/neu_fold0 --prompt-style full

注意：conf 默认给到 0.001（比常规 0.25 低两个数量级），是为了给基线"最优机会"。
工业缺陷不在 LVIS 词表里，阈值稍高就会全空——如果连 0.001 都检不出，这本身
就是本文动机的实证（通用 OV 检测器的词表先验在工业缺陷上失效）。
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "baselines"))

from baselines.eval_common import (build_gts, evaluate_dets, load_ov_split,  # noqa: E402
                                   prompt_texts, save_result, scale_boxes_to_pixels)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="datasets/OV/neu_fold0")
    ap.add_argument("--split", default="test_unseen")
    ap.add_argument("--profile", default="neu")
    ap.add_argument("--prompt-style", default="name", choices=["name", "full"])
    ap.add_argument("--weights", default="yolov8s-worldv2.pt")
    ap.add_argument("--conf", type=float, default=0.001)
    ap.add_argument("--iou", type=float, default=0.7)
    ap.add_argument("--limit", type=int, default=0, help="只跑前 N 张（调试用）")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()

    from data.ov_split import PROFILES
    prof = PROFILES[a.profile]
    classes = prof["unseen"] if a.split == "test_unseen" else prof["visible"]
    prompts = prompt_texts(classes, a.prompt_style, a.profile)
    print(f"[INFO] 类别 {classes}")
    print(f"[INFO] prompt({a.prompt_style}) = {prompts}")

    items = load_ov_split(a.root, a.split, a.limit)
    print(f"[INFO] {len(items)} 张图，GT 框 {sum(len(i['cls']) for i in items)}")

    from ultralytics import YOLOWorld
    model = YOLOWorld(a.weights)
    model.set_classes(prompts)

    dets = []
    n_box = 0
    for k, it in enumerate(items):
        r = model.predict(it["path"], conf=a.conf, iou=a.iou, verbose=False)[0]
        b = r.boxes
        dets.append({"boxes": b.xyxy.cpu(), "scores": b.conf.cpu(),
                     "cls": b.cls.cpu().float()})
        n_box += len(b)
        if (k + 1) % 40 == 0:
            print(f"  {k+1}/{len(items)}  累计框 {n_box}")

    # GT 归一化 -> 像素（YOLO-World 输出已是原图像素坐标）
    gts_items = []
    for it in items:
        with Image.open(it["path"]) as im:
            w, h = im.size
        g = {"path": it["path"], "boxes": it["boxes"].clone(), "cls": it["cls"].clone()}
        gts_items.append(g)
        g["boxes"][:, [0, 2]] *= w
        g["boxes"][:, [1, 3]] *= h

    gts = build_gts(gts_items)
    res = evaluate_dets(dets, gts, len(classes), verbose=True)
    payload = {
        "baseline": "YOLO-World v2-s", "weights": a.weights,
        "root": str(a.root), "split": a.split, "prompt_style": a.prompt_style,
        "prompts": prompts, "classes": classes,
        "conf": a.conf, "iou": a.iou, "n_images": len(items),
        "n_boxes_pred": n_box,
        # 主指标用 strict（全类平均，零检出记 0），与本文方法可比
        "mAP50": res["mAP50_strict"], "mAP50_95": res["mAP50_95_strict"],
        "mAP50_official_excl_empty": res["mAP50"],
        "n_classes_with_ap": res["n_classes_with_ap"],
        "ap50_per_class": res["ap50_per_class"],
        "precision": res["precision"], "recall": res["recall"],
    }
    out = a.out or str(Path("runs/baselines") /
                       f"yolo_world_{a.split}_{a.prompt_style}.json")
    save_result(out, payload)
    print(f"[SUMMARY] YOLO-World mAP50(strict)={res['mAP50_strict']:.4f}  "
          f"mAP50-95={res['mAP50_95_strict']:.4f}  "
          f"有效类 {res['n_classes_with_ap']}/{len(classes)}  框 {n_box}")
    print(f"          逐类 AP50 = {res['ap50_per_class']}")


if __name__ == "__main__":
    main()
