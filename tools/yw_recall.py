"""
YOLO-World 的"类无关召回"上限诊断。

为什么单独测这个
----------------
YOLO-World 在 NEU test_unseen 上的 strict mAP50 只有 0.1924，但 mAP 低可能只是
"框出来了、类别打错"。如果我们把它的候选框全部当成"有缺陷"（忽略类别），召回仍有
0.4 以上，那么用 CLIP 少样本对框重打分就有真正的提升空间；若类无关召回本身只有
0.2，这条路的天花板就是 0.2，不值得投入。

用法
----
& $py tools\yw_recall.py --root datasets\OV\neu_fold0 --split test_unseen
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "baselines"))

from baselines.eval_common import load_ov_split, prompt_texts   # noqa: E402
from torchvision.ops import box_iou, nms                        # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="datasets/OV/neu_fold0")
    ap.add_argument("--split", default="test_unseen")
    ap.add_argument("--profile", default="neu")
    ap.add_argument("--prompt-style", default="name", choices=["name", "full"])
    ap.add_argument("--weights", default="yolov8s-worldv2.pt")
    ap.add_argument("--nms-iou", type=float, default=0.7)
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()

    from data.ov_split import PROFILES
    prof = PROFILES[a.profile]
    classes = prof["unseen"] if a.split == "test_unseen" else prof["visible"]
    prompts = prompt_texts(classes, a.prompt_style, a.profile)
    items = load_ov_split(a.root, a.split, 0)
    print(f"[INFO] {len(items)} 图 / GT {sum(len(i['cls']) for i in items)} 框 / 类 {classes}")

    from ultralytics import YOLOWorld
    from PIL import Image
    model = YOLOWorld(a.weights)
    model.set_classes(prompts)

    # 缓存每图的全部候选框（低阈值）
    cache = []
    for k, it in enumerate(items):
        r = model.predict(it["path"], conf=0.0001, iou=a.nms_iou, max_det=300,
                          verbose=False, device=a.device)[0]
        cache.append({"boxes": r.boxes.xyxy.cpu(), "scores": r.boxes.conf.cpu()})
        if (k + 1) % 60 == 0:
            print(f"  {k+1}/{len(items)}")

    for conf in (0.0001, 0.001, 0.005, 0.01, 0.05):
        tot = hit = 0
        nbox = 0
        per = [0, 0, 0]
        pn = [0, 0, 0]
        for it, c in zip(items, cache):
            keep = c["scores"] >= conf
            bx = c["boxes"][keep]
            nbox += len(bx)
            with Image.open(it["path"]) as im:
                w, h = im.size
            gb = it["boxes"].clone()
            gb[:, [0, 2]] *= w
            gb[:, [1, 3]] *= h
            gc = it["cls"]
            for j in range(len(gb)):
                tot += 1
                pn[int(gc[j])] += 1
                if len(bx) == 0:
                    continue
                if float(box_iou(bx, gb[j:j + 1])[:, 0].max()) >= 0.5:
                    hit += 1
                    per[int(gc[j])] += 1
        print(f"conf={conf:<7} 类无关召回@0.5 = {hit / max(tot, 1):.4f}  "
              f"逐类={[round(per[i] / max(pn[i], 1), 3) for i in range(3)]}  "
              f"框/图={nbox / len(items):.1f}")


if __name__ == "__main__":
    main()
