"""
生成一个"假 NEU-DET"，用于在没有真实数据/没有 GPU 的机器上验证整条流水线。
它不是实验数据，只用来确认：数据加载、mosaic、损失、评估、导出都能跑通。

用法：
    python tools/make_dummy_data.py --dst datasets/DUMMY --train 60 --val 20
"""
from __future__ import annotations

import argparse
import random
from pathlib import Path

import cv2
import numpy as np

CLASSES = ["crazing", "inclusion", "patches", "pitted_surface", "rolled_in_scale", "scratches"]


def draw(img, cls, rng):
    h, w = img.shape[:2]
    if cls == 0:      # 网状裂纹：细线
        for _ in range(12):
            x1, y1 = rng.integers(10, w - 10, 2)
            x2, y2 = x1 + rng.integers(-30, 30), y1 + rng.integers(10, 40)
            cv2.line(img, (int(x1), int(y1)), (int(x2), int(y2)), 40, 1)
    elif cls == 1:    # 夹杂：深色条
        x, y = rng.integers(20, w - 60, 2)
        cv2.rectangle(img, (int(x), int(y)), (int(x + rng.integers(20, 55)), int(y + rng.integers(6, 14))), 30, -1)
    elif cls == 2:    # 斑块：亮色大块
        x, y = rng.integers(10, w - 70, 2)
        cv2.rectangle(img, (int(x), int(y)), (int(x + rng.integers(40, 70)), int(y + rng.integers(40, 70))), 200, -1)
    elif cls == 3:    # 麻点：密集小黑点
        for _ in range(rng.integers(30, 60)):
            px, py = rng.integers(5, w - 5, 2)
            cv2.circle(img, (int(px), int(py)), int(rng.integers(1, 3)), 60, -1)
    elif cls == 4:    # 氧化皮：宽条带
        y = rng.integers(10, h - 15)
        cv2.rectangle(img, (5, int(y)), (w - 5, int(y + rng.integers(6, 12))), 150, -1)
    else:             # 划痕：长线
        x1, y1 = rng.integers(10, w - 10, 2)
        cv2.line(img, (int(x1), int(y1)), (int(x1 + rng.integers(60, 120)), int(y1 + rng.integers(-20, 20))), 220, 2)


def make_split(root: Path, n: int, split: str, rng):
    (root / "images" / split).mkdir(parents=True, exist_ok=True)
    (root / "labels" / split).mkdir(parents=True, exist_ok=True)
    for i in range(n):
        img = np.full((200, 200, 3), rng.integers(90, 130), np.uint8)
        labels = []
        for _ in range(rng.integers(1, 4)):
            cls = int(rng.integers(0, 6))
            draw(img, cls, rng)
            cx, cy = rng.uniform(0.25, 0.75, 2)
            bw, bh = rng.uniform(0.15, 0.45, 2)
            labels.append(f"{cls} {cx:.4f} {cy:.4f} {bw:.4f} {bh:.4f}")
        cv2.imwrite(str(root / "images" / split / f"{split}_{i:04d}.jpg"), img)
        (root / "labels" / split / f"{split}_{i:04d}.txt").write_text("\n".join(labels), encoding="utf-8")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dst", default="datasets/DUMMY")
    ap.add_argument("--train", type=int, default=60)
    ap.add_argument("--val", type=int, default=20)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)
    root = Path(a.dst)
    make_split(root, a.train, "train", rng)
    make_split(root, a.val, "val", rng)
    make_split(root, a.val, "test", rng)
    (root / "data.yaml").write_text(
        f"path: {root.resolve().as_posix()}\ntrain: images/train\nval: images/val\ntest: images/test\n"
        f"nc: 6\nnames: {CLASSES}\n", encoding="utf-8")
    print(f"[OK] 合成数据已生成：{root}（{a.train} train / {a.val} val）")


if __name__ == "__main__":
    main()
