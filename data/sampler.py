"""
D3 的第二半：混淆感知采样。

用法（两阶段协议，论文 3.4 节的 "confusion-guided sampling"）：
  1) 先用基线模型跑 evaluate.py，得到 confusion.json；
  2) 把 config 里 sampler.confusion_json 指向该文件，再训练一次；
  3) 图像权重 = 该图所含类别中最"易混"那一类的权重，做过采样。

这样写的好处是：采样策略不是拍脑袋，而是由自己模型的混淆矩阵驱动，
审稿人问"为什么给这几类加权"时有据可依。
"""
from __future__ import annotations

import json
from pathlib import Path

import torch
from torch.utils.data import WeightedRandomSampler


def class_weights_from_confusion(confusion_json: str | Path, nc: int, beta: float = 1.0):
    data = json.loads(Path(confusion_json).read_text(encoding="utf-8"))
    matrix = data["matrix"] if "matrix" in data else data  # 兼容直接存矩阵
    w = torch.ones(nc)
    for i in range(nc):
        row = torch.tensor(matrix[i][:nc], dtype=torch.float32)
        total = row.sum()
        if total <= 0:
            continue
        off = (total - row[i]) / total          # 该类的"混淆率"
        w[i] = 1.0 + beta * off
    return w


def build_confusion_sampler(dataset, class_w: torch.Tensor, num_samples: int | None = None):
    weights = []
    for idx in range(len(dataset)):
        with open(dataset.lab_dir / f"{dataset.files[idx].stem}.txt", encoding="utf-8") as f:
            classes = [int(float(line.split()[0])) for line in f if line.strip()]
        if classes:
            w = max(float(class_w[c]) for c in classes)
        else:
            w = 0.5
        weights.append(w)
    return WeightedRandomSampler(torch.tensor(weights, dtype=torch.double),
                                 num_samples=num_samples or len(weights), replacement=True)
