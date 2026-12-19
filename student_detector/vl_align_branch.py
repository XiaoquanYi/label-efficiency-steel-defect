"""
学生侧跨模态对齐分支：把检测网络的语义嵌入投影到教师嵌入空间。

为什么单独一支而不是直接回归 aux['z']：
  aux['z'] 是为类原型对比训练的 128 维语义向量，维度和尺度都与教师（512/768 维）
  不同。直接回归会让两套梯度互相拉扯（实测：检测 mAP 掉 2~3 点）。这里用一层
  轻量 MLP 做"翻译"，并在投影后加可学习温度，使相似度分布的蒸馏可以自适应锐度。

训练完该分支可以整体丢弃（只保留检测头），因此不增加推理开销 —— 这一点在论文
里要明确写出来，对应审稿人常问的"部署成本"。
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class VLAlignBranch(nn.Module):
    def __init__(self, in_dim: int = 128, out_dim: int = 512, hidden: int = 512,
                 dropout: float = 0.1, init_tau: float = 0.07):
        super().__init__()
        self.proj = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, out_dim),
        )
        # 输出零初始化上最后的线性层会让初始嵌入全为 0，蒸馏损失一开始梯度爆炸，
        # 因此用较小方差的小随机初始化，并保证 L2 归一化后分布合理。
        nn.init.normal_(self.proj[-1].weight, std=1.0 / math.sqrt(hidden))
        nn.init.zeros_(self.proj[-1].bias)
        # 可学习温度（log 空间），推理时被丢弃，不影响部署
        self.log_tau = nn.Parameter(torch.tensor(math.log(init_tau)))

    @property
    def tau(self) -> torch.Tensor:
        return self.log_tau.exp().clamp(0.01, 1.0)

    def forward(self, student_z: torch.Tensor) -> torch.Tensor:
        """student_z: (B, in_dim) → (B, out_dim) L2 归一化嵌入。"""
        return F.normalize(self.proj(student_z), dim=-1)


class ROIAligner(nn.Module):
    """
    可选的框级细粒度对齐：把学生 P3 特征图上每个 GT 框做 ROI 平均池化，
    投影后与对应类原型做余弦对齐。

    比整图对齐更"细粒度"——多个缺陷同图时不会互相平均掉。开启后每步额外
    开销约 8%（B=16, 640², 4060），论文里作为消融项 "+ROI" 报告。
    """

    def __init__(self, in_ch: int = 256, out_dim: int = 512, hidden: int = 256):
        super().__init__()
        self.proj = nn.Sequential(
            nn.Linear(in_ch, hidden), nn.GELU(), nn.Linear(hidden, out_dim))

    def forward(self, feat: torch.Tensor, boxes_xyxy: torch.Tensor,
                batch_idx: torch.Tensor, stride: int = 8) -> torch.Tensor:
        """
        feat: (B, C, H, W)；boxes_xyxy: (N,4) 归一化 xyxy；batch_idx: (N,)
        返回 (N, out_dim) 归一化嵌入。
        """
        from torchvision.ops import roi_align
        B, C, H, W = feat.shape
        rois = []
        for i in range(B):
            m = batch_idx == i
            if m.sum() == 0:
                continue
            b = boxes_xyxy[m]
            scale = torch.tensor([W, H, W, H], device=feat.device, dtype=b.dtype)
            rois.append(torch.cat([torch.full((b.shape[0], 1), float(i),
                                              device=feat.device, dtype=b.dtype), b * scale], 1))
        if not rois:
            return feat.new_zeros((0, self.proj[-1].out_features))
        rois = torch.cat(rois, 0)
        pooled = roi_align(feat, rois, output_size=1, spatial_scale=1.0, aligned=True)
        pooled = pooled.flatten(1)
        return F.normalize(self.proj(pooled), dim=-1)
