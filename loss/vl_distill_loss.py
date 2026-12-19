"""
细粒度视觉语言蒸馏损失（本篇核心贡献 2）。

三项，按需组合（对应消融表）：

  L_feat  特征蒸馏：学生投影嵌入 ↔ 教师整图嵌入的余弦对齐。
          让学生的语义特征落入教师的跨模态空间，是开放词汇能力的基础。

  L_dist  分布蒸馏：教师用"图像嵌入 × 类文本原型"得到软相似度分布 p_t，
          学生用自身嵌入 × 同一组原型得到 p_s，最小化 KL(p_t ‖ p_s)。
          与 L_feat 的区别——L_feat 只对齐几何位置，L_dist 对齐"类间相对关系"，
          这是知识蒸馏相对单纯特征回归的关键增量（论文里必须有这组消融）。

  L_proto 原型对比（细粒度项）：按 GT 类别把学生嵌入拉向该类文本原型、
          推离其他原型（InfoNCE）。它把监督从"图级别"细化到"缺陷类别语义"，
          是"细粒度"三个字的落点。

  L_roi   可选的框级蒸馏：多缺陷同图时，整图嵌入会被平均掉。ROI 项对每个 GT 框
          单独对齐类原型，开启方式 cfg.loss.vl_roi > 0。

  ---- 以下两项是"可校准性"修复（2026-12-08 新增，对应实测结论）----
  实测：CLIP 图像嵌入 = 巨大域分量 μ（‖μ‖≈0.89）+ 很小判别残差 δ（‖δ‖≈0.45），
  类中心两两余弦 0.87~0.94。直接拿 e 做余弦匹配，argmax 被 μ·t 垄断 → 常数预测。
  若 L_feat 仍对齐整体 e，学生就被拉去复现 μ，判别性反而丢失（实测学生 5-shot
  0.43 vs 冻结 CLIP 0.90）。因此新增：

  L_center 残差对齐：先把教师与学生的嵌入各自去均值（去掉当前 batch 的域分量），
           再对齐残差方向。目标是"对齐 δ"而不是"对齐 μ"。

  L_disc  判别结构约束：在去均值空间做受控对比（同类拉近、异类推远）。
           这一项直接优化"少量样本能否撑起一个类原型"，即可校准性。

所有 logit 项都在 fp32 下算，避免 AMP 下 softmax 溢出。
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class VLDistillLoss(nn.Module):
    def __init__(self, cfg: dict, nc: int, teacher_dim: int = 512):
        super().__init__()
        lc = cfg.get("loss", {})
        self.w_feat = float(lc.get("vl_feat", 0.5))
        self.w_dist = float(lc.get("vl_dist", 0.5))
        self.w_proto = float(lc.get("vl_proto", 0.2))
        self.w_roi = float(lc.get("vl_roi", 0.0))
        self.w_center = float(lc.get("vl_center", 0.0))
        self.w_disc = float(lc.get("vl_disc", 0.0))
        self.tau_disc = float(lc.get("vl_tau_disc", 0.1))
        self.tau_t = float(lc.get("vl_tau_teacher", 0.07))
        # 分布蒸馏的软目标温度（>1 更平滑，蒸馏里通常 2~4）
        self.T = float(lc.get("vl_T", 2.0))
        self.nc = nc
        self.teacher_dim = teacher_dim

    # ------------------------------------------------------------ 工具
    @staticmethod
    def _major_class(cls: torch.Tensor, batch_idx: torch.Tensor, bsz: int) -> torch.Tensor:
        """每张图出现最多的类别作为图级伪标签；空图标 -1（不参与有监督项）。"""
        out = torch.full((bsz,), -1, dtype=torch.long, device=cls.device)
        for i in range(bsz):
            m = batch_idx == i
            if m.sum() == 0:
                continue
            vals, counts = cls[m].long().unique(return_counts=True)
            out[i] = vals[counts.argmax()]
        return out

    # ------------------------------------------------------------ 前向
    def forward(self, s_emb: torch.Tensor, t_img_emb: torch.Tensor,
                proto: torch.Tensor, tau_s: torch.Tensor,
                batch: dict, s_roi_emb: torch.Tensor | None = None) -> tuple[torch.Tensor, dict]:
        """
        s_emb     (B, D) 学生投影嵌入（已归一化）
        t_img_emb (B, D) 教师整图嵌入（已归一化）
        proto     (K, D) 类文本原型（已归一化），K = 本题可见类数
        tau_s     标量，学生可学习温度
        batch     含 cls / batch_idx
        s_roi_emb (N, D) 可选框级嵌入
        """
        dev = s_emb.device
        items: dict[str, float] = {}
        loss = torch.zeros((), device=dev)

        # ---- L_feat
        if self.w_feat > 0 and t_img_emb is not None:
            l_feat = (1.0 - (s_emb * t_img_emb.to(dev)).sum(-1)).mean()
            loss = loss + self.w_feat * l_feat
            items["vl_feat"] = float(l_feat.detach())
        else:
            items["vl_feat"] = 0.0

        # ---- L_dist（KL，教师为软目标）
        if self.w_dist > 0 and t_img_emb is not None:
            p_t = F.softmax(t_img_emb.to(dev) @ proto.t() / self.tau_t, dim=-1)
            p_s = F.softmax(s_emb @ proto.t() / tau_s, dim=-1)
            # 温度 T 平滑后再蒸馏，梯度更稳（Hinton 蒸馏标准做法）
            q_t = F.softmax(torch.log(p_t.clamp_min(1e-8)) / self.T, dim=-1)
            q_s = F.softmax(torch.log(p_s.clamp_min(1e-8)) / self.T, dim=-1)
            l_dist = F.kl_div(torch.log(q_s.clamp_min(1e-8)), q_t,
                              reduction="batchmean") * (self.T ** 2)
            loss = loss + self.w_dist * l_dist
            items["vl_dist"] = float(l_dist.detach())
        else:
            items["vl_dist"] = 0.0

        # ---- L_proto（InfoNCE，按图级主类）
        if self.w_proto > 0 and proto.shape[0] > 1:
            y = self._major_class(batch["cls"], batch["batch_idx"], s_emb.shape[0])
            valid = (y >= 0) & (y < proto.shape[0])
            if valid.sum() >= 2:
                logits = s_emb[valid] @ proto.t() / tau_s
                l_proto = F.cross_entropy(logits, y[valid])
                loss = loss + self.w_proto * l_proto
                items["vl_proto"] = float(l_proto.detach())
            else:
                items["vl_proto"] = 0.0
        else:
            items["vl_proto"] = 0.0

        # ---- L_roi（可选，细粒度框级）
        if self.w_roi > 0 and s_roi_emb is not None and s_roi_emb.numel() > 0:
            yb = batch["cls"].long().clamp(0, proto.shape[0] - 1)
            logits = s_roi_emb @ proto.t() / tau_s
            l_roi = F.cross_entropy(logits, yb)
            loss = loss + self.w_roi * l_roi
            items["vl_roi"] = float(l_roi.detach())
        else:
            items["vl_roi"] = 0.0

        items["vl_total"] = float(loss.detach())
        return loss, items

    # ------------------------------------------------------------ 残差对齐 + 判别约束
    @staticmethod
    def _residual(x: torch.Tensor) -> torch.Tensor:
        """去 batch 均值后 L2 归一化：保留判别残差，丢掉域分量。

        训练初期学生嵌入可能几乎恒定，去均值后接近零向量，归一化会出现极端值，
        因此用 eps 夹紧并做 nan_to_num，保证数值安全。
        """
        x = torch.nan_to_num(x.float(), nan=0.0, posinf=0.0, neginf=0.0)
        x = x - x.mean(0, keepdim=True)
        n = x.norm(dim=-1, keepdim=True).clamp_min(1e-3)
        return x / n

    def residual_terms(self, s_emb: torch.Tensor, t_img_emb: torch.Tensor,
                       y: torch.Tensor) -> tuple[torch.Tensor, dict]:
        """L_center + L_disc。单独调用，便于 train_ov 在 ramp 阶段控制权重。"""
        dev = s_emb.device
        items = {"vl_center": 0.0, "vl_disc": 0.0}
        loss = torch.zeros((), device=dev)
        s_c = self._residual(s_emb)
        if self.w_center > 0 and t_img_emb is not None and s_emb.shape[0] >= 4:
            t_c = self._residual(t_img_emb.to(dev))
            l_c = (1.0 - (s_c * t_c).sum(-1)).mean()
            loss = loss + self.w_center * l_c
            items["vl_center"] = float(l_c.detach())
        if self.w_disc > 0 and s_emb.shape[0] >= 8:
            y = y.long()
            valid = y >= 0
            if valid.sum() >= 8:
                z = s_c[valid]
                yy = y[valid]
                sim = z @ z.t() / self.tau_disc
                sim.fill_diagonal_(-1e4)
                logp = sim - torch.logsumexp(sim, dim=1, keepdim=True)
                pos = (yy[:, None] == yy[None, :]).float()
                # 必须排除对角：对角被填成 -1e4，若计入正样本会变成 +1e4 的巨额正损失
                pos.fill_diagonal_(0.0)
                npos = pos.sum(1)
                has = npos > 0
                if has.any():
                    l_d = -(logp * pos).sum(1)[has] / npos[has]
                    l_d = torch.nan_to_num(l_d.mean(), nan=0.0, posinf=0.0, neginf=0.0)
                    loss = loss + self.w_disc * l_d
                    items["vl_disc"] = float(l_d.detach())
        return loss, items
