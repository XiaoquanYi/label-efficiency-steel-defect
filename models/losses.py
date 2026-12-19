"""
训练期附加损失（D1 解耦约束 + D3 类原型正则）。

总损失：
    L = L_det(v8: box + cls + dfl)
      + λ1 * HSIC(h_hf, h_sem)          纹理/语义统计独立
      + λ2 * L_proto                    类原型对比（把类间相似度变成可优化信号）
      + λ3 * L_aux                      辅助余弦分类器（按类间相似度自适应 margin）
      + λ4 * mean(gate)                 门控稀疏，防止纹理分支替代主干

这些项只在训练时计算，推理零开销 —— 论文里要明确写这一点，是"轻量"叙事的一部分。
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def pairwise_sq_dist(x: torch.Tensor) -> torch.Tensor:
    d = torch.cdist(x, x, p=2).pow(2)
    return d


def hsic_rbf(x: torch.Tensor, y: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """归一化 HSIC（RBF 核，median heuristic）。x:(B,C1), y:(B,C2)。"""
    n = x.shape[0]
    if n < 4:
        return x.new_zeros(())
    dx = pairwise_sq_dist(x)
    dy = pairwise_sq_dist(y)
    sx = dx.detach().median().clamp(min=eps)
    sy = dy.detach().median().clamp(min=eps)
    K = torch.exp(-dx / (2 * sx))
    L = torch.exp(-dy / (2 * sy))
    Kc = K - K.mean(0, keepdim=True) - K.mean(1, keepdim=True) + K.mean()
    Lc = L - L.mean(0, keepdim=True) - L.mean(1, keepdim=True) + L.mean()
    hsic = (Kc * Lc).sum() / (n - 1) ** 2
    # 用 sqrt(HSIC) 做尺度无关的相关系数近似，便于跨 batch 稳定。
    # 注意必须加 1e-8：sqrt 在 0 点导数为无穷大，一旦某步 HSIC≈0（例如关闭高频分支、
    # hf_pool 恒为 0），即使该项 λ=0，反向传播里 0×inf 仍会得到 NaN 并污染整个骨干。
    return (hsic.clamp(min=0) + 1e-8).sqrt()


class PrototypeBank(nn.Module):
    """动量更新的类原型 + 对比损失（D3）。"""

    def __init__(self, nc: int, dim: int = 128, momentum: float = 0.99, temp: float = 0.07):
        super().__init__()
        self.nc, self.dim = nc, dim
        self.momentum = momentum
        self.temp = temp
        self.register_buffer("proto", torch.zeros(nc, dim))
        self.register_buffer("ready", torch.zeros(nc))
        # 类频率加权（默认全 1，即与原实现完全等价）。用于极小样本类：
        # 每类原型由该类正样本的平均特征给出，样本越少原型方差越大；
        # 按 (N_c/N̄)^α 给原型降权/加权，可避免稀有类的高方差原型污染共享语义空间。
        self.register_buffer("cweight", torch.ones(nc))

    @torch.no_grad()
    def set_class_weight(self, w: torch.Tensor):
        self.cweight.copy_(w.float().clamp(min=1e-3))

    @torch.no_grad()
    def update(self, z: torch.Tensor, y: torch.Tensor):
        z = F.normalize(z.detach(), dim=1)
        for c in range(self.nc):
            m = y[:, c] > 0.5
            if m.any():
                mean = F.normalize(z[m].mean(0), dim=0)
                if self.ready[c] == 0:
                    self.proto[c] = mean
                    self.ready[c] = 1
                else:
                    self.proto[c] = F.normalize(
                        self.momentum * self.proto[c] + (1 - self.momentum) * mean, dim=0)

    def forward(self, z: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        ready = self.ready > 0.5
        if ready.sum() < 2:
            return z.new_zeros(())
        z = z / z.norm(dim=1, keepdim=True).clamp_min(1e-6)
        # 只对已就绪的类做归一化对比：未就绪类的原型是零向量，F.normalize 在零点的
        # 反向传播同样会给出异常梯度，必须排除在计算图之外。
        proto = self.proto[ready].detach()
        proto = proto / proto.norm(dim=1, keepdim=True).clamp_min(1e-6)
        sim = z @ proto.t() / self.temp
        logp = F.log_softmax(sim, dim=1)
        mask = (y > 0.5)[:, ready]
        if mask.sum() == 0:
            return z.new_zeros(())
        # 类频率加权：默认 cweight 全 1，此时与未加权写法逐位等价
        wgt = self.cweight[ready].unsqueeze(0) * mask.float()
        if float(wgt.sum()) <= 0:
            return z.new_zeros(())
        return -(logp * wgt).sum() / wgt.sum()

    @torch.no_grad()
    def class_similarity(self) -> torch.Tensor:
        """类原型两两余弦相似度（用于自适应 margin 与论文热力图）。"""
        p = F.normalize(self.proto, dim=1)
        return p @ p.t()


class AuxCosineClassifier(nn.Module):
    """辅助余弦分类头：margin 由"类间相似度"决定（越像 margin 越大）。"""

    def __init__(self, nc: int, dim: int = 128, scale: float = 10.0, beta: float = 0.5):
        super().__init__()
        self.w = nn.Parameter(torch.randn(nc, dim) * 0.01)
        self.scale = scale
        self.beta = beta
        self.register_buffer("margin", torch.zeros(nc))

    @torch.no_grad()
    def sync_margin(self, proto_sim: torch.Tensor):
        # 与"最相似的另一个类"的相似度越高，margin 越大
        s = proto_sim.clone()
        s.fill_diagonal_(-1.0)
        self.margin.copy_(self.beta * s.max(dim=1).values.clamp(min=0))

    def forward(self, z: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        w = F.normalize(self.w, dim=1)
        logits = self.scale * (F.normalize(z, dim=1) @ w.t())
        logits = logits + self.margin.unsqueeze(0) * y   # 只抬升正类，等价于角度 margin
        return F.binary_cross_entropy_with_logits(logits, y)


def multihot(batch: dict, nc: int, device) -> torch.Tensor:
    y = torch.zeros(batch["img"].shape[0], nc, device=device)
    idx = batch["batch_idx"].long()
    cls = batch["cls"].long()
    y[idx, cls] = 1.0
    return y


class ExtraLoss(nn.Module):
    """把 aux 输出与 batch 组装成附加损失，便于训练脚本调用与单独记录。"""

    def __init__(self, cfg: dict, nc: int, dim: int = 128, class_counts=None):
        super().__init__()
        lc = cfg["loss"]
        self.lam_hsic = float(lc["hsic"])
        self.lam_proto = float(lc["proto"])
        self.lam_aux = float(lc["aux"])
        self.lam_gate = float(lc["gate_l1"])
        self.nc = nc
        self.proto = PrototypeBank(nc, dim, momentum=float(lc["proto_momentum"]),
                                   temp=float(lc["temp"]))
        self.clf = AuxCosineClassifier(nc, dim, beta=float(lc["margin_beta"]))
        # 类频率加权：alpha=0（默认）时权重全 1，行为与原来的等权对比损失完全一致
        self.class_alpha = float(lc.get("proto_class_alpha", 0.0))
        self.class_w = None
        if self.class_alpha > 0 and class_counts is not None:
            c = torch.as_tensor(class_counts, dtype=torch.float32).clamp(min=1.0)
            # 按类频率正向加权：样本越多的类，其原型估计方差越小、越可信。
            # 极小样本类的原型由十几到几十个框估计，方向接近噪声，如果让它以与
            # 其它类相同的权重进入对比损失的 softmax 分母，就会成为所有类的错误
            # 负例，同时把本类正样本推向一个噪声目标。降权即切断这条污染路径。
            w = (c / c.mean()).pow(self.class_alpha)
            w = w / w.mean()                      # 归一化到均值 1，保证总损失量纲不变
            self.proto.set_class_weight(w)
            self.class_w = w
            print("[INFO] 原型对比按类频率加权 (α=%.2f)：" % self.class_alpha
                  + ", ".join(f"c{i}={v:.2f}" for i, v in enumerate(w.tolist())))

    def forward(self, aux: dict, batch: dict, update_proto: bool = True):
        # 用特征所在设备，而不是 batch["img"] —— 训练脚本会把图片搬到 GPU 但 batch 字典里
        # 往往还是 CPU 张量，早期版本因此报 "found at least two devices"
        device = aux["z"].device
        y = multihot(batch, self.nc, device)
        z = aux["z"]
        if update_proto and self.proto.training:
            self.proto.update(z, y)
        # λ=0 的项直接不计算，避免"0 × 异常梯度 = NaN"这条隐蔽的污染路径
        l_hsic = hsic_rbf(aux["hf_pool"], aux["sem_pool"]) if self.lam_hsic > 0 else z.new_zeros(())
        l_proto = self.proto(z, y) if self.lam_proto > 0 else z.new_zeros(())
        if float(self.proto.ready.sum()) >= 2:
            self.clf.sync_margin(self.proto.class_similarity())
        l_aux = self.clf(z, y) if self.lam_aux > 0 else z.new_zeros(())
        l_gate = aux["gate"].mean() if self.lam_gate > 0 else z.new_zeros(())
        total = (self.lam_hsic * l_hsic + self.lam_proto * l_proto
                 + self.lam_aux * l_aux + self.lam_gate * l_gate)
        return total, {
            "hsic": l_hsic.detach(), "proto": l_proto.detach(),
            "aux": l_aux.detach(), "gate": l_gate.detach(),
        }
