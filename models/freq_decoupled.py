"""
D1：纹理—语义解耦检测器。

结构要点（与论文 3.2 节一一对应）：
  1) 固定高斯高通滤波把输入拆成高频纹理分量，high-frequency 分支在 1/8、1/16、1/32
     三个尺度上输出纹理特征（相当于“纹理专用浅骨干”）；
  2) 主干在 2× 下采样的低频分量上运行，得到语义特征（B3/B4/B5）；
  3) Detect 头部之前用 pre-hook 融合：F_i = F_i + alpha_i * gate_i(c) * H_i，
     其中 gate 由辅助分类器预测的类分布 c 逐类别调制（crazing 类会自动偏高頻）；
  4) 融合前把语义池化特征与纹理池化特征留给 HSIC 解耦约束使用。

该实现不改动 ultralytics 源码，只通过 forward pre-hook 注入，因此可以跟随
ultralytics 版本升级；论文中描述为 "feature-level injection at the detection head"。
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from ultralytics.nn.tasks import DetectionModel
from ultralytics.cfg import DEFAULT_CFG_DICT
from ultralytics.utils import IterableSimpleNamespace


def conv_bn_act(cin, cout, k=3, s=2):
    return nn.Sequential(
        nn.Conv2d(cin, cout, k, s, k // 2, bias=False),
        nn.BatchNorm2d(cout),
        nn.SiLU(inplace=True),
    )


def gaussian_kernel(k=5, sigma=1.2):
    ax = torch.arange(k) - (k - 1) / 2
    g = torch.exp(-(ax ** 2) / (2 * sigma ** 2))
    g = g / g.sum()
    return g[:, None] @ g[None, :]


class HighFreqBranch(nn.Module):
    """高频纹理分支：输入残差图，输出 s8 / s16 / s32 三个尺度的纹理特征。"""

    def __init__(self, ch_out=(128, 256, 512), width=32):
        super().__init__()
        hp = nn.Conv2d(3, 3, 5, padding=2, groups=3, bias=False)
        k = gaussian_kernel(5, 1.2)
        with torch.no_grad():
            hp.weight.copy_(k.expand(3, 1, 5, 5))
        hp.weight.requires_grad_(False)
        self.highpass = hp

        self.stem = conv_bn_act(3, 16)
        self.b2 = conv_bn_act(16, 24)
        self.b3 = conv_bn_act(24, width)          # s8
        self.b4 = conv_bn_act(width, int(width * 1.5))   # s16
        self.b5 = conv_bn_act(int(width * 1.5), width * 2)  # s32

        self.adapt = nn.ModuleList([
            nn.Conv2d(width, ch_out[0], 1, bias=False),
            nn.Conv2d(int(width * 1.5), ch_out[1], 1, bias=False),
            nn.Conv2d(width * 2, ch_out[2], 1, bias=False),
        ])
        self.out_bn = nn.ModuleList([nn.BatchNorm2d(c) for c in ch_out])

    def forward(self, x):
        hf_in = x - self.highpass(x)
        f = self.stem(hf_in)
        f = self.b2(f)
        f8 = self.b3(f)
        f16 = self.b4(f8)
        f32 = self.b5(f16)
        outs = []
        for i, (feat, ad) in enumerate(zip((f8, f16, f32), self.adapt)):
            outs.append(self.out_bn[i](ad(feat)))
        return outs


class FreqDecoupledDetector(nn.Module):
    """
    包装一个标准 YOLOv8 DetectionModel：
      - 输入先做固定高斯低通，得到"语义侧"；高频残差进入纹理分支；
      - 高频特征在 Detect 之前按类别门控注入（逐通道、逐尺度）。
    返回 (preds, aux)。训练时 preds 为 dict（含 boxes/scores/feats），可直接交给 v8DetectionLoss。
    """

    def __init__(self, nc: int, cfg: str = "yolov8s.yaml", pretrained: str | None = None,
                 hf_width: int = 32, gate_hidden: int = 16, emb_dim: int = 128,
                 use_hf: bool = True, gate_mode: str = "class"):
        super().__init__()
        self.det = DetectionModel(cfg=cfg, ch=3, nc=nc, verbose=False)
        self.det.args = IterableSimpleNamespace(**DEFAULT_CFG_DICT)
        self.nc = nc
        self.use_hf = use_hf
        self.gate_mode = gate_mode
        self.names = {i: str(i) for i in range(nc)}

        detect = self.det.model[-1]
        ch_out = tuple(layer[0].conv.in_channels for layer in detect.cv2)
        self.ch_out = ch_out
        self.stride = detect.stride

        # 低频输入：固定高斯低通 + 2× 下采样，保证三个检测尺度的 stride 不变
        lowpass = nn.Conv2d(3, 3, 5, padding=2, groups=3, bias=False)
        k = gaussian_kernel(5, 1.2)
        with torch.no_grad():
            lowpass.weight.copy_(k.expand(3, 1, 5, 5))
        lowpass.weight.requires_grad_(False)
        self.lowpass = lowpass

        self.hf_branch = HighFreqBranch(ch_out=ch_out, width=hf_width) if use_hf else None

        # 类条件门控：类分布 -> 每个尺度的逐通道权重
        self.gates = nn.ModuleList([
            nn.Sequential(nn.Linear(nc, gate_hidden), nn.SiLU(), nn.Linear(gate_hidden, c))
            for c in ch_out
        ])
        for g in self.gates:
            nn.init.zeros_(g[-1].weight)
            nn.init.constant_(g[-1].bias, -4.0)   # 初始 gate≈0.036，训练中逐步打开
        self.alpha = nn.Parameter(torch.full((3,), 0.1))
        # 消融用：常数门控（不做类条件调制）
        self.const_gate = nn.Parameter(torch.full((3,), -4.0))

        # 辅助头（只用于训练正则，不参与推理）
        c3 = ch_out[0]
        self.aux_cls = nn.Sequential(nn.Linear(c3, 64), nn.SiLU(), nn.Linear(64, nc))
        self.emb_head = nn.Sequential(nn.Linear(c3, 128), nn.GELU(), nn.Linear(128, emb_dim))

        self._aux = {}
        self._hf = None
        self.hook = detect.register_forward_pre_hook(self._fuse)

        if pretrained:
            self.load_pretrained(pretrained)

    # ------------------------------------------------------------------
    def load_pretrained(self, path: str):
        """尽力加载 COCO 预训练权重（形状不匹配的层跳过，主要是检测头）。"""
        import os
        if not os.path.exists(path):
            print(f"[WARN] 预训练权重 {path} 不存在，使用随机初始化")
            return
        try:
            from ultralytics import YOLO
            sd = YOLO(path).model.state_dict()
        except Exception as e:  # noqa: BLE001
            print(f"[WARN] 读取预训练权重失败：{e}")
            return
        tgt = self.det.state_dict()
        loaded = 0
        for k, v in sd.items():
            if k in tgt and tgt[k].shape == v.shape:
                tgt[k].copy_(v)
                loaded += 1
        self.det.load_state_dict(tgt)
        print(f"[INFO] 预训练权重部分加载：{loaded}/{len(tgt)} 个张量")

    # ------------------------------------------------------------------
    def _fuse(self, module, args):
        feats = list(args[0])
        # 第二篇 ROI 蒸馏用：把送入检测头的 P3 特征挂到实例上（不改 aux 结构，
        # 因此对第一篇的 ExtraLoss 完全透明）
        self._p3 = feats[0]
        # 语义侧（未融合）的 P3 池化，供辅助头与 HSIC 使用
        sem = F.adaptive_avg_pool2d(feats[0], 1).flatten(1)
        logits = self.aux_cls(sem)
        prob = logits.softmax(-1)
        z = F.normalize(self.emb_head(sem), dim=1)
        hf = self._hf
        if hf is None:
            self._aux = {"logits": logits, "prob": prob, "z": z, "sem_pool": sem,
                         "hf_pool": sem.new_zeros(sem.shape), "gate": sem.new_zeros((sem.shape[0], 3))}
            return args
        hf_pool = F.adaptive_avg_pool2d(hf[0], 1).flatten(1)

        out = []
        gates = []
        for i, (f, h) in enumerate(zip(feats, hf)):
            if self.gate_mode == "const":
                g = 2.0 * torch.sigmoid(self.const_gate[i])
                gate_log = g.expand(sem.shape[0])
            else:
                g = 2.0 * torch.sigmoid(self.gates[i](prob)).unsqueeze(-1).unsqueeze(-1)
                gate_log = g.mean(dim=(1, 2, 3))
            out.append(f + self.alpha[i] * g * h)
            gates.append(gate_log)
        self._aux = {
            "logits": logits,
            "prob": prob,
            "z": z,
            "sem_pool": sem,
            "hf_pool": hf_pool,
            "gate": torch.stack(gates, 1),
        }
        return (out,)

    # ------------------------------------------------------------------
    def forward(self, x):
        # 低频语义流：只做低通滤波，保持原分辨率。
        # 说明：早期设计曾把低频流再做 2× 下采样以省算力，但那会让有效 stride 翻倍、
        # 直接损失 pitted_surface 这类小目标的浅层信息；NEU-DET 本身只有 200×200，
        # 下采样得不偿失，因此这里保持全分辨率（详见 README 的“与设计稿的差异”）。
        # 有高频分支时，语义流只保留低频分量（信息由 HF 分支补回，二者相加即原图）；
        # 关闭高频分支（纯基线）时直接喂原图，保证与官方 YOLOv8 完全等价。
        x_low = self.lowpass(x) if self.hf_branch is not None else x
        self._hf = self.hf_branch(x) if self.hf_branch is not None else None
        preds = self.det(x_low)
        return preds, dict(self._aux)

    def fuse(self):
        """兼容 ultralytics 的 fuse 调用。"""
        self.det.fuse()
        return self
