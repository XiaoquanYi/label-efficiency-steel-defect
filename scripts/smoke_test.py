"""
3 步连通性自测：不碰真实数据、不依赖网络，验证
  模型前向 → 教师编码（mock） → VL 对齐分支 → 蒸馏损失 → 反传 → 优化器步进
是否全部打通。跑通后再上真实数据与真实教师。

    python scripts/smoke_test.py
    python scripts/smoke_test.py --real-teacher      # 装了 open_clip 后测真实权重
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from loss.vl_distill_loss import VLDistillLoss          # noqa: E402
from models.freq_decoupled import FreqDecoupledDetector  # noqa: E402
from student_detector.vl_align_branch import ROIAligner, VLAlignBranch  # noqa: E402
from teacher_model.prompt_template import build_class_prompts  # noqa: E402
from teacher_model.siglip_teacher import VLTeacher      # noqa: E402
from ultralytics.utils.loss import v8DetectionLoss      # noqa: E402


def fake_batch(b: int = 2, imgsz: int = 640, nc: int = 3, dev="cuda"):
    """每张图放 2 个框，类别按 0,1,2 轮转。"""
    img = torch.rand(b, 3, imgsz, imgsz, device=dev)
    cls, boxes, bidx = [], [], []
    for i in range(b):
        for j in range(2):
            cls.append((i + j) % nc)
            boxes.append([0.3 + 0.2 * j, 0.5, 0.16, 0.16])
            bidx.append(i)
    return {"img": img,
            "cls": torch.tensor(cls, dtype=torch.float32, device=dev),
            "bboxes": torch.tensor(boxes, dtype=torch.float32, device=dev),
            "batch_idx": torch.tensor(bidx, dtype=torch.float32, device=dev)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--real-teacher", action="store_true")
    ap.add_argument("--roi", action="store_true")
    ap.add_argument("--dev", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()
    dev = a.dev

    names = ["rolled_in_scale", "patches", "scratches"]
    teacher = VLTeacher(name="openclip_vitb16", device=dev,
                        backend="auto" if a.real_teacher else "mock")
    prompts = build_class_prompts(names, style="full")
    proto = teacher.class_prototypes(names, prompts)
    print(f"[1/5] 文本原型 {tuple(proto.shape)}")

    model = FreqDecoupledDetector(nc=len(names), cfg="yolov8s.yaml", pretrained=None,
                                  hf_width=32).to(dev)
    align = VLAlignBranch(in_dim=128, out_dim=teacher.dim).to(dev)
    roi_align = ROIAligner(in_ch=int(model.ch_out[0]), out_dim=teacher.dim).to(dev) \
        if a.roi else None
    crit_det = v8DetectionLoss(model.det)
    crit_vl = VLDistillLoss({"loss": {"vl_feat": 0.5, "vl_dist": 0.5, "vl_proto": 0.2,
                                     "vl_roi": 0.2 if a.roi else 0.0}}, len(names),
                            teacher_dim=teacher.dim).to(dev)
    params = list(model.parameters()) + list(align.parameters())
    if roi_align is not None:
        params += list(roi_align.parameters())
    opt = torch.optim.SGD([p for p in params if p.requires_grad], lr=0.01, momentum=0.9)
    print(f"[2/5] 模型 {sum(p.numel() for p in model.parameters())/1e6:.1f}M 参数")

    model.train(); align.train()
    for step in range(3):
        batch = fake_batch(2, 640, len(names), dev)
        preds, aux = model(batch["img"])
        det, _ = crit_det(preds, batch)
        loss = det.sum()
        s_emb = align(aux["z"].float())
        t_emb = teacher.encode_image(batch["img"])
        s_roi = None
        if roi_align is not None:
            x = batch["bboxes"]
            xyxy = torch.stack([x[:, 0] - x[:, 2] / 2, x[:, 1] - x[:, 3] / 2,
                                x[:, 0] + x[:, 2] / 2, x[:, 1] + x[:, 3] / 2], 1)
            s_roi = roi_align(model._p3.float(), xyxy, batch["batch_idx"])
        vl, items = crit_vl(s_emb, t_emb, proto, align.tau, batch, s_roi)
        loss = loss + vl * batch["img"].shape[0]
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_([p for p in params if p.requires_grad], 10.0)
        opt.step()
        print(f"  step{step}: det={float(det.sum()):.3f} " +
              " ".join(f"{k}={v:.3f}" for k, v in items.items()))
    print("[3/5] 反传与优化器步进 OK")
    print("[4/5] 梯度有限性检查：",
          all(torch.isfinite(p.grad).all() for p in params if p.requires_grad and p.grad is not None))
    # 推理路径（VL 分支丢弃）
    model.eval()
    with torch.no_grad():
        out = model(torch.rand(1, 3, 640, 640, device=dev))
    print(f"[5/5] 推理输出类型 {type(out[0]).__name__}，形状 "
          f"{tuple(out[0].shape) if torch.is_tensor(out[0]) else 'tuple'} → 可丢弃 VL 分支部署")
    print("[PASS] 通路自测通过")


if __name__ == "__main__":
    main()
