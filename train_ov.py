"""
第二篇训练入口（开放词汇 + 细粒度 VL 蒸馏）。

    python train_ov.py --config configs/ov_neu.yaml --root datasets/OV/neu_fold0 --seed 0

与第一篇 train.py 的关系：检测主干、EMA、warmup+cosine、close_mosaic、日志口径
全部沿用（保证同预算公平对比），新增的是
  1) 冻结 VL 教师 + 类文本原型（每个 prompt 风格算一次，全程复用）
  2) 学生侧 VLAlignBranch（投影 + 可学习温度），可选 ROIAligner
  3) VLDistillLoss（feat / dist / proto / roi 四项，权重在 config 里）
训练结束后 VL 分支可丢弃，推理成本与基线相同（论文里要写这一点）。

消融开关（config.loss.*）：
  vl_feat / vl_dist / vl_proto / vl_roi 设为 0 即关闭对应项；
  teacher.enable=false + vl_* 全 0 → 等价于第一篇的纯检测基线。
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import random
import time
from copy import deepcopy
from pathlib import Path

import numpy as np
import torch
import yaml

from data.dataset import build_loader
from data.ov_split import PROFILES
from engine.validate import evaluate
from loss.vl_distill_loss import VLDistillLoss
from models.freq_decoupled import FreqDecoupledDetector
from models.losses import ExtraLoss
from student_detector.vl_align_branch import ROIAligner, VLAlignBranch


def _crop_resize(imgs: torch.Tensor, boxes: torch.Tensor, size: int = 224) -> torch.Tensor:
    """按像素 xyxy 从 batch 中裁框并缩放到 size（全在 GPU 上，用 roi_align 实现）。

    imgs: (N,3,H,W) float 0~1；boxes: (N,4) 与 imgs 一一对应的像素坐标 xyxy。
    返回 (N,3,size,size)，裁出边界外时 clamp 回 0~1，避免教师看到越界值。
    """
    from torchvision.ops import roi_align
    rois = torch.cat([torch.arange(imgs.shape[0], device=boxes.device,
                                   dtype=boxes.dtype)[:, None], boxes], 1)
    out = roi_align(imgs.float(), rois, output_size=size,
                    spatial_scale=1.0, aligned=True)
    return out.clamp(0.0, 1.0)
from teacher_model.prompt_template import build_class_prompts
from teacher_model.siglip_teacher import build_teacher
from ultralytics.utils.loss import v8DetectionLoss


# ------------------------------------------------------------------ 基础设施
def load_cfg(path: str) -> dict:
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def resolve_device(spec):
    if not spec:
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    spec = str(spec).strip()
    if spec.isdigit():
        return torch.device(f"cuda:{spec}")
    if spec.lower() in ("cuda", "gpu"):
        return torch.device("cuda")
    return torch.device(spec)


class ModelEMA:
    def __init__(self, model: torch.nn.Module, decay: float = 0.999):
        self.shadow = {k: v.detach().clone().float() for k, v in model.state_dict().items()}
        self.decay = decay
        self.updates = 0

    @torch.no_grad()
    def update(self, model: torch.nn.Module):
        self.updates += 1
        d = self.decay * (1 - math.exp(-self.updates / 2000))
        msd = model.state_dict()
        for k, v in self.shadow.items():
            src = msd[k].detach()
            if v.dtype.is_floating_point:
                v.mul_(d).add_(src.float(), alpha=1 - d)
            else:
                v.copy_(src)

    def copy_to(self, model: torch.nn.Module):
        model.load_state_dict(self.shadow, strict=False)
        return model


# ------------------------------------------------------------------ 模型
def build_model(cfg, nc, device):
    m = FreqDecoupledDetector(
        nc=nc, cfg=cfg["model"]["cfg"], pretrained=cfg["model"].get("pretrained"),
        hf_width=int(cfg["model"].get("hf_width", 32)),
        use_hf=bool(cfg["model"].get("use_hf", True)),
        gate_mode=str(cfg["model"].get("gate_mode", "class")))
    return m.to(device)


# ------------------------------------------------------------------ 主流程
def train(cfg, args):
    device = resolve_device(args.device)
    set_seed(int(cfg["train"]["seed"]))
    out_dir = Path(cfg["project"]) / (args.name or cfg["name"])
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "cfg_used.yaml").write_text(yaml.safe_dump(cfg, allow_unicode=True),
                                           encoding="utf-8")

    data = cfg["data"]
    root, nc, imgsz = data["root"], int(data["nc"]), int(data["imgsz"])
    names = data["names"]
    bs = int(cfg["train"]["batch"])
    profile = data.get("profile", "neu")
    # 类无关检测模式（新缺陷冷启动主线）：检测头只学"这里有没有缺陷"，
    # 所有 GT 类别压成 0，nc=1。这样未见类缺陷不会被当成背景丢掉，
    # 候选框召回才能上去（原 3 类设置下实测召回仅 0.07）。
    agnostic = bool(data.get("class_agnostic", False))
    nc_head = 1 if agnostic else nc
    if agnostic:
        print(f"[INFO] 类无关检测模式：检测头 nc=1（原 {nc} 类压成前景），"
              f"类别判定交由教师/CLIP 在框级完成")

    _, train_loader = build_loader(root, "train", imgsz, nc, bs, int(cfg["train"]["workers"]),
                                   shuffle=True, mosaic=float(data.get("mosaic", 0.0)),
                                   seed=int(cfg["train"]["seed"]))
    _, val_loader = build_loader(root, "val", imgsz, nc, bs, int(cfg["train"]["workers"]),
                                 shuffle=False, mosaic=0.0)
    print(f"[INFO] 训练集 {len(train_loader.dataset)} 图 / 验证集 {len(val_loader.dataset)} 图 "
          f"| 可见类 {nc}: {names}")

    model = build_model(cfg, nc_head, device)
    if args.resume and Path(args.resume).exists():
        ck = torch.load(args.resume, map_location="cpu", weights_only=False)
        model.load_state_dict(ck["model"], strict=False)
        print(f"[INFO] 断点续训自 {args.resume} (epoch={ck.get('epoch')})")

    criterion = v8DetectionLoss(model.det)
    extra = ExtraLoss(cfg, nc, dim=128).to(device)
    extra_active = any(float(cfg.get("loss", {}).get(k, 0)) > 0
                       for k in ("hsic", "proto", "aux", "gate_l1"))

    # ---------------- 教师与文本原型 ----------------
    teacher = build_teacher(cfg, str(device))
    vcfg = cfg.get("loss", {})
    # 框级表示蒸馏（对齐教师的裁剪图嵌入，而非类原型）
    w_tfeat = float(vcfg.get("vl_tfeat", 0.0))
    tfeat_max = int(vcfg.get("vl_tfeat_max", 8))
    vl_active = teacher is not None and any(
        float(vcfg.get(k, 0)) > 0 for k in ("vl_feat", "vl_dist", "vl_proto", "vl_roi",
                                            "vl_center", "vl_disc", "vl_tfeat"))
    proto = None
    align = None
    roi_align = None
    vl_crit = None
    if vl_active:
        style = str(cfg.get("teacher", {}).get("prompt_style", "full"))
        prompts = build_class_prompts(names, style=style, profile=profile)
        proto = teacher.class_prototypes(names, prompts,
                                        neg_weight=float(vcfg.get("vl_neg", 0.0)))
        align = VLAlignBranch(in_dim=int(cfg.get("model", {}).get("emb_dim", 128)),
                              out_dim=teacher.dim).to(device)
        vl_crit = VLDistillLoss(cfg, nc, teacher_dim=teacher.dim).to(device)
        if float(vcfg.get("vl_roi", 0.0)) > 0 or w_tfeat > 0:
            # ROI 分支的输入通道必须等于 P3 的实际通道数，从模型自身推断，
            # 避免 config 写错导致形状不匹配
            # 注意：vl_tfeat>0 也必须建这个分支（它产出的 s_roi 是框级表示蒸馏的
            # 学生侧输入）；只有 vl_roi=0 而 vl_tfeat>0 时，不再对齐类原型。
            roi_align = ROIAligner(in_ch=int(model.ch_out[0]), out_dim=teacher.dim).to(device)
            print(f"[INFO] ROI 对齐分支已启用：in_ch={int(model.ch_out[0])} → {teacher.dim} "
                  f"(vl_roi={vcfg.get('vl_roi')}, vl_tfeat={w_tfeat})")
        print(f"[INFO] VL 蒸馏已启用：prompt_style={style} proto={tuple(proto.shape)} "
              f"weights feat={vcfg.get('vl_feat')} dist={vcfg.get('vl_dist')} "
              f"proto={vcfg.get('vl_proto')} roi={vcfg.get('vl_roi')}")
    else:
        print("[INFO] VL 蒸馏关闭（纯检测基线）")

    ema = ModelEMA(model, decay=0.999)
    cfg_no_pre = deepcopy(cfg)
    cfg_no_pre["model"]["pretrained"] = None
    ema_model = build_model(cfg_no_pre, nc_head, device)

    # ---------------- 优化器 ----------------
    decay_p, no_decay_p = [], []
    for n, p in model.named_parameters():
        if not p.requires_grad:
            continue
        (no_decay_p if p.ndim <= 1 else decay_p).append(p)
    groups = [
        {"params": decay_p, "weight_decay": float(cfg["train"]["weight_decay"])},
        {"params": no_decay_p, "weight_decay": 0.0},
        {"params": list(extra.clf.parameters()), "weight_decay": 0.0},
    ]
    if align is not None:
        groups.append({"params": list(align.parameters()),
                       "weight_decay": float(cfg["train"]["weight_decay"])})
    if roi_align is not None:
        groups.append({"params": list(roi_align.parameters()),
                       "weight_decay": float(cfg["train"]["weight_decay"])})
    opt = torch.optim.SGD(groups, lr=float(cfg["train"]["lr0"]),
                          momentum=float(cfg["train"]["momentum"]), nesterov=True)

    epochs = int(cfg["train"]["epochs"])
    it_per_epoch = max(len(train_loader), 1)
    warmup_iters = max(round(int(cfg["train"]["warmup_epochs"]) * it_per_epoch), 100)
    total_iters = epochs * it_per_epoch
    lr0, lrf = float(cfg["train"]["lr0"]), float(cfg["train"]["lrf"])

    def lr_at(it: int) -> float:
        if it < warmup_iters:
            return lr0 * (it + 1) / warmup_iters
        p = (it - warmup_iters) / max(total_iters - warmup_iters, 1)
        return lr0 * (lrf + (1 - lrf) * 0.5 * (1 + math.cos(math.pi * p)))

    scaler = torch.amp.GradScaler("cuda", enabled=bool(cfg["train"].get("amp", True))
                                  and device.type == "cuda")

    # 阶段式权重（可选）：前期重语义对齐，后期重检测精度，缓解"开放能力上来、
    # 已知类 mAP 掉"的冲突。cfg.loss.vl_ramp_epochs > 0 时生效。
    ramp = int(vcfg.get("vl_ramp_epochs", 0))

    log_path = out_dir / "train_log.csv"
    cols = ["epoch", "lr", "loss", "box", "cls", "dfl", "hsic", "proto", "aux", "gate",
            "vl_feat", "vl_dist", "vl_proto", "vl_roi", "vl_center", "vl_disc", "vl_total",
            "mAP50", "mAP50-95", "time_s"]
    if not log_path.exists():
        with open(log_path, "w", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow(cols)

    best = -1.0
    close_mosaic = int(data.get("close_mosaic", 10))
    start_epoch = 0
    if args.resume and Path(args.resume).exists():
        ck = torch.load(args.resume, map_location="cpu", weights_only=False)
        if "optimizer" in ck:
            try:
                opt.load_state_dict(ck["optimizer"])
            except Exception as e:  # noqa: BLE001
                print(f"[WARN] 优化器状态恢复失败：{e}")
        start_epoch = int(ck.get("epoch", -1)) + 1
        best = float(ck.get("best_map50", -1.0))
        if align is not None and "align" in ck:
            align.load_state_dict(ck["align"])

    for epoch in range(start_epoch, epochs):
        if epoch == epochs - close_mosaic:
            train_loader.dataset.mosaic = 0.0
            print("[INFO] close_mosaic：关闭 mosaic")
        model.train()
        if align is not None:
            align.train()
        if roi_align is not None:
            roi_align.train()

        # 蒸馏权重 ramp：前 ramp 个 epoch 线性上升，之后保持
        if ramp > 0:
            s = min(1.0, (epoch + 1) / max(ramp, 1))
        else:
            s = 1.0
        for k in ("vl_feat", "vl_dist", "vl_proto", "vl_roi"):
            if vl_crit is not None:
                base = float(vcfg.get(k, 0))
                setattr(vl_crit, {"vl_feat": "w_feat", "vl_dist": "w_dist",
                                  "vl_proto": "w_proto", "vl_roi": "w_roi"}[k], base * s)

        t0 = time.time()
        meters = {k: 0.0 for k in ["loss", "box", "cls", "dfl", "hsic", "proto", "aux",
                                   "gate", "vl_feat", "vl_dist", "vl_proto", "vl_roi",
                                   "vl_total"]}
        nb = 0
        for batch in train_loader:
            it = epoch * it_per_epoch + nb
            for g in opt.param_groups:
                g["lr"] = lr_at(it)
            imgs = batch["img"].to(device, non_blocking=True)
            for k in ("cls", "bboxes", "batch_idx"):
                batch[k] = batch[k].to(device, non_blocking=True)

            with torch.amp.autocast("cuda", enabled=scaler.is_enabled()):
                preds, aux_d = model(imgs)
            with torch.amp.autocast("cuda", enabled=False):
                if agnostic:
                    # 所有缺陷视为同一前景类，避免检测头把未见类当背景
                    batch = dict(batch)
                    batch["cls"] = torch.zeros_like(batch["cls"])
                det_loss, det_items = criterion(preds, batch)
                loss = det_loss.sum()
                if extra_active:
                    aux32 = {k: (v.float() if torch.is_tensor(v) else v)
                             for k, v in aux_d.items()}
                    ex_loss, ex_items = extra(aux32, batch, update_proto=True)
                    loss = loss + ex_loss * imgs.shape[0]
                if vl_active:
                    s_emb = align(aux_d["z"].float())
                    t_emb = teacher.encode_image(imgs)          # 无梯度
                    s_roi = None
                    if roi_align is not None:
                        feat = getattr(model, "_p3", None)
                        if feat is not None:
                            x = batch["bboxes"]
                            xyxy = torch.stack([x[:, 0] - x[:, 2] / 2, x[:, 1] - x[:, 3] / 2,
                                                x[:, 0] + x[:, 2] / 2,
                                                x[:, 1] + x[:, 3] / 2], 1)
                            s_roi = roi_align(feat.float(), xyxy, batch["batch_idx"])
                    # ---- 框级"表示蒸馏"：对齐教师对该框裁剪图的图像嵌入 ----
                    # 为什么不是对齐类原型：实测对齐 3 个可见类原型会把 ROI 嵌入压成
                    # 3 个点（类中心两两余弦 0.96~0.996，平均成对 0.9275），未见过类
                    # 的信息被彻底抹掉，few-shot 停在 0.43。这里改为把每个框的裁剪图
                    # 送教师编码，让学生在框级保留 CLIP 的完整语义空间。
                    if roi_align is not None and s_roi is not None and w_tfeat > 0:
                        n_box = s_roi.shape[0]
                        if n_box > 0:
                            sel = torch.randperm(n_box, device=s_roi.device)[:tfeat_max]
                            bi_sel = batch["batch_idx"][sel]
                            bx_sel = xyxy[sel]
                            crops = _crop_resize(imgs[bi_sel.long()], bx_sel, 224)
                            t_roi = teacher.encode_image(crops)      # 无梯度
                            l_tfeat = (1.0 - (s_roi[sel] * t_roi).sum(-1)).mean()
                            tfeat_val = float(l_tfeat.detach())
                            vl_loss_tfeat = l_tfeat
                        else:
                            tfeat_val = 0.0
                            vl_loss_tfeat = s_roi.sum() * 0.0
                    else:
                        tfeat_val = 0.0
                        vl_loss_tfeat = None
                    vl_loss, vl_items = vl_crit(s_emb, t_emb, proto, align.tau,
                                                batch, s_roi)
                    # 残差对齐 + 判别约束（可校准性修复项，权重为 0 时自动跳过）
                    y_major = vl_crit._major_class(batch["cls"], batch["batch_idx"],
                                                   s_emb.shape[0])
                    res_loss, res_items = vl_crit.residual_terms(s_emb, t_emb, y_major)
                    vl_items.update(res_items)
                    vl_loss = vl_loss + res_loss
                    if vl_loss_tfeat is not None:
                        vl_loss = vl_loss + w_tfeat * vl_loss_tfeat
                        # 注意：这一步必须在 vl_crit 调用之后，vl_items 才存在
                        vl_items["vl_tfeat"] = tfeat_val
                    vl_items["vl_total"] = float(vl_loss.detach())
                    loss = loss + vl_loss * imgs.shape[0]

            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(
                [p for g in opt.param_groups for p in g["params"]], 10.0)
            scaler.step(opt)
            scaler.update()
            ema.update(model)

            meters["loss"] += float(loss.detach()) / imgs.shape[0]
            for k, v in det_items.items():
                meters[k.split("_")[0]] += float(v)
            if extra_active:
                for k, v in ex_items.items():
                    meters[k] = meters.get(k, 0.0) + float(v)
            if vl_active:
                for k, v in vl_items.items():
                    meters[k] = meters.get(k, 0.0) + float(v)
            nb += 1

        for k in meters:
            meters[k] /= max(nb, 1)
        dt = time.time() - t0

        map50 = map5095 = float("nan")
        if (epoch + 1) % int(cfg["val"]["val_every"]) == 0 or epoch == epochs - 1:
            ema.copy_to(ema_model)
            res = evaluate(ema_model, val_loader, nc_head, conf=float(cfg["val"]["conf"]),
                           remap_zero=agnostic)
            map50, map5095 = res["mAP50"], res["mAP50-95"]
            if map50 > best:
                best = map50
                torch.save({"model": ema_model.state_dict(), "epoch": epoch,
                            "best_map50": best, "cfg": cfg,
                            "align": align.state_dict() if align is not None else None,
                            "roi_align": (roi_align.state_dict()
                                          if roi_align is not None else None),
                            "proto": proto.cpu() if proto is not None else None},
                           out_dir / "best.pt")
                print(f"[INFO] 新最优 mAP50={best:.4f} → best.pt")

        print(f"E{epoch + 1}/{epochs} lr={opt.param_groups[0]['lr']:.5f} "
              f"loss={meters['loss']:.3f} mAP50={map50:.4f} "
              f"vl(feat {meters['vl_feat']:.3f} dist {meters['vl_dist']:.3f} "
              f"proto {meters['vl_proto']:.3f} roi {meters['vl_roi']:.3f} "
              f"tfeat {meters.get('vl_tfeat', 0.0):.3f}) {dt:.1f}s")
        with open(log_path, "a", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow([epoch + 1, opt.param_groups[0]["lr"], meters["loss"],
                                    meters["box"], meters["cls"], meters["dfl"],
                                    meters["hsic"], meters["proto"], meters["aux"],
                                    meters["gate"], meters["vl_feat"], meters["vl_dist"],
                                    meters.get("vl_proto", 0.0), meters.get("vl_roi", 0.0),
                                    meters.get("vl_center", 0.0), meters.get("vl_disc", 0.0),
                                    meters.get("vl_total", 0.0),
                                    map50, map5095, round(dt, 1)])
        torch.save({"model": ema_model.state_dict(), "extra": extra.state_dict(),
                    "optimizer": opt.state_dict(), "epoch": epoch, "best_map50": best,
                    "cfg": cfg,
                    "align": align.state_dict() if align is not None else None,
                    "roi_align": (roi_align.state_dict()
                                  if roi_align is not None else None),
                    "proto": proto.cpu() if proto is not None else None},
                   out_dir / "last.pt")
        (out_dir / "summary.json").write_text(json.dumps(
            {"best_map50": best, "epochs_done": epoch + 1}, indent=2), encoding="utf-8")

    print(f"[DONE] {out_dir}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/ov_neu.yaml")
    ap.add_argument("--name", default=None)
    ap.add_argument("--device", default=None)
    ap.add_argument("--resume", default=None)
    ap.add_argument("--root", default=None, help="覆盖 data.root（5 折：datasets/OV/neu_fold0 ...）")
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--epochs", type=int, default=None)
    a = ap.parse_args()
    cfg = load_cfg(a.config)
    if a.root:
        cfg["data"]["root"] = a.root
    if a.seed is not None:
        cfg["train"]["seed"] = int(a.seed)
    if a.epochs is not None:
        cfg["train"]["epochs"] = int(a.epochs)
    train(cfg, a)
