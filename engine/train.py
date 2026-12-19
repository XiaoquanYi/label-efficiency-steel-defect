"""
训练入口：python train.py --config configs/default.yaml

实现要点
  * 检测损失直接用 ultralytics 的 v8DetectionLoss（保证与官方 YOLOv8 口径一致）；
  * 附加损失（HSIC / 原型 / 辅助分类 / 门控稀疏）在 fp32 下计算，避免 AMP 数值问题；
  * EMA、warmup + cosine、close_mosaic 与官方训练策略对齐，方便做"同预算"公平对比；
  * 每轮写 CSV，训练曲线可直接进论文（loss 分量分开记录，便于画消融图）。
"""
from __future__ import annotations

import argparse
import csv
import math
import random
import time
from copy import deepcopy
from pathlib import Path

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader

from data.dataset import build_loader
from data.sampler import build_confusion_sampler, class_weights_from_confusion
from engine.validate import evaluate
from models.freq_decoupled import FreqDecoupledDetector
from models.losses import ExtraLoss
from ultralytics.utils.loss import v8DetectionLoss


def load_cfg(path: str):
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def count_train_instances(root: str, nc: int) -> list[int]:
    """统计训练集各类别的标注框数（YOLO txt：每行 cls cx cy w h）。

    用于 D3 的类频率加权：稀有类的原型由极少数样本估计，方差过大，
    按 (N̄/N_c)^α 降权可避免其污染共享语义空间。统计不足 3 个类的样本时
    返回全 1，等价于不加权。
    """
    lab = Path(root) / "labels" / "train"
    cnt = [0] * nc
    if lab.exists():
        for f in lab.glob("*.txt"):
            for line in f.read_text(encoding="utf-8", errors="ignore").splitlines():
                p = line.split()
                if len(p) >= 5:
                    c = int(float(p[0]))
                    if 0 <= c < nc:
                        cnt[c] += 1
    if sum(1 for v in cnt if v > 0) < 3:
        return [1] * nc
    return [max(v, 1) for v in cnt]


class ModelEMA:
    """权重级 EMA：只维护影子 state_dict，避免 deepcopy 整个模型。

    注意：不要对带 forward hook 的包装模型做 deepcopy —— 子模块可能被共享，
    EMA 的原地更新会污染训练中的权重（早期版本踩过这个坑，mAP 直接掉到 0）。
    """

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


def lr_lambda(epoch: int, epochs: int, warmup: int, lrf: float):
    if epoch < warmup:
        return (epoch + 1) / max(warmup, 1)
    t = (epoch - warmup) / max(epochs - warmup, 1)
    return lrf + (1 - lrf) * 0.5 * (1 + math.cos(math.pi * t))


def build_model(cfg, nc, device):
    m = FreqDecoupledDetector(nc=nc, cfg=cfg["model"]["cfg"],
                              pretrained=cfg["model"].get("pretrained"),
                              hf_width=int(cfg["model"].get("hf_width", 32)),
                              use_hf=bool(cfg["model"].get("use_hf", True)),
                              gate_mode=str(cfg["model"].get("gate_mode", "class")))
    m.to(device)
    return m


def _resolve_device(spec):
    """兼容 '0' / '1' / 'cuda:0' / 'cuda' / 'cpu' 五种写法（脚本里常直接传 GPU 序号）。"""
    if not spec:
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    spec = str(spec).strip()
    if spec.isdigit():
        return torch.device(f"cuda:{spec}")
    if spec.lower() in ("cuda", "gpu"):
        return torch.device("cuda")
    return torch.device(spec)


def train(cfg, args):
    device = _resolve_device(args.device)
    set_seed(int(cfg["train"]["seed"]))
    out_dir = Path(cfg["project"]) / (args.name or cfg["name"])
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "cfg_used.yaml").write_text(yaml.safe_dump(cfg, allow_unicode=True), encoding="utf-8")

    root, nc = cfg["data"]["root"], int(cfg["data"]["nc"])
    imgsz = int(cfg["data"]["imgsz"])
    bs = int(cfg["train"]["batch"])

    _, train_loader = build_loader(root, "train", imgsz, nc, bs, int(cfg["train"]["workers"]),
                                   shuffle=True, mosaic=float(cfg["data"]["mosaic"]),
                                   seed=int(cfg["train"]["seed"]))
    val_ds, val_loader = build_loader(root, "val", imgsz, nc, bs, int(cfg["train"]["workers"]),
                                      shuffle=False, mosaic=0.0)

    # 混淆感知采样（可选）
    cj = cfg.get("sampler", {}).get("confusion_json")
    train_sampler = None
    if cj:
        w = class_weights_from_confusion(cj, nc, float(cfg["sampler"].get("beta", 1.0)))
        train_sampler = build_confusion_sampler(train_loader.dataset, w)
        train_loader = DataLoader(train_loader.dataset, batch_size=bs, sampler=train_sampler,
                                  num_workers=int(cfg["train"]["workers"]),
                                  collate_fn=train_loader.collate_fn, pin_memory=True,
                                  drop_last=True)
        print(f"[INFO] 已启用混淆感知采样，类别权重={w.tolist()}")

    model = build_model(cfg, nc, device)
    resume_ck = None
    if args.resume and Path(args.resume).exists():
        resume_ck = torch.load(args.resume, map_location="cpu", weights_only=False)
        model.load_state_dict(resume_ck["model"], strict=False)
        print(f"[INFO] 断点续训：{args.resume} (已完成 epoch={resume_ck.get('epoch')})")

    criterion = v8DetectionLoss(model.det)
    _alpha = float(cfg.get("loss", {}).get("proto_class_alpha", 0.0))
    _counts = count_train_instances(root, nc) if _alpha > 0 else None
    if _counts is not None:
        print("[INFO] 训练集类别框数：" + ", ".join(
            f"{cfg['data']['names'][i]}={v}" for i, v in enumerate(_counts)))
    extra = ExtraLoss(cfg, nc, dim=128, class_counts=_counts).to(device)
    # 注意：不能再把 use_hf 写进这个条件。D3（原型对比 + 辅助余弦）只用语义特征，
    # 与高频分支无关；旧写法会让 use_hf=false 的 +D3-only 组整体退化成纯基线。
    extra_active = any(
        float(cfg["loss"][k]) > 0 for k in ("hsic", "proto", "aux", "gate_l1"))
    print(f"[INFO] 附加损失：{'启用' if extra_active else '关闭（纯检测基线）'}")
    ema = ModelEMA(model, decay=0.999)
    cfg_no_pre = deepcopy(cfg)
    cfg_no_pre["model"]["pretrained"] = None
    ema_model = build_model(cfg_no_pre, nc, device)   # 独立的 EMA 评估模型（钩子绑定自身）

    decay, no_decay = [], []
    for n, p in model.named_parameters():
        if not p.requires_grad:
            continue
        (no_decay if p.ndim <= 1 else decay).append(p)
    pg = [{"params": decay, "weight_decay": float(cfg["train"]["weight_decay"])},
          {"params": no_decay, "weight_decay": 0.0},
          {"params": list(extra.clf.parameters()), "weight_decay": 0.0}]
    opt = torch.optim.SGD(pg, lr=float(cfg["train"]["lr0"]),
                          momentum=float(cfg["train"]["momentum"]), nesterov=True)

    # 逐 iteration 的 warmup + cosine（与 ultralytics 一致）。
    # 早期版本按 epoch 做 warmup：第一个 epoch 直接用 lr0/3≈0.0033 跑完 79 步，
    # 预训练权重被大学习率冲掉，于是 E1 mAP 只有 0.11（官方是 0.39）。
    EPOCHS_TOTAL = int(cfg["train"]["epochs"])
    ITERS_PER_EPOCH = max(len(train_loader), 1)
    WARMUP_ITERS = max(round(int(cfg["train"]["warmup_epochs"]) * ITERS_PER_EPOCH), 100)
    TOTAL_ITERS = EPOCHS_TOTAL * ITERS_PER_EPOCH
    LR0 = float(cfg["train"]["lr0"])
    LRF = float(cfg["train"]["lrf"])

    def lr_at(it: int) -> float:
        if it < WARMUP_ITERS:
            return LR0 * (it + 1) / WARMUP_ITERS
        p = (it - WARMUP_ITERS) / max(TOTAL_ITERS - WARMUP_ITERS, 1)
        return LR0 * (LRF + (1 - LRF) * 0.5 * (1 + math.cos(math.pi * p)))

    scaler = torch.amp.GradScaler("cuda", enabled=bool(cfg["train"]["amp"]) and device.type == "cuda")

    # 真正的“断点续训”：恢复优化器 / 附加模块 / 已完成 epoch / 历史最优
    start_epoch, best_resume = 0, -1.0
    if resume_ck is not None:
        if "optimizer" in resume_ck:
            try:
                opt.load_state_dict(resume_ck["optimizer"])
            except Exception as e:
                print(f"[WARN] 优化器状态恢复失败（{e}），将以当前权重继续训练")
        if "extra" in resume_ck:
            try:
                extra.load_state_dict(resume_ck["extra"])
            except Exception as e:
                print(f"[WARN] 附加损失状态恢复失败（{e}）")
        start_epoch = int(resume_ck.get("epoch", -1)) + 1
        best_resume = float(resume_ck.get("best_map50", -1.0))
        print(f"[INFO] 从 epoch {start_epoch + 1} 继续（历史最优 mAP50={best_resume:.4f}）")

    log_path = out_dir / "train_log.csv"
    if not log_path.exists():
        with open(log_path, "w", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow(["epoch", "lr", "loss", "box", "cls", "dfl", "hsic", "proto",
                                    "aux", "gate", "mAP50", "mAP50-95", "time_s"])

    best = best_resume
    epochs = int(cfg["train"]["epochs"])
    close_mosaic = int(cfg["data"].get("close_mosaic", 10))
    if start_epoch >= epochs:
        print(f"[INFO] 已完成的 epoch ({start_epoch}) >= 目标 epoch ({epochs})，无需继续训练")
        return
    for epoch in range(start_epoch, epochs):
        if epoch == epochs - close_mosaic:
            train_loader.dataset.mosaic = 0.0
            print("[INFO] close_mosaic：最后一阶段关闭 mosaic（与官方策略一致）")
        model.train()
        t0 = time.time()
        meters = {k: 0.0 for k in ["loss", "box", "cls", "dfl", "hsic", "proto", "aux", "gate"]}
        n_batch = 0
        for batch in train_loader:
            it = epoch * ITERS_PER_EPOCH + n_batch
            lr_now = lr_at(it)
            for g in opt.param_groups:
                g["lr"] = lr_now
            imgs = batch["img"].to(device, non_blocking=True)
            for k in ("cls", "bboxes", "batch_idx"):
                batch[k] = batch[k].to(device, non_blocking=True)
            with torch.amp.autocast("cuda", enabled=scaler.is_enabled()):
                preds, aux = model(imgs)
            with torch.amp.autocast("cuda", enabled=False):
                det_loss, det_items = criterion(preds, batch)
                # 关键：ultralytics 的 loss() 内部已经 loss * batch_size。
                # 早期版本这里又除以 batch 大小，等于把有效学习率砍到 1/16，
                # 表现就是 loss 曲线看着正常、mAP 只有官方一半（已实测验证）。
                loss = det_loss.sum()
                if extra_active:
                    aux32 = {k: (v.float() if torch.is_tensor(v) else v) for k, v in aux.items()}
                    ex_loss, ex_items = extra(aux32, batch, update_proto=True)
                    # 附加损失是"每张图"量纲，乘回 batch 才与检测损失同尺度
                    loss = loss + ex_loss * imgs.shape[0]

            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0)
            scaler.step(opt)
            scaler.update()
            ema.update(model)

            # 日志里按"每张图"口径记录，数值与论文曲线习惯一致
            meters["loss"] += float(loss.detach()) / imgs.shape[0]
            for k, v in det_items.items():
                meters[k.split("_")[0]] += float(v)
            if extra_active:
                for k, v in ex_items.items():
                    meters[k] += float(v)
            n_batch += 1

        for k in meters:
            meters[k] /= max(n_batch, 1)
        dt = time.time() - t0

        map50 = map5095 = float("nan")
        if (epoch + 1) % int(cfg["val"]["val_every"]) == 0 or epoch == epochs - 1:
            ema.copy_to(ema_model)
            res = evaluate(ema_model, val_loader, nc, conf=float(cfg["val"]["conf"]))
            map50, map5095 = res["mAP50"], res["mAP50-95"]
            # 诊断开关：同时评原始训练权重，用来区分「训练没学到」和「EMA 拷贝坏了」
            if bool(cfg["val"].get("check_raw", False)):
                raw_res = evaluate(model, val_loader, nc, conf=float(cfg["val"]["conf"]),
                                   verbose=False)
                print(f"[DIAG] EMA mAP50={map50:.4f} | RAW mAP50={raw_res['mAP50']:.4f}")
            if map50 > best:
                best = map50
                torch.save({"model": ema_model.state_dict(), "epoch": epoch,
                            "best_map50": best, "cfg": cfg}, out_dir / "best.pt")
                print(f"[INFO] 新最优 mAP50={best:.4f}，已保存 best.pt")

        print(f"E{epoch + 1}/{epochs} lr={opt.param_groups[0]['lr']:.5f} "
              f"loss={meters['loss']:.3f} (box {meters['box']:.3f} cls {meters['cls']:.3f} "
              f"dfl {meters['dfl']:.3f} hsic {meters['hsic']:.3f} proto {meters['proto']:.3f} "
              f"aux {meters['aux']:.3f} gate {meters['gate']:.3f}) mAP50={map50:.4f} {dt:.1f}s")
        with open(log_path, "a", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow([epoch + 1, opt.param_groups[0]["lr"], meters["loss"],
                                    meters["box"], meters["cls"], meters["dfl"], meters["hsic"],
                                    meters["proto"], meters["aux"], meters["gate"],
                                    map50, map5095, round(dt, 1)])
        torch.save({"model": ema_model.state_dict(), "extra": extra.state_dict(),
                    "optimizer": opt.state_dict(), "epoch": epoch,
                    "best_map50": best, "cfg": cfg}, out_dir / "last.pt")

    print(f"[DONE] 训练完成，结果目录：{out_dir}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--name", default=None)
    ap.add_argument("--device", default=None, help="cuda / cpu / cuda:0")
    ap.add_argument("--resume", default=None)
    ap.add_argument("--epochs", type=int, default=None,
                    help="覆盖配置里的 epochs（用于先跑 5 epoch 验证流程，再续训到 100）")
    ap.add_argument("--seed", type=int, default=None,
                    help="覆盖配置里的 train.seed，用于多种子重复实验")
    ap.add_argument("--root", default=None,
                    help="覆盖配置里的 data.root，用于 5 折交叉验证（datasets/NEU-DET_cv/fold0 ...）")
    a = ap.parse_args()
    cfg = load_cfg(a.config)
    if a.root:
        cfg["data"]["root"] = a.root
        print(f"[INFO] data.root 被命令行覆盖为 {a.root}")
    if a.epochs is not None:
        cfg["train"]["epochs"] = int(a.epochs)
        print(f"[INFO] epochs 被命令行覆盖为 {a.epochs}")
    if a.seed is not None:
        cfg["train"]["seed"] = int(a.seed)
        print(f"[INFO] seed 被命令行覆盖为 {a.seed}")
    train(cfg, a)
