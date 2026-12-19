"""
评估：逐类 AP、mAP50、mAP50-95、混淆矩阵、FPS/参数量统计。

论文里 Table 2（主结果）与 Fig. 6（混淆矩阵）都由这里产出，避免用第三方脚本
导致口径不一致（这是审稿人常抓的点）。
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

IOUV = np.linspace(0.5, 0.95, 10)


def xywh2xyxy(b: torch.Tensor) -> torch.Tensor:
    out = b.clone()
    out[:, 0] = b[:, 0] - b[:, 2] / 2
    out[:, 1] = b[:, 1] - b[:, 3] / 2
    out[:, 2] = b[:, 0] + b[:, 2] / 2
    out[:, 3] = b[:, 1] + b[:, 3] / 2
    return out


def box_iou(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """a:(N,4) b:(M,4) xyxy -> (N,M)"""
    if a.numel() == 0 or b.numel() == 0:
        return torch.zeros(a.shape[0], b.shape[0])
    lt = torch.max(a[:, None, :2], b[None, :, :2])
    rb = torch.min(a[:, None, 2:], b[None, :, 2:])
    wh = (rb - lt).clamp(min=0)
    inter = wh[..., 0] * wh[..., 1]
    area_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / (area_a[:, None] + area_b[None, :] - inter + 1e-9)


@torch.no_grad()
def nms(boxes: torch.Tensor, scores: torch.Tensor, iou_thr: float, max_det: int = 300):
    """按类别做 NMS（与 ultralytics 验证口径一致：iou=0.7, max_det=300）。"""
    if boxes.numel() == 0:
        return torch.zeros(0, dtype=torch.long)
    try:
        from torchvision.ops import nms as tv_nms
        keep = tv_nms(boxes, scores, iou_thr)
    except Exception:  # 无 torchvision 时的纯 torch 实现
        order = scores.argsort(descending=True)
        keep = []
        while order.numel() > 0 and len(keep) < max_det:
            i = order[0].item()
            keep.append(i)
            if order.numel() == 1:
                break
            rest = order[1:]
            iou = box_iou(boxes[i][None], boxes[rest]).squeeze(0)
            order = rest[iou <= iou_thr]
        keep = torch.tensor(keep, dtype=torch.long)
    return keep[:max_det]


@torch.no_grad()
def decode_prediction(y: torch.Tensor, conf: float, iou: float = 0.7, max_det: int = 300):
    """y:(4+nc, A) -> (boxes xyxy (n,4), scores (n,), cls (n,))，含逐类 NMS。

    注意：不做 NMS 会让每个目标保留几十个重复框，mAP 会被精度项拖垮
    （这是本工程早期版本 mAP 只有 0.00x 的第二个原因）。
    """
    boxes = xywh2xyxy(y[:4].t())
    scores_all = y[4:].t()
    scores, cls = scores_all.max(dim=1)
    keep = scores > conf
    boxes, scores, cls = boxes[keep], scores[keep], cls[keep]
    if boxes.numel() == 0:
        return boxes, scores, cls
    idx_all = []
    for c in cls.unique():
        m = cls == c
        k = nms(boxes[m], scores[m], iou, max_det)
        idx_all.append(torch.where(m)[0][k])
    idx = torch.cat(idx_all) if idx_all else torch.zeros(0, dtype=torch.long)
    if idx.numel() > max_det:
        idx = idx[scores[idx].argsort(descending=True)][:max_det]
    return boxes[idx], scores[idx], cls[idx]


@torch.no_grad()
def evaluate(model, loader, nc: int, conf: float = 0.001, verbose: bool = True,
             remap_zero: bool = False):
    """remap_zero=True 时把所有 GT 类别视为 0（类无关检测评估）。"""
    model.eval()
    dets, gts = [], []
    imgsz = None
    for batch in loader:
        imgs = batch["img"].to(next(model.parameters()).device)
        imgsz = imgs.shape[-1]
        out = model(imgs)
        y = out[0][0] if isinstance(out[0], tuple) else out[0]
        if isinstance(y, dict):           # 兼容训练态返回
            y = y["scores"]
        for b in range(imgs.shape[0]):
            d_boxes, d_scores, d_cls = decode_prediction(y[b], conf)
            dets.append({"boxes": d_boxes.cpu(), "scores": d_scores.cpu(), "cls": d_cls.cpu()})
            m = batch["batch_idx"] == b
            g_boxes = xywh2xyxy(batch["bboxes"][m].cpu()) * imgsz
            g_cls = batch["cls"][m].cpu()
            if remap_zero:
                g_cls = torch.zeros_like(g_cls)
            gts.append({"boxes": g_boxes, "cls": g_cls})
    return compute_map(dets, gts, nc, verbose=verbose)


def _match_image(db, sb, dc, gb, gc, iou_thr):
    """返回 (tp_mask, matched_gt_idx, ious)；只匹配同类。"""
    n = len(sb)
    tp = np.zeros(n, dtype=bool)
    matched = -np.ones(n, dtype=int)
    if len(gb) == 0 or n == 0:
        return tp, matched
    iou = box_iou(db, gb).numpy()
    for i in range(n):
        cand = np.where(gc.numpy() == dc[i].item())[0]
        if len(cand) == 0:
            continue
        best = cand[np.argmax(iou[i, cand])]
        if iou[i, best] >= iou_thr and not (matched == best).any():
            tp[i] = True
            matched[i] = best
    return tp, matched


def compute_map(dets, gts, nc: int, verbose: bool = True):
    aps = np.zeros((nc, len(IOUV)))
    # 论文 Table 2 需要 P / R：取 IoU=0.5 上各类 F1 最大的置信点（与 ultralytics 口径一致）
    P = np.zeros(nc)
    R = np.zeros(nc)
    for c in range(nc):
        scores, tps = [], []
        n_gt = 0
        for d, g in zip(dets, gts):
            n_gt += int((g["cls"] == c).sum())
            mask = d["cls"] == c
            if mask.sum() == 0:
                continue
            db, sb = d["boxes"][mask], d["scores"][mask]
            gt_c = g["boxes"][g["cls"] == c]
            tp_by_thr = np.stack([_match_image(db, sb, d["cls"][mask], gt_c,
                                               torch.full((len(gt_c),), c), t)[0] for t in IOUV])
            scores.append(sb.numpy())
            tps.append(tp_by_thr)
        if n_gt == 0 or len(scores) == 0:
            continue
        scores = np.concatenate(scores)
        tps = np.concatenate(tps, axis=1)
        order = np.argsort(-scores)
        tps = tps[:, order]
        tp_cum = np.cumsum(tps, axis=1)
        fp_cum = np.cumsum(~tps, axis=1)
        rec = tp_cum / (n_gt + 1e-9)
        prec = tp_cum / (tp_cum + fp_cum + 1e-9)
        for k in range(len(IOUV)):
            # 101 点插值（COCO 口径）
            p = prec[k]
            r = rec[k]
            r_unique, idx = np.unique(r, return_index=True)
            p_interp = np.interp(np.linspace(0, 1, 101), r_unique, p[idx])
            aps[c, k] = p_interp.mean()
            if k == 0:  # IoU=0.5：取 F1 最大的工作点作为该类的 P / R
                f1 = 2 * p * r / (p + r + 1e-9)
                bi = int(np.argmax(f1))
                P[c], R[c] = float(p[bi]), float(r[bi])
    present = [c for c in range(nc) if aps[c].sum() > 0]
    ap50 = aps[:, 0]
    map50 = float(ap50[present].mean()) if present else 0.0
    map5095 = float(aps[present].mean()) if present else 0.0
    prec_m = float(P[present].mean()) if present else 0.0
    rec_m = float(R[present].mean()) if present else 0.0
    if verbose:
        print(f"[VAL] mAP50={map50:.4f}  mAP50-95={map5095:.4f}  "
              f"P={prec_m:.4f}  R={rec_m:.4f}  per-class AP50="
              f"{', '.join(f'{v:.3f}' for v in ap50)}")
    return {"mAP50": map50, "mAP50-95": map5095,
            "precision": prec_m, "recall": rec_m,
            "precision_per_class": P.tolist(), "recall_per_class": R.tolist(),
            "ap50_per_class": ap50.tolist(), "ap_per_class_all": aps.tolist()}


@torch.no_grad()
def confusion_matrix(model, loader, nc: int, conf: float = 0.25, iou_thr: float = 0.5):
    """行=预测类，列=真实类，最后一行/列是 background。"""
    model.eval()
    cm = np.zeros((nc + 1, nc + 1), dtype=int)
    for batch in loader:
        imgs = batch["img"].to(next(model.parameters()).device)
        imgsz = imgs.shape[-1]
        out = model(imgs)
        y = out[0][0] if isinstance(out[0], tuple) else out[0]
        for b in range(imgs.shape[0]):
            db, sb, dc = decode_prediction(y[b], conf)
            db, dc = db.cpu(), dc.cpu()
            m = batch["batch_idx"] == b
            gb = xywh2xyxy(batch["bboxes"][m].cpu()) * imgsz
            gc = batch["cls"][m].cpu().long()
            matched_gt = set()
            if len(db) and len(gb):
                iou = box_iou(db, gb).numpy()
                for i in range(len(db)):
                    j = int(np.argmax(iou[i]))
                    if iou[i, j] >= iou_thr and j not in matched_gt:
                        matched_gt.add(j)
                        cm[int(dc[i]), int(gc[j])] += 1
                    else:
                        cm[int(dc[i]), nc] += 1        # 预测有、无匹配 -> 误检
            for j in range(len(gb)):
                if j not in matched_gt:
                    cm[nc, int(gc[j])] += 1            # 漏检
    return cm


def benchmark(model, imgsz: int, device, iters: int = 50, warmup: int = 10, batch: int = 1):
    model.eval()
    x = torch.randn(batch, 3, imgsz, imgsz, device=device)
    with torch.no_grad():
        for _ in range(warmup):
            model(x)
        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(iters):
            model(x)
        if device.type == "cuda":
            torch.cuda.synchronize()
        dt = (time.perf_counter() - t0) / iters
    return {"fps": 1.0 / dt * batch, "latency_ms": dt * 1000 * 1.0}


def count_params(model):
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {"params": total, "params_trainable": trainable,
            "params_m": round(total / 1e6, 3)}


def gflops(model, imgsz: int, device):
    try:
        import thop
        x = torch.zeros(1, 3, imgsz, imgsz, device=device)
        macs, params = thop.profile(model, inputs=(x,), verbose=False)
        return round(float(macs) * 2 / 1e9, 2)   # MACs -> FLOPs(G)
    except Exception as e:  # noqa: BLE001
        print(f"[WARN] thop 统计失败：{e}")
        return None


@torch.no_grad()
def collect_embeddings(model, loader, device):
    zs, ys = [], []
    for batch in loader:
        imgs = batch["img"].to(device)
        out = model(imgs)
        aux = out[1]
        zs.append(aux["z"].cpu().numpy())
        # 取该图的主类别（一张图可能有多个，取第一个用于可视化）
        for b in range(imgs.shape[0]):
            m = batch["batch_idx"] == b
            ys.append(int(batch["cls"][m][0]) if m.any() else -1)
    return np.concatenate(zs, 0), np.array(ys)
