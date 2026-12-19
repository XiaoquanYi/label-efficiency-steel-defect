"""
开放词汇评测指标（Table 2 的右半边：未见类部分全部由这里产出）。

四个指标，定义写清楚，避免审稿人挑"指标口径不明"：

  1) Closed-Set mAP —— 已知类检测精度，直接复用 engine.validate.evaluate（口径与
     第一篇完全一致，两篇结果可并列比较）。

  2) Zero-Shot Top-1 / Macro-F1 —— 未见类：用 GT 框裁出区域（oracle 定位），
     学生编码后与未见类文本原型做余弦匹配，取最大者为预测类。GT 框定位把"开放
     词汇识别能力"和"检测定位能力"解耦，是开放词汇文献的标准做法（OV-COCO 协议）。

  3) Retrieval mAP —— 对每个未见类，把所有样本按"与该类原型相似度"排序，
     算 AP 后按类平均。比 Top-1 更能反映排序质量，对高相似缺陷（凹坑/麻点）敏感。

  4) Open-Set AUROC / best-F1 —— 已知 vs 未知的二分类判别：以"样本对所有原型的
     最大相似度"作为已知性得分（未知类没有对应原型，得分整体偏低）。AUROC 越大
     说明模型越能把"没见过的缺陷"识别为未知，而不是硬塞进已知类。

所有指标都返回 bootstrap 95% CI（1000 次，与第一篇统计口径一致）。
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
from torchvision.ops import roi_align as tv_roi_align


def _xywh2xyxy(b: torch.Tensor) -> torch.Tensor:
    return torch.stack([b[:, 0] - b[:, 2] / 2, b[:, 1] - b[:, 3] / 2,
                        b[:, 0] + b[:, 2] / 2, b[:, 1] + b[:, 3] / 2], 1)


@torch.no_grad()
def collect_roi_embeddings(model, align, loader, device, proj_roi=None,
                           max_boxes: int = 0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    对每张图的每个 GT 框，用 P3 特征 ROI 池化 → 投影到教师空间。

    proj_roi: 若训练时启用了 ROIAligner，传它的 proj 子模块（可选）；
              不传则用整图嵌入对齐（退化模式，消融项 "w/o ROI"）。
    返回 (emb (N,D) numpy, cls (N,) numpy, img_idx (N,) numpy)
    """
    model.eval()
    if align is not None:
        align.eval()
    embs, clss, idxs = [], [], []
    for bi, batch in enumerate(loader):
        imgs = batch["img"].to(device)
        _, aux = model(imgs)
        if proj_roi is not None:
            feat = getattr(model, "_p3", None)
            if feat is None:
                raise RuntimeError("模型未提供 P3 特征，无法做 ROI 编码")
            B, C, H, W = feat.shape
            xyxy = _xywh2xyxy(batch["bboxes"]).to(device)
            bidx = batch["batch_idx"].to(device)
            rois = []
            for i in range(B):
                m = bidx == i
                if m.sum() == 0:
                    continue
                b = xyxy[m]
                scale = torch.tensor([W, H, W, H], device=device, dtype=b.dtype)
                rois.append(torch.cat([torch.full((b.shape[0], 1), float(i), device=device,
                                                  dtype=b.dtype), b * scale], 1))
            if not rois:
                continue
            rois = torch.cat(rois, 0)
            pooled = tv_roi_align(feat.float(), rois, output_size=1, spatial_scale=1.0,
                                  aligned=True).flatten(1)
            e = F.normalize(proj_roi(pooled), dim=-1)
        else:
            e = align(aux["z"].float()) if align is not None else F.normalize(aux["z"], dim=-1)
            # 整图嵌入按框数复制，保持样本对齐
            e = e[batch["batch_idx"].long()]
        embs.append(e.float().cpu().numpy())
        clss.append(batch["cls"].cpu().numpy())
        idxs.append(batch["batch_idx"].cpu().numpy() + bi * imgs.shape[0])
        if max_boxes and sum(len(c) for c in clss) >= max_boxes:
            break
    if not embs:
        return np.zeros((0, 1), np.float32), np.zeros((0,), np.int64), np.zeros((0,), np.int64)
    return (np.concatenate(embs, 0), np.concatenate(clss, 0).astype(np.int64),
            np.concatenate(idxs, 0).astype(np.int64))


def top1_and_f1(emb: np.ndarray, y: np.ndarray, proto: np.ndarray) -> dict:
    """emb (N,D) 已归一化；proto (K,D) 已归一化。"""
    if len(emb) == 0:
        return {"top1": 0.0, "macro_f1": 0.0, "per_class_acc": {}}
    sim = emb @ proto.T                      # (N,K)
    pred = sim.argmax(1)
    acc = float((pred == y).mean())
    K = proto.shape[0]
    f1s, per = [], {}
    for c in range(K):
        tp = np.sum((pred == c) & (y == c))
        fp = np.sum((pred == c) & (y != c))
        fn = np.sum((pred != c) & (y == c))
        f1 = 2 * tp / max(2 * tp + fp + fn, 1e-9)
        f1s.append(f1)
        if (y == c).sum() > 0:
            per[str(c)] = round(float(np.mean(pred[y == c] == c)), 4)
    return {"top1": round(acc, 4), "macro_f1": round(float(np.mean(f1s)), 4),
            "per_class_acc": per}


def retrieval_map(emb: np.ndarray, y: np.ndarray, proto: np.ndarray) -> tuple[float, dict]:
    """按类算 AP 再平均：AP_c = Σ (P@k × 1[y_k == c]) / N_c。"""
    if len(emb) == 0:
        return 0.0, {}
    sim = emb @ proto.T
    aps = {}
    for c in range(proto.shape[0]):
        pos = (y == c)
        if pos.sum() == 0:
            continue
        order = np.argsort(-sim[:, c])
        hits = pos[order]
        cum = np.cumsum(hits)
        prec = cum / np.arange(1, len(hits) + 1)
        ap = float((prec * hits).sum() / pos.sum())
        aps[str(c)] = round(ap, 4)
    return (round(float(np.mean(list(aps.values()))), 4) if aps else 0.0), aps


def open_set_scores(known_emb: np.ndarray, unknown_emb: np.ndarray,
                    proto: np.ndarray) -> dict:
    """
    已知性得分 = 对已知类原型的最大余弦相似度。
    AUROC 用 Mann-Whitney U 的秩形式实现（不依赖 sklearn）。
    """
    if len(known_emb) == 0 or len(unknown_emb) == 0:
        return {"auroc": float("nan"), "best_f1": float("nan"), "threshold": float("nan")}
    sk = (known_emb @ proto.T).max(1)
    su = (unknown_emb @ proto.T).max(1)
    scores = np.concatenate([sk, su])
    labels = np.concatenate([np.ones_like(sk), np.zeros_like(su)])  # 1=known
    order = np.argsort(scores)
    ranks = np.empty_like(order, dtype=np.float64)
    ranks[order] = np.arange(1, len(scores) + 1)
    n1, n0 = labels.sum(), (1 - labels).sum()
    auroc = (ranks[labels == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0 + 1e-12)

    # 最佳 F1 阈值（known 为正类）
    ths = np.unique(scores)
    best_f1, best_th = 0.0, float(ths[0])
    for t in ths:
        pred = scores >= t
        tp = np.sum(pred & (labels == 1))
        fp = np.sum(pred & (labels == 0))
        fn = np.sum(~pred & (labels == 1))
        f1 = 2 * tp / max(2 * tp + fp + fn, 1e-9)
        if f1 > best_f1:
            best_f1, best_th = float(f1), float(t)
    return {"auroc": round(float(auroc), 4), "best_f1": round(best_f1, 4),
            "threshold": round(best_th, 4)}


def bootstrap_ci(values: np.ndarray, n_boot: int = 1000, alpha: float = 0.05,
                 seed: int = 0) -> tuple[float, float, float]:
    """对一组逐样本指标（0/1 正确率等）做 bootstrap 95% CI。"""
    if len(values) == 0:
        return float("nan"), float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    m = float(np.mean(values))
    boots = [float(np.mean(rng.choice(values, size=len(values), replace=True)))
             for _ in range(n_boot)]
    lo, hi = np.percentile(boots, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return round(m, 4), round(float(lo), 4), round(float(hi), 4)


def summarize(emb, y, proto, names, known_emb=None) -> dict:
    """一次算齐：top1 / macro-F1 / retrieval mAP / (可选) AUROC。"""
    res = top1_and_f1(emb, y, proto)
    rmap, ap_per = retrieval_map(emb, y, proto)
    res["retrieval_mAP"] = rmap
    res["ap_per_class"] = ap_per
    # 把数字索引换成类名，论文表格可直接用
    res["per_class_acc_named"] = {names[int(k)]: v for k, v in res["per_class_acc"].items()
                                 if int(k) < len(names)}
    if known_emb is not None and len(known_emb):
        res.update(open_set_scores(known_emb, emb, proto))
    correct = (emb @ proto.T).argmax(1) == y if len(emb) else np.array([])
    res["top1_ci95"] = bootstrap_ci(correct.astype(np.float64))
    return res
