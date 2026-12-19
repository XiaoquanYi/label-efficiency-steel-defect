"""在 5 折测试集（合计 1800 张）上统计 conf=0.25 的逐类召回与 6×6 混淆矩阵。

用于把引言/讨论里关于"哪两类被漏检"的叙述换成干净口径的实测数字：
逐图推理 -> 与 GT 按 IoU 0.5 做贪心匹配（不区分类别，才能记录跨类混淆）
-> 累加 5 折到一张全局矩阵。

用法：
    python -m tools.confusion_cv --tags base,d3 --device 0
输出：
    runs/confusion_cv_<tag>.json   混淆矩阵 + 逐类召回
    runs/confusion_cv_<tag>.png    归一化混淆矩阵图
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from data.dataset import build_loader                        # noqa: E402
from engine.train import build_model                          # noqa: E402
from engine.validate import box_iou, decode_prediction, xywh2xyxy  # noqa: E402

CLASSES = ["crazing", "inclusion", "patches", "pitted_surface", "rolled_in_scale", "scratches"]
TAG_CFG = {"base": "configs/baseline.yaml", "d1": "configs/d1_only.yaml",
           "d3": "configs/d3_only.yaml", "d1d3": "configs/default.yaml"}


@torch.no_grad()
def fold_matrix(weights: Path, cfg_path: str, fold: int, device: str, nc: int, conf: float = 0.25):
    cfg = yaml.safe_load(open(ROOT / cfg_path, encoding="utf-8"))
    cfg["data"]["root"] = f"datasets/NEU-DET_cv/fold{fold}"
    dev = torch.device(device if device in ("cpu", "mps") else f"cuda:{device}")
    model = build_model(cfg, nc, dev)
    ck = torch.load(weights, map_location="cpu", weights_only=False)
    model.load_state_dict(ck["model"], strict=False)
    model.eval()
    _, dl = build_loader(cfg["data"]["root"], "test", int(cfg["data"]["imgsz"]), nc,
                         8, 0, shuffle=False, mosaic=0.0)
    mat = np.zeros((nc + 1, nc + 1), dtype=np.int64)   # 末行/末列 = 背景
    for batch in dl:
        imgs = batch["img"].to(dev)
        out = model(imgs)
        y = out[0][0] if isinstance(out[0], tuple) else out[0]
        if isinstance(y, dict):
            y = y["scores"]
        for b in range(imgs.shape[0]):
            boxes, scores, cls = decode_prediction(y[b], conf)
            boxes, scores, cls = boxes.cpu(), scores.cpu(), cls.cpu()
            m = batch["batch_idx"] == b
            gb = xywh2xyxy(batch["bboxes"][m].cpu()) * imgs.shape[-1]
            gc = batch["cls"][m].cpu().long()
            # 末行 = 未被任何预测匹配的 GT（漏检），末列 = 未匹配任何 GT 的预测（误检）
            if len(cls) == 0 or len(gc) == 0:
                mat[nc, :nc] += np.bincount(gc.numpy(), minlength=nc)
                if len(cls):
                    mat[:nc, nc] += np.bincount(cls.numpy(), minlength=nc)
                continue
            iou = box_iou(boxes, gb).numpy()
            used_p, used_g = set(), set()
            for gi in range(len(gc)):
                cand = [pi for pi in range(len(cls))
                        if pi not in used_p and iou[pi, gi] >= 0.5]
                if not cand:
                    continue
                pi = max(cand, key=lambda x: float(scores[x]))
                used_p.add(pi)
                used_g.add(gi)
                mat[int(gc[gi]), int(cls[pi])] += 1
            for gi in range(len(gc)):
                if gi not in used_g:
                    mat[nc, int(gc[gi])] += 1
            for pi in range(len(cls)):
                if pi not in used_p:
                    mat[int(cls[pi]), nc] += 1
    return mat


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--folds", default="0,1,2,3,4")
    ap.add_argument("--tags", default="base,d3")
    ap.add_argument("--device", default="0")
    ap.add_argument("--conf", type=float, default=0.25)
    a = ap.parse_args()
    folds = [int(x) for x in a.folds.split(",")]
    tags = [x.strip() for x in a.tags.split(",")]
    nc = len(CLASSES)

    for t in tags:
        mat = np.zeros((nc + 1, nc + 1), dtype=np.int64)
        for k in folds:
            w = ROOT / f"runs/cv_f{k}_{t}/last.pt"
            if not w.exists():
                print(f"[warn] 缺 {w}")
                continue
            mat += fold_matrix(w, TAG_CFG[t], k, a.device, nc, a.conf)
            print(f"  {t} fold{k} 完成", flush=True)
        out = {}
        for i in range(nc):
            gt = int(mat[i, i]) + int(mat[nc, i])      # 命中的 GT + 漏检的 GT
            out[i] = {"gt": gt, "matched": int(mat[i, i]),
                      "recall": round(float(mat[i, i]) / max(1, gt), 4)}
        # 跨类混淆（GT 行内除对角之外的转移）
        cross = {f"{CLASSES[g]}->{CLASSES[p]}":
                 int(mat[g, p]) for g in range(nc) for p in range(nc)
                 if g != p and mat[g, p] > 0}
        res = {"conf": a.conf, "folds": folds, "n_images": 1800,
               "matrix_row_gt_col_pred": mat.tolist(), "classes": CLASSES,
               "per_class": out, "cross_class": cross,
               "background_fn": int(mat[nc, :nc].sum()), "background_fp": int(mat[:nc, nc].sum())}
        p = ROOT / f"runs/confusion_cv_{t}.json"
        p.write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"[{t}] 逐类召回:")
        for c, v in out.items():
            print(f"  {CLASSES[c]:16s} gt={v['gt']:4d}  recall@0.25={v['recall']:.3f}")
        print(f"  背景(漏检)={res['background_fn']}  背景(误检)={res['background_fp']}")
        for kk, vv in cross.items():
            print(f"  {kk}: {vv}")

        try:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
            fig, ax = plt.subplots(figsize=(4.6, 4.0), dpi=320)
            norm = mat[:nc, :nc] / np.maximum(mat[:nc, :nc].sum(axis=1, keepdims=True), 1)
            im = ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
            short = ["Cr", "In", "Pa", "PS", "RS", "Sc"]
            ax.set_xticks(range(nc)); ax.set_xticklabels(short, fontsize=8)
            ax.set_yticks(range(nc)); ax.set_yticklabels(short, fontsize=8)
            ax.set_xlabel("predicted", fontsize=8); ax.set_ylabel("ground truth", fontsize=8)
            for i in range(nc):
                for j in range(nc):
                    v = norm[i, j]
                    ax.text(j, i, f"{v:.2f}" if v > 0.001 else "", ha="center", va="center",
                            fontsize=7, color="white" if v > 0.55 else "#333333")
            fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
            fig.tight_layout()
            fig.savefig(ROOT / f"runs/confusion_cv_{t}.png", bbox_inches="tight", facecolor="white")
        except Exception as e:  # noqa: BLE001
            print("画图失败:", e)


if __name__ == "__main__":
    main()
