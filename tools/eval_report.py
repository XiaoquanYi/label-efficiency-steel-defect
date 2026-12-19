"""
评估报告：一张命令产出论文要的所有数字与图。

    python -m tools.eval_report --weights runs/d1d3_neu/best.pt --config configs/default.yaml

产出（runs/<name>/report/）：
    metrics.json         mAP50 / mAP50-95 / 逐类 AP / Params / GFLOPs / FPS
    metrics.csv          论文表格直接粘
    confusion.json       confusion matrix（也是混淆感知采样器的输入）
    fig_confusion.png    论文 Fig.6
    fig_per_class_ap.png 论文 Fig.7（逐类对比）
    fig_tsne.png         论文 Fig.8（特征可分性，审稿人最爱看）
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import yaml

from data.dataset import build_loader
from engine.train import build_model
from engine.validate import (benchmark, collect_embeddings, confusion_matrix,
                             count_params, evaluate, gflops)

CLASSES = ["crazing", "inclusion", "patches", "pitted_surface", "rolled_in_scale", "scratches"]


def plot_confusion(cm: np.ndarray, out: Path, names=None):
    # cm 是 (nc+1) × (nc+1)，类别名按 nc 自动补全，兼容 NEU(6) 与 GC10(10)
    nc = cm.shape[0] - 1
    if names is None or len(names) != nc:
        names = [f"c{i}" for i in range(nc)]
    cm_n = cm.astype(float) / (cm.sum(1, keepdims=True) + 1e-9)
    plt.figure(figsize=(6.2, 5.2), dpi=200)
    im = plt.imshow(cm_n, cmap="Blues", vmin=0, vmax=1)
    plt.colorbar(im, fraction=0.046)
    ticks = names + ["background"]
    plt.xticks(range(len(ticks)), ticks, rotation=35, ha="right", fontsize=8)
    plt.yticks(range(len(ticks)), ticks, fontsize=8)
    plt.xlabel("Ground truth")
    plt.ylabel("Prediction")
    for i in range(cm_n.shape[0]):
        for j in range(cm_n.shape[1]):
            if cm[i, j]:
                plt.text(j, i, str(cm[i, j]), ha="center", va="center", fontsize=7,
                         color="white" if cm_n[i, j] > 0.5 else "black")
    plt.title("Confusion matrix (IoU=0.5, conf=0.25)")
    plt.tight_layout()
    plt.savefig(out / "fig_confusion.png")
    plt.close()


def plot_per_class(ap50, out: Path, names=None, tag=""):
    # 类别数不再假定为 NEU 的 6 类：名字长度与 AP 长度不一致时退回 c0..cN，
    # 否则 GC10（10 类）会在 matplotlib 里报 shape mismatch
    if names is None or len(names) != len(ap50):
        names = [f"c{i}" for i in range(len(ap50))]
    plt.figure(figsize=(7, 3.2), dpi=200)
    colors = ["#4C78A8" if v >= np.mean(ap50) else "#E45756" for v in ap50]
    plt.bar(names, ap50, color=colors)
    for i, v in enumerate(ap50):
        plt.text(i, v + 0.01, f"{v:.3f}", ha="center", fontsize=7)
    plt.ylim(0, 1.05)
    plt.xticks(rotation=25, ha="right", fontsize=8)
    plt.ylabel("AP@0.5")
    plt.title(f"Per-class AP {tag}".strip())
    plt.tight_layout()
    plt.savefig(out / "fig_per_class_ap.png")
    plt.close()


def plot_tsne(z: np.ndarray, y: np.ndarray, out: Path, names=CLASSES):
    try:
        from sklearn.manifold import TSNE
    except Exception:
        print("[WARN] 未安装 scikit-learn，跳过 t-SNE")
        return
    n = len(z)
    if n < 10:
        print("[WARN] 样本太少，跳过 t-SNE")
        return
    emb = TSNE(n_components=2, perplexity=min(30, max(5, n // 20)), init="pca",
               random_state=0).fit_transform(z)
    plt.figure(figsize=(5.6, 4.8), dpi=220)
    for c in range(len(names)):
        m = y == c
        if m.any():
            plt.scatter(emb[m, 0], emb[m, 1], s=10, alpha=0.75, label=names[c])
    plt.legend(fontsize=7, markerscale=1.6)
    plt.xticks([]), plt.yticks([])
    plt.title("t-SNE of auxiliary embeddings (val set)")
    plt.tight_layout()
    plt.savefig(out / "fig_tsne.png")
    plt.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--split", default="val", choices=["val", "test", "both"])
    ap.add_argument("--out", default=None)
    ap.add_argument("--device", default=None)
    ap.add_argument("--root", default=None,
                    help="覆盖配置里的 data.root（5 折交叉验证时指向 datasets/NEU-DET_cv/fold{k}）")
    a = ap.parse_args()

    cfg = yaml.safe_load(open(a.config, encoding="utf-8"))
    if a.root:
        cfg["data"]["root"] = a.root
    dev = a.device
    if dev and str(dev).strip().isdigit():
        dev = f"cuda:{str(dev).strip()}"
    device = torch.device(dev or ("cuda" if torch.cuda.is_available() else "cpu"))
    nc = int(cfg["data"]["nc"])
    # 类别名从配置读，而不是硬编码 NEU 的 6 类（GC10 是 10 类）
    cls_names = list(cfg["data"].get("names") or CLASSES)
    if len(cls_names) != nc:
        cls_names = [f"c{i}" for i in range(nc)]
    out = Path(a.out or (Path(cfg["project"]) / cfg["name"] / "report"))
    out.mkdir(parents=True, exist_ok=True)

    model = build_model(cfg, nc, device)
    ck = torch.load(a.weights, map_location="cpu", weights_only=False)
    model.load_state_dict(ck["model"], strict=False)
    model.eval()

    report = {"weights": str(a.weights), "epoch": ck.get("epoch"),
              "params": count_params(model),
              "gflops": gflops(model, int(cfg["data"]["imgsz"]), device),
              "speed": benchmark(model, int(cfg["data"]["imgsz"]), device)}
    report["params"].pop("params_trainable", None)

    splits = ["val", "test"] if a.split == "both" else [a.split]
    for split in splits:
        ds, dl = build_loader(cfg["data"]["root"], split, int(cfg["data"]["imgsz"]), nc,
                              8, int(cfg["train"]["workers"]), shuffle=False, mosaic=0.0)
        res = evaluate(model, dl, nc, conf=float(cfg["val"]["conf"]))
        cm = confusion_matrix(model, dl, nc, conf=0.25)
        report[split] = res
        report[f"{split}_confusion"] = cm.tolist()
        if split == splits[0]:          # 图只画一份（默认 val），但两个 split 的指标都要算
            plot_confusion(cm, out, names=cls_names)
            plot_per_class(res["ap50_per_class"], out, names=cls_names, tag=f"({split})")
            # 混淆矩阵 JSON 供 data/sampler.py 使用
            (out / "confusion.json").write_text(json.dumps(
                {"classes": cls_names, "matrix": cm.tolist()}, indent=2), encoding="utf-8")
            z, y = collect_embeddings(model, dl, device)
            plot_tsne(z, y, out)

    (out / "metrics.json").write_text(json.dumps(report, indent=2, ensure_ascii=False),
                                      encoding="utf-8")

    # CSV：论文 Table 2 的雏形
    with open(out / "metrics.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["split", "class", "AP50", "P", "R", "mAP50", "mAP50-95",
                    "Params(M)", "GFLOPs", "FPS"])
        for split in splits:
            r = report[split]
            for i, cname in enumerate(cls_names):
                w.writerow([split, cname, round(r["ap50_per_class"][i], 4),
                            round(r.get("precision", 0.0), 4),
                            round(r.get("recall", 0.0), 4),
                            round(r["mAP50"], 4), round(r["mAP50-95"], 4),
                            report["params"]["params_m"], report["gflops"],
                            round(report["speed"]["fps"], 1)])

    print(f"[OK] 报告已写入 {out}")
    print(f"mAP50={report[splits[0]]['mAP50']:.4f}  mAP50-95={report[splits[0]]['mAP50-95']:.4f}  "
          f"P={report[splits[0]].get('precision',0):.4f}  R={report[splits[0]].get('recall',0):.4f}  "
          f"Params={report['params']['params_m']}M  GFLOPs={report['gflops']}  "
          f"FPS={report['speed']['fps']:.1f}")


if __name__ == "__main__":
    main()
