"""验证"域分量去除"能否恢复零样本文本匹配。

假设：CLIP 图像嵌入 e = μ(域分量) + δ(判别分量)，‖μ‖ >> ‖δ‖。
余弦匹配时 e·t ≈ μ·t + δ·t，前者对所有类几乎相同，argmax 完全由 μ·t 决定
→ 常数预测。若把 μ 减掉再做匹配，argmax 由 δ·t 决定 → 恢复语义判别。

μ 的估计口径必须是"训练可用统计"，不能碰测试集：
  - fit：可见类 test_vis 的 ROI 均值（模拟有标注样本可用）
  - 也报"跨数据集均值"作为敏感性

对比 4 种匹配方式 × 2 个测试集：
  raw        原始余弦
  center_c   图像与文本都减去图像域均值 μ
  center_b   只减图像侧
  whiten     减均值后再用可见类协方差白化（Procrustes-lite）
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.diagnose_image_embed import crop_boxes  # noqa: E402
from teacher_model.prompt_template import build_class_prompts  # noqa: E402
from teacher_model.siglip_teacher import VLTeacher  # noqa: E402


def eval_match(E, y, proto, mu=None, cov=None, tag=""):
    X = E.clone()
    P = proto.clone()
    if mu is not None:
        X = X - mu
        P = P - mu
    if cov is not None:
        # 白化：用可见类协方差的逆平方根（收缩版，避免奇异）
        d = X.shape[1]
        C = cov + 1e-3 * torch.eye(d)
        w, V = torch.linalg.eigh(C)
        W = V @ torch.diag(w.clamp_min(1e-6).rsqrt()) @ V.t()
        X = X @ W
        P = P @ W
    s = F.normalize(X, dim=-1) @ F.normalize(P, dim=-1).t()
    pred = s.argmax(1)
    acc = (pred == y).float().mean().item()
    import collections
    cnt = collections.Counter(pred.tolist())
    per = [(( pred[y == k] == k).float().mean().item() if (y == k).any() else float("nan"))
           for k in range(len(proto))]
    print(f"  {tag:10s} top1={acc:.4f}  分布={dict(sorted(cnt.items()))}  "
          f"逐类acc={['%.3f' % v for v in per]}")
    return acc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/ov_neu.yaml")
    ap.add_argument("--root", default="datasets/OV/neu_fold0")
    ap.add_argument("--pad", type=float, default=0.15)
    ap.add_argument("--max-img", type=int, default=0)
    a = ap.parse_args()

    cfg = yaml.safe_load(open(a.config, encoding="utf-8").read())
    vis, uns = cfg["data"]["names"], cfg["data"]["unseen_names"]
    style = cfg["teacher"].get("prompt_style", "full")
    profile = cfg["data"].get("profile", "neu")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    teacher = VLTeacher(name=cfg["teacher"]["name"], device=str(device),
                        backend=cfg["teacher"].get("backend", "auto"),
                        cache_dir=cfg["teacher"].get("cache_dir", "runs/cache"))
    view = ROOT / a.root
    pv = build_class_prompts(vis, style=style, profile=profile)
    pu = build_class_prompts(uns, style=style, profile=profile)
    proto_v = teacher.class_prototypes(vis, pv).cpu()
    proto_u = teacher.class_prototypes(uns, pu).cpu()

    Ev, yv, gv = crop_boxes(view, "test_vis", teacher, device, a.max_img, a.pad)
    Eu, yu, gu = crop_boxes(view, "test_unseen", teacher, device, a.max_img, a.pad)

    # 域均值与协方差只用可见类（有标注侧）估计
    mu = Ev.mean(0)
    Ec = Ev - mu
    cov = (Ec.t() @ Ec) / max(1, len(Ec) - 1)

    print(f"\n[域统计] ||mu||={mu.norm().item():.3f}  "
          f"可见类嵌入去均值后平均模长={Ec.norm(dim=-1).mean().item():.3f}")
    print(f"         mu 与各文本原型的余弦: " +
          ", ".join(f"{c}={float(F.normalize(mu,dim=-1)@F.normalize(p,dim=-1)):+.3f}"
                    for c, p in zip(vis + uns, torch.cat([proto_v, proto_u]))))

    for tag, E, y, P, name in (("可见类 test_vis", Ev, yv, proto_v, "vis"),
                               ("未见类 test_unseen", Eu, yu, proto_u, "unseen")):
        print(f"\n=== {tag}  (M={len(P)}, n={len(y)}) ===")
        eval_match(E, y, P, None, None, "raw")
        eval_match(E, y, P, mu, None, "center_b")
        eval_match(E, y, P, mu, cov, "whiten")

    # 敏感性：域均值改用"未知侧自身均值"（不可用于论文，只说明上界）
    print(f"\n=== 敏感性：mu 改用各侧自身均值（仅诊断上界）===")
    mu_u = Eu.mean(0)
    eval_match(Eu, yu, proto_u, mu_u, None, "self-mu")


if __name__ == "__main__":
    main()
