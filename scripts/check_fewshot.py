"""验证 few-shot 校准：给每类 k 个标注框，能否把开放词汇识别从"不可用"救到"可用"。

三种 support 用法（都在去域均值后的空间里做）：
  proto   visual prototype：k 个 support 嵌入的均值当类原型（最贴近实际部署，零训练）
  ridge   ridge 回归把图像嵌入映到 one-hot（闭式解，秒级）
  logreg  逻辑回归

图级划分：support 与 query 不共用同一张图，避免同图多框泄漏。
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


def report(name, pred, y):
    acc = (pred == y).float().mean().item()
    per = [((pred[y == k] == k).float().mean().item() if (y == k).any() else float("nan"))
           for k in range(int(y.max().item()) + 1)]
    print(f"  {name:22s} top1={acc:.4f}  逐类={['%.3f' % v for v in per]}")
    return acc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/ov_neu.yaml")
    ap.add_argument("--root", default="datasets/OV/neu_fold0")
    ap.add_argument("--pad", type=float, default=0.15)
    ap.add_argument("--shots", type=int, nargs="*", default=[1, 5, 10, 20])
    ap.add_argument("--repeats", type=int, default=5)
    a = ap.parse_args()

    cfg = yaml.safe_load(open(a.config, encoding="utf-8").read())
    vis, uns = cfg["data"]["names"], cfg["data"]["unseen_names"]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    teacher = VLTeacher(name=cfg["teacher"]["name"], device=str(device),
                        backend=cfg["teacher"].get("backend", "auto"),
                        cache_dir=cfg["teacher"].get("cache_dir", "runs/cache"))
    view = ROOT / a.root

    Ev, yv, gv = crop_boxes(view, "test_vis", teacher, device, 0, a.pad)
    Eu, yu, gu = crop_boxes(view, "test_unseen", teacher, device, 0, a.pad)
    mu = Ev.mean(0)                      # 域均值只用可见类（部署时可用）
    Xn = F.normalize(Eu - mu, dim=-1).numpy()
    yn = yu.numpy()
    M = len(uns)

    print(f"[数据] unseen ROI={len(yn)}  每类框数={np.bincount(yn, minlength=M).tolist()}")
    print(f"[基线] 随机={1/M:.4f}")
    print("\n" + "=" * 60)
    print("zero-shot（无 support，已去域均值）")
    print("=" * 60)
    pv = build_class_prompts(vis, style=cfg["teacher"].get("prompt_style", "full"),
                             profile=cfg["data"].get("profile", "neu"))
    pu = build_class_prompts(uns, style=cfg["teacher"].get("prompt_style", "full"),
                             profile=cfg["data"].get("profile", "neu"))
    pu_t = torch.from_numpy(Xn)
    proto_u = teacher.class_prototypes(uns, pu).cpu()
    s = pu_t @ F.normalize(proto_u - mu, dim=-1).t()
    report("text proto (centered)", s.argmax(1), yu)

    from sklearn.linear_model import LogisticRegression, RidgeClassifier

    for k in a.shots:
        print("\n" + "=" * 60)
        print(f"{k}-shot（图级划分，{a.repeats} 次随机重复）")
        print("=" * 60)
        accs = {"proto": [], "ridge": [], "logreg": []}
        uq_imgs = np.unique(gu)
        for rep in range(a.repeats):
            rng = np.random.default_rng(1000 + rep)
            sup_idx, qry_mask = [], np.ones(len(yn), dtype=bool)
            # 每类随机挑 k 个框，且 support 所在的图整张从 query 移出
            picked_imgs = set()
            for c in range(M):
                cand = np.where(yn == c)[0]
                rng.shuffle(cand)
                got = []
                for i in cand:
                    if len(got) >= k:
                        break
                    if gu[i] in picked_imgs:
                        continue
                    got.append(i)
                    picked_imgs.add(gu[i])
                sup_idx += got
            sup_idx = np.array(sup_idx)
            qry_mask[np.isin(gu, list(picked_imgs))] = False
            if len(sup_idx) < M or qry_mask.sum() < M:
                continue
            Xs, ys = Xn[sup_idx], yn[sup_idx]
            Xq, yq = Xn[qry_mask], yu[qry_mask]

            # 1) visual prototype
            cents = np.stack([Xs[ys == c].mean(0) if (ys == c).any()
                              else np.zeros(Xs.shape[1]) for c in range(M)])
            cents /= np.linalg.norm(cents, axis=1, keepdims=True) + 1e-8
            accs["proto"].append((yq.numpy() == (Xq @ cents.T).argmax(1)).mean())

            # 2) ridge
            rc = RidgeClassifier(alpha=1.0).fit(Xs, ys)
            accs["ridge"].append((yq.numpy() == rc.predict(Xq)).mean())

            # 3) logreg
            lr = LogisticRegression(max_iter=3000).fit(Xs, ys)
            accs["logreg"].append((yq.numpy() == lr.predict(Xq)).mean())

        for key in ("proto", "ridge", "logreg"):
            v = np.array(accs[key])
            if len(v):
                print(f"  {key:22s} top1={v.mean():.4f} ± {v.std():.4f}  (n={len(v)})")


if __name__ == "__main__":
    main()
