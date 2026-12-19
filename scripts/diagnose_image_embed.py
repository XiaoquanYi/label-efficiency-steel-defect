"""诊断：教师图像嵌入在工业缺陷 ROI 上是否还有判别性。

如果图像嵌入坍缩（框与框之间余弦接近 1），那么"文本原型匹配"无论原型多干净都会
退化成常数预测——因为 argmax 由原型与"域均值"的相似度决定，而不是语义。

输出
  1. 所有 ROI 嵌入的平均成对余弦（越接近 1 越坍缩）
  2. 类中心两两余弦
  3. 最近邻(KNN, k=5)分类准确率 + 随机基线（1/M）
  4. 线性探针（逻辑回归）留一折准确率 —— 检验"线性可读性"，即信息是否存在但需要映射
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import yaml
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from teacher_model.prompt_template import build_class_prompts  # noqa: E402
from teacher_model.siglip_teacher import VLTeacher  # noqa: E402


def crop_boxes(view: Path, split: str, teacher, device, max_img: int = 0, pad: float = 0.0):
    ims_dir, lab_dir = view / "images" / split, view / "labels" / split
    embs, labels, imgs_id = [], [], []
    files = sorted(p for p in ims_dir.glob("*") if p.suffix.lower() in (".jpg", ".png", ".bmp"))
    if max_img:
        files = files[:max_img]
    for gi, ip in enumerate(files):
        lp = lab_dir / f"{ip.stem}.txt"
        if not lp.exists():
            continue
        img = Image.open(ip).convert("RGB")
        W, H = img.size
        raw = [ln.split() for ln in lp.read_text().splitlines() if ln.strip()]
        crops, cls = [], []
        for r in raw:
            c = int(float(r[0]))
            x, y, w, h = (float(v) for v in r[1:5])
            if pad:
                x, y = x - pad * w, y - pad * h
                w, h = w * (1 + 2 * pad), h * (1 + 2 * pad)
            x0, y0 = max(0.0, (x - w / 2)) * W, max(0.0, (y - h / 2)) * H
            x1, y1 = min(1.0, (x + w / 2)) * W, min(1.0, (y + h / 2)) * H
            if x1 - x0 < 4 or y1 - y0 < 4:
                continue
            crops.append(img.crop((int(x0), int(y0), int(x1), int(y1))))
            cls.append(c)
        if not crops:
            continue
        # 统一到教师尺寸后按 batch 编码
        size = teacher.image_size
        arr = torch.stack([
            torch.from_numpy(np.asarray(c.resize((size, size), Image.BILINEAR),
                                        dtype=np.float32).transpose(2, 0, 1) / 255.0)
            for c in crops])
        emb = teacher.encode_image(arr.to(device))
        embs.append(emb.cpu())
        labels += cls
        imgs_id += [gi] * len(cls)
    if not embs:
        return (torch.zeros(0, teacher.dim), torch.zeros(0, dtype=torch.long),
                np.zeros(0, dtype=np.int64))
    return torch.cat(embs), torch.tensor(labels, dtype=torch.long), np.array(imgs_id)


def report(tag, E, y, gid, n_cls, proto=None, class_names=None):
    print(f"\n{'='*66}\n[{tag}]  n_roi={len(y)}  n_cls={n_cls}  n_img={len(set(gid.tolist()))}\n{'='*66}")
    if len(y) < 10:
        print("  样本太少，跳过")
        return
    print(f"  各类框数: {np.bincount(y.numpy(), minlength=n_cls).tolist()}")

    G = E @ E.t()
    n = len(y)
    off = (G.sum().item() - G.diag().sum().item()) / max(1, n * (n - 1))
    print(f"  ROI 嵌入平均成对余弦 = {off:.4f}   (接近 1 说明坍缩，健康值一般 <0.6)")

    cents = torch.stack([E[y == k].mean(0) if (y == k).any() else torch.zeros(E.shape[1])
                         for k in range(n_cls)])
    cn = F.normalize(cents, dim=-1)
    C = cn @ cn.t()
    print(f"  类中心两两余弦:")
    hdr = "".join(f"{(class_names[k][:9] if class_names else str(k)):>11s}" for k in range(n_cls))
    print("            " + hdr)
    for i in range(n_cls):
        print(f"  {(class_names[i][:9] if class_names else str(i)):10s}" +
              "".join(f"{C[i,j]:11.4f}" for j in range(n_cls)))

    # 图级留出 KNN：留出一整张图，防止同图多框互为近邻造成虚高
    sim = E @ E.t().clone()
    pred = torch.zeros(len(y), dtype=torch.long)
    for g in np.unique(gid):
        te = np.where(gid == g)[0]
        tr = np.where(gid != g)[0]
        if len(tr) == 0:
            continue
        k = min(5, len(tr))
        top = sim[te][:, tr].topk(k, dim=1).indices
        pred[te] = y[tr][top].mode(dim=1).values
    acc = (pred == y).float().mean().item()
    print(f"  KNN(k=5) 图级留出准确率 = {acc:.4f}   (随机基线 {1/n_cls:.4f})")

    # 线性探针：图级 5 折，避免同图泄漏
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import GroupKFold
    X = E.numpy()
    uq = np.unique(gid)
    nsp = min(5, len(uq))
    gkf = GroupKFold(n_splits=nsp)
    accs = []
    for tr, te in gkf.split(X, y.numpy(), groups=gid):
        clf = LogisticRegression(max_iter=3000)
        clf.fit(X[tr], y.numpy()[tr])
        accs.append((clf.predict(X[te]) == y.numpy()[te]).mean())
    accs = np.array(accs)
    print(f"  线性探针 图级{nsp}折准确率 = {accs.mean():.4f} ± {accs.std():.4f}")

    if proto is not None:
        s = F.normalize(E, dim=-1) @ proto.cpu().t()
        pm = s.argmax(1)
        import collections
        cnt = collections.Counter(pm.tolist())
        print(f"  文本原型直接匹配: 预测分布 {dict(cnt)}  "
              f"准确率 {(pm == y).float().mean().item():.4f}")
        print(f"  逐类相似度均值: " + ", ".join(
            f"{(class_names[k][:9] if class_names else k)}={s[y==k].mean(0)[k].item():.3f}"
            if (y == k).any() else f"{k}=n/a" for k in range(n_cls)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/ov_neu.yaml")
    ap.add_argument("--root", default="datasets/OV/neu_fold0")
    ap.add_argument("--teacher", default=None)
    ap.add_argument("--pad", type=float, default=0.15, help="框外扩比例，给语义上下文")
    ap.add_argument("--max-img", type=int, default=0)
    a = ap.parse_args()

    cfg = yaml.safe_load(open(a.config, encoding="utf-8").read())
    tname = a.teacher or cfg["teacher"]["name"]
    vis, uns = cfg["data"]["names"], cfg["data"]["unseen_names"]
    style = cfg["teacher"].get("prompt_style", "full")
    profile = cfg["data"].get("profile", "neu")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    teacher = VLTeacher(name=tname, device=str(device),
                        backend=cfg["teacher"].get("backend", "auto"),
                        cache_dir=cfg["teacher"].get("cache_dir", "runs/cache"))
    print(f"[teacher] {tname}  dim={teacher.dim}  pad={a.pad}")

    view = ROOT / a.root
    for split, classes in (("test_vis", vis), ("test_unseen", uns)):
        E, y, gid = crop_boxes(view, split, teacher, device, a.max_img, a.pad)
        prompts = build_class_prompts(classes, style=style, profile=profile)
        proto = teacher.class_prototypes(classes, prompts) if len(y) else None
        report(f"{split} ({a.root})", E, y, gid, len(classes), proto, classes)


if __name__ == "__main__":
    main()
