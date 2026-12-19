"""跨数据集候选框召回诊断（参数化版）。

用法：
    python tools/_recall_cross.py --root datasets/OV/gc10_all \
        --ckpt runs/agn_neu_f0_s0/best.pt --config configs/agn_gc10all.yaml

回答：NEU 训练出的类无关检测器，在 GC10 的 10 类上单靠定位能命中多少。
这是跨数据集冷启动的精度上限（k=0 时没有分类器，只能报召回）。
"""
from __future__ import annotations

import argparse
import sys

sys.path.insert(0, ".")
import torch
import yaml
from torchvision.ops import box_iou, nms

from baselines.eval_ours_fewshot_det import extract
from data.dataset import build_loader
from models.freq_decoupled import FreqDecoupledDetector

ap = argparse.ArgumentParser()
ap.add_argument("--config", default="configs/agn_gc10all.yaml")
ap.add_argument("--root", default="datasets/OV/gc10_all")
ap.add_argument("--ckpt", default="runs/agn_neu_f0_s0/best.pt")
ap.add_argument("--split", default="test_unseen")
a = ap.parse_args()

cfg = yaml.safe_load(open(a.config, encoding="utf-8").read())
dev = torch.device("cuda")
imgsz = 640
names = cfg["data"]["unseen_names"]
n_cls = len(names)

m = FreqDecoupledDetector(nc=1, cfg=cfg["model"]["cfg"], pretrained=None,
                          hf_width=int(cfg["model"].get("hf_width", 32)),
                          use_hf=True, gate_mode="class").to(dev)
ck = torch.load(a.ckpt, map_location="cpu", weights_only=False)
m.load_state_dict(ck["model"], strict=False)
m.eval()
print(f"起点 {a.ckpt} (epoch={ck.get('epoch')}) -> {a.root} / {a.split}")
print(f"{n_cls} 类: {names}")

_, ld = build_loader(a.root, a.split, imgsz, n_cls, 8, 0, shuffle=False, mosaic=0.0)
recs = extract(m, None, ld, dev, imgsz)
print(f"图像 {len(recs)} 张")

for conf in (0.001, 0.005, 0.01, 0.05):
    tot = hit = nbox = 0
    per = [0] * n_cls
    pn = [0] * n_cls
    with torch.no_grad():
        for r in recs:
            keep = r["score"] > conf
            bx = r["boxes"][keep]
            sc = r["score"][keep]
            if len(bx):
                bx = bx[nms(bx, sc, 0.7)]
            nbox += len(bx)
            g = r["gt_boxes"]
            gc = r["gt_cls"]
            for j in range(len(g)):
                c = int(gc[j])
                pn[c] += 1
                tot += 1
                if len(bx) == 0:
                    continue
                if float(box_iou(bx, g[j:j + 1])[:, 0].max()) >= 0.5:
                    hit += 1
                    per[c] += 1
    print(f"conf={conf:<6} recall@0.5={hit / max(tot, 1):.4f} "
          f"逐类={ {names[i]: round(per[i] / max(pn[i], 1), 3) for i in range(n_cls)} } "
          f"框/图={nbox / len(recs):.1f} n_gt={tot}")
