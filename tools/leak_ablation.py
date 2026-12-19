"""量化测试集泄漏的影响（论文 C2 的对照实验）。

背景：OV 视图修正后，test_vis 做了图级排除——任何标注含未见类（cls>=3）的图
整张不进 test_vis。修正前，这些图会留在"已知类测试集"里，图上未标注的未见类
缺陷被检测器检出后计为 FP，系统性压低已知类 mAP。

本脚本构造"未修正"的旧划分并对比评估：

  A  corrected   OV/neu_fold0/test_vis         180 图，纯可见类
  B  leaked      OV/neu_fold0_old/test_vis     360 图，全部 test 图，只保留可见类框
  C  mixed only  OV/neu_fold0_old/mixed        180 图，仅含未见类标注的图

三组用同一个类无关检测器（nc=1）评估，strict 全类平均。B 与 A 的差即泄漏效应
（同时含图集难度差异）；C 单独量化"混合图上的可见类精度"。
"""
import json
import os
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from data.dataset import build_loader          # noqa: E402
from engine.validate import evaluate           # noqa: E402
from models.freq_decoupled import FreqDecoupledDetector  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
SRC = Path("datasets") / "NEU-DET_cv" / "fold0"
DST = ROOT / "datasets" / "OV" / "neu_fold0_old"
N_VISIBLE = 3
IMGSZ = 640

# ---------- 1. 构造旧划分 ----------
for split in ("test_vis", "mixed", "test_full"):
    for sub in ("images", "labels"):
        (DST / sub / split).mkdir(parents=True, exist_ok=True)

n_all = n_mixed = 0
for lab in sorted((SRC / "labels" / "test").glob("*.txt")):
    lines = [l.split() for l in lab.read_text().splitlines() if l.strip()]
    vis = [l for l in lines if int(float(l[0])) < N_VISIBLE]
    has_unseen = any(int(float(l[0])) >= N_VISIBLE for l in lines)

    src_img = None
    for ext in (".jpg", ".png", ".bmp", ".JPG"):
        p = SRC / "images" / "test" / (lab.stem + ext)
        if p.exists():
            src_img = p
            break
    if src_img is None:
        continue

    targets = ["test_vis", "test_full"] + (["mixed"] if has_unseen else [])
    for split in targets:
        di = DST / "images" / split / src_img.name
        if not di.exists():
            os.link(src_img, di)
        keep = lines if split == "test_full" else vis
        (DST / "labels" / split / (lab.stem + ".txt")).write_text(
            "\n".join(" ".join(l) for l in keep) + ("\n" if keep else ""), encoding="utf-8")
    n_all += 1
    if has_unseen:
        n_mixed += 1

print(f"旧划分：test_vis {n_all} 图，其中含未见类标注 {n_mixed} 图")

# ---------- 2. 评估 ----------
dev = torch.device("cuda")
m = FreqDecoupledDetector(nc=1, cfg="yolov8s.yaml", pretrained=None,
                          hf_width=32, use_hf=True, gate_mode="class").to(dev)
ck = torch.load(ROOT / "runs" / "agn_neu_f0_s0" / "best.pt",
                map_location="cpu", weights_only=False)
m.load_state_dict(ck["model"], strict=False)
m.eval()

# (tag, root, split, loader_nc) —— loader_nc 必须 >= 标签里的最大类号，
# 否则 YoloDataset.load_labels 会静默丢弃 cls >= nc 的框
CASES = [
    ("A corrected", ROOT / "datasets" / "OV" / "neu_fold0", "test_vis", N_VISIBLE),
    ("B leaked", DST, "test_vis", N_VISIBLE),
    ("C mixed only", DST, "mixed", N_VISIBLE),
    ("D full-label", DST, "test_full", 6),
]

out = {}
for tag, root, split, lnc in CASES:
    _, dl = build_loader(str(root), split, IMGSZ, lnc, 8, 0,
                         shuffle=False, mosaic=0.0)
    res = evaluate(m, dl, 1, conf=0.001, verbose=False, remap_zero=True)
    out[tag] = {"root": f"{Path(root).name}/{split}", "n_images": len(dl.dataset),
                "mAP50": round(res["mAP50"], 4),
                "mAP50_95": round(res.get("mAP50-95", float("nan")), 4),
                "P": round(res.get("precision", 0), 4),
                "R": round(res.get("recall", 0), 4)}
    print(f"{tag:14s} {out[tag]['root']:26s} n={out[tag]['n_images']:3d} "
          f"mAP50={out[tag]['mAP50']:.4f} P={out[tag]['P']:.4f} R={out[tag]['R']:.4f}")

p = ROOT / "runs" / "leak_ablation.json"
p.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")

a, b = out["A corrected"]["mAP50"], out["B leaked"]["mAP50"]
d = out["D full-label"]["mAP50"]
print(f"\n泄漏效应：{b:.4f} → {a:.4f}，修正后 {'+' if a > b else ''}{a - b:.4f} "
      f"({(a - b) / max(b, 1e-9) * 100:+.1f}%)")
print(f"归因分解：完整标注 D={d:.4f}，未标注惩罚 B-D={b - d:+.4f}，"
      f"图集难度 A-D={a - d:+.4f}")
print(f"[DONE] {p}")
