"""GC10 未见类的候选框召回诊断。

回答一个问题：finetune 后 mAP 低，是"起点检测器对 GC10 未见类没有定位能力"，
还是"定位没问题、4 类分类头 375 iter 没训够"。

做法：直接用类无关起点（nc=1）在 test_unseen 上出候选框，不算类别，
只算 IoU>=0.5 的框级召回。若召回高而 mAP 低 → 是分类头的问题。
"""
import sys

sys.path.insert(0, ".")
import torch
import yaml
from torchvision.ops import box_iou, nms

from baselines.eval_ours_fewshot_det import extract
from data.dataset import build_loader
from models.freq_decoupled import FreqDecoupledDetector

cfg = yaml.safe_load(open("configs/agn_gc10.yaml", encoding="utf-8").read())
dev = torch.device("cuda")
imgsz = 640
uns = cfg["data"]["unseen_names"]
n_cls = len(uns)

m = FreqDecoupledDetector(nc=1, cfg=cfg["model"]["cfg"], pretrained=None,
                          hf_width=int(cfg["model"].get("hf_width", 32)),
                          use_hf=True, gate_mode="class").to(dev)
ck = torch.load("runs/agn_gc10_f0_s0/best.pt", map_location="cpu", weights_only=False)
m.load_state_dict(ck["model"], strict=False)
m.eval()

_, ld = build_loader("datasets/OV/gc10_fold0", "test_unseen", imgsz, n_cls, 8, 0,
                     shuffle=False, mosaic=0.0)
recs = extract(m, None, ld, dev, imgsz)
print(f"未见类 {n_cls}: {uns}")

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
    r_all = hit / max(tot, 1)
    per_r = [round(per[i] / max(pn[i], 1), 3) for i in range(n_cls)]
    print(f"conf={conf:<6} recall@0.5={r_all:.4f} 逐类={per_r} "
          f"框/图={nbox / len(recs):.1f} n_gt={tot} 各类gt={pn}")
