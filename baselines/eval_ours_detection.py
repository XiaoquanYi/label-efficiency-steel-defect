"""
本文方法的**端到端开放词汇检测**评估——与 YOLO-World / Grounding-DINO 同口径。

为什么必须有这个脚本：
  test_ov.py 里的 zero-shot top-1 用的是 GT 框 oracle 定位（OV-COCO 协议），
  衡量"给对位置能不能认对"。但基线是端到端检测器（自己出框 + 出类），
  两者不能同表比 mAP。要做 Table 2 的公平对比，本文也必须"自己出框"。

流程（推理时完全不看 GT）：
  1. 检测头前向，取所有可见类的最大分数作为类别无关 objectness；
  2. 低阈值 + 类别无关 NMS 收集候选框；
  3. 每个候选框用 P3 + ROI 池化 → 投影到教师空间；
  4. 与未见到文本原型算余弦相似度，作为该框属于各未见类的分数；
  5. 生成 (boxes, scores, cls) 交给与基线相同的 compute_map。

已知局限（论文 limitation 要写）：候选框来自"已知类检测头"的响应，若模型对
未见缺陷完全无响应，就没有候选框 → 该类 mAP=0。这正是"开放词汇检测"的难点，
也是本文蒸馏要解决的问题：跨模态对齐让已知类头部对未知缺陷仍保持响应。
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "baselines"))

from baselines.eval_common import build_gts, evaluate_dets, save_result  # noqa: E402
from data.dataset import build_loader  # noqa: E402
from engine.validate import xywh2xyxy  # noqa: E402
from models.freq_decoupled import FreqDecoupledDetector  # noqa: E402
from student_detector.vl_align_branch import VLAlignBranch  # noqa: E402
from teacher_model.prompt_template import build_class_prompts  # noqa: E402
from teacher_model.siglip_teacher import VLTeacher  # noqa: E402


def load_cfg(p):
    return yaml.safe_load(open(p, encoding="utf-8").read())


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/ov_neu.yaml")
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--root", default=None)
    ap.add_argument("--split", default="test_unseen")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--cand-conf", type=float, default=0.005,
                    help="候选框阈值（类别无关 objectness）")
    ap.add_argument("--nms-iou", type=float, default=0.7)
    ap.add_argument("--max-det", type=int, default=100)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()

    cfg = load_cfg(a.config)
    if a.root:
        cfg["data"]["root"] = a.root
    root = cfg["data"]["root"]
    vis, uns = cfg["data"]["names"], cfg["data"]["unseen_names"]
    imgsz = int(cfg["data"]["imgsz"])
    profile = cfg["data"].get("profile", "neu")
    device = torch.device(a.device)

    model = FreqDecoupledDetector(nc=len(vis), cfg=cfg["model"]["cfg"], pretrained=None,
                                  hf_width=int(cfg["model"].get("hf_width", 32)),
                                  use_hf=bool(cfg["model"].get("use_hf", True)),
                                  gate_mode=str(cfg["model"].get("gate_mode", "class"))).to(device)
    ck = torch.load(a.ckpt, map_location="cpu", weights_only=False)
    model.load_state_dict(ck["model"], strict=False)
    model.eval()

    teacher = VLTeacher(name=cfg["teacher"]["name"], device=str(device),
                        backend=cfg["teacher"].get("backend", "auto"),
                        cache_dir=cfg["teacher"].get("cache_dir", "runs/cache"))
    prompts = build_class_prompts(uns, style=cfg["teacher"].get("prompt_style", "full"),
                                 profile=profile)
    proto = teacher.class_prototypes(uns, prompts,
                                     neg_weight=float(cfg["loss"].get("vl_neg", 0.0)))
    align = VLAlignBranch(in_dim=int(cfg["model"].get("emb_dim", 128)),
                          out_dim=teacher.dim).to(device)
    if ck.get("align") is not None:
        align.load_state_dict(ck["align"])
    align.eval()

    # test_unseen 的标签空间是未见类（0..M-1），loader 的 nc 传 M 才不会过滤标签
    _, loader = build_loader(root, a.split, imgsz, len(uns),
                             int(cfg["train"]["batch"]), int(cfg["train"]["workers"]),
                             shuffle=False, mosaic=0.0)

    from torchvision.ops import nms as tv_nms
    dets, gts = [], []
    n_cand = n_det = 0
    for bi, batch in enumerate(loader):
        if a.limit and bi * int(cfg["train"]["batch"]) >= a.limit:
            break
        imgs = batch["img"].to(device)
        preds, aux = model(imgs)
        y = preds[0] if isinstance(preds, tuple) else preds
        feat = getattr(model, "_p3", None)
        B = imgs.shape[0]

        for b in range(B):
            yb = y[b] if y.dim() == 3 else y
            boxes = xywh2xyxy(yb[:4].t())                 # 640 像素空间
            score, _ = yb[4:].t().max(dim=1)              # 类别无关 objectness
            keep = score > a.cand_conf
            bx, sc = boxes[keep], score[keep]
            if bx.numel():
                idx = tv_nms(bx, sc, a.nms_iou)[:a.max_det]
                bx, sc = bx[idx], sc[idx]
            n_cand += len(bx)

            if len(bx) == 0:
                dets.append({"boxes": torch.zeros(0, 4), "scores": torch.zeros(0),
                             "cls": torch.zeros(0)})
            else:
                # ROI 池化 -> 投影 -> 与未见原型相似度
                W = H = imgsz
                rois = torch.cat([torch.full((len(bx), 1), float(b), device=device,
                                             dtype=bx.dtype), bx], 1)
                from torchvision.ops import roi_align as tv_roi
                pooled = tv_roi(feat[b:b + 1].float(), rois, output_size=1,
                                spatial_scale=1.0, aligned=True).flatten(1)
                emb = F.normalize(align.proj(pooled), dim=-1)
                sim = emb @ proto.t()                      # (N, M)
                # 相似度当分数，objectness 做加权（避免低响应区域被高分污染）
                score_mat = sim.clamp(min=0) * sc.unsqueeze(1).sqrt()
                all_b, all_s, all_c = [], [], []
                for m in range(len(uns)):
                    all_b.append(bx)
                    all_s.append(score_mat[:, m])
                    all_c.append(torch.full((len(bx),), float(m), device=device))
                dets.append({"boxes": torch.cat(all_b).cpu(),
                             "scores": torch.cat(all_s).cpu(),
                             "cls": torch.cat(all_c).cpu()})

            m_gt = batch["batch_idx"] == b
            gb = xywh2xyxy(batch["bboxes"][m_gt]) * imgsz
            gts.append({"boxes": gb.cpu(), "cls": batch["cls"][m_gt].cpu()})

    n_det = sum(len(d["scores"]) for d in dets)
    res = evaluate_dets(dets, gts, len(uns), verbose=True)
    payload = {
        "method": "Ours (VL-Distill, end-to-end OV)", "ckpt": str(a.ckpt),
        "root": str(root), "split": a.split, "classes": uns,
        "cand_conf": a.cand_conf, "nms_iou": a.nms_iou,
        "n_candidates": n_cand, "n_dets": n_det,
        "mAP50": res["mAP50_strict"], "mAP50_95": res["mAP50_95_strict"],
        "mAP50_official_excl_empty": res["mAP50"],
        "n_classes_with_ap": res["n_classes_with_ap"],
        "ap50_per_class": res["ap50_per_class"],
        "precision": res["precision"], "recall": res["recall"],
    }
    out = a.out or str(Path(a.ckpt).parent / f"ov_detection_{a.split}.json")
    save_result(out, payload)
    print(f"[SUMMARY] Ours end-to-end mAP50(strict)={res['mAP50_strict']:.4f}  "
          f"有效类 {res['n_classes_with_ap']}/{len(uns)}  候选 {n_cand}  输出 {n_det}")
    print(f"          逐类 AP50 = {res['ap50_per_class']}")


if __name__ == "__main__":
    main()
