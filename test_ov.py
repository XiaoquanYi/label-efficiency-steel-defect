"""
开放词汇评测入口（Table 2 右半边 + Fig. 定性图的数据源）。

    python test_ov.py --config configs/ov_neu.yaml --ckpt runs/ov_neu_vl/best.pt \
        --root datasets/OV/neu_fold0

输出三组数：
  A. Closed-set：已知类检测 mAP50 / mAP50-95（evaluate，口径同第一篇）
  B. Zero-shot：未见类 top-1 / macro-F1 / retrieval mAP / AUROC（GT 框 oracle 定位）
  C. Teacher baseline：直接把教师（CLIP/SigLIP）零样本用在同样的 GT 框上

C 是审稿人一定会问的对照——"既然教师零样本就能做，为什么要蒸馏学生"。
三者放同一张表，回答才成立：学生（轻量、可部署）接近甚至超过教师零样本，
且已知类检测能力是教师完全不具备的。
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import yaml

from data.dataset import build_loader
from engine.validate import count_params, evaluate
from models.freq_decoupled import FreqDecoupledDetector
from student_detector.vl_align_branch import VLAlignBranch
from teacher_model.prompt_template import build_class_prompts
from teacher_model.siglip_teacher import build_teacher
from utils.metrics_ov import collect_roi_embeddings, summarize


def load_cfg(path):
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def build_model(cfg, nc, device):
    m = FreqDecoupledDetector(
        nc=nc, cfg=cfg["model"]["cfg"], pretrained=None,
        hf_width=int(cfg["model"].get("hf_width", 32)),
        use_hf=bool(cfg["model"].get("use_hf", True)),
        gate_mode=str(cfg["model"].get("gate_mode", "class")))
    return m.to(device)


@torch.no_grad()
def teacher_zero_shot(teacher, loader, proto, device, max_boxes=400):
    """教师直接在 GT 框裁剪区域上做零样本匹配（不训练）。"""
    embs, ys = [], []
    for batch in loader:
        imgs = batch["img"].to(device)
        B, _, H, W = imgs.shape
        xyxy = torch.stack([batch["bboxes"][:, 0] - batch["bboxes"][:, 2] / 2,
                            batch["bboxes"][:, 1] - batch["bboxes"][:, 3] / 2,
                            batch["bboxes"][:, 0] + batch["bboxes"][:, 2] / 2,
                            batch["bboxes"][:, 1] + batch["bboxes"][:, 3] / 2], 1).to(device)
        bidx = batch["batch_idx"].to(device)
        crops = []
        for i in range(len(xyxy)):
            b = bidx[i].long()
            x1, y1, x2, y2 = (xyxy[i] * torch.tensor([W, H, W, H], device=device)).long()
            x1, x2 = x1.clamp(0, W - 2), x2.clamp(1, W - 1)
            y1, y2 = y1.clamp(0, H - 2), y2.clamp(1, H - 1)
            if x2 <= x1 or y2 <= y1:
                x2, y2 = x1 + 2, y1 + 2
            c = imgs[b, :, y1:y2, x1:x2]
            c = F.interpolate(c.unsqueeze(0), size=(224, 224), mode="bilinear",
                              align_corners=False)[0]
            crops.append(c)
        if not crops:
            continue
        e = teacher.encode_image(torch.stack(crops, 0))
        embs.append(e.float().cpu().numpy())
        ys.append(batch["cls"].cpu().numpy())
        if max_boxes and sum(len(a) for a in ys) >= max_boxes:
            break
    if not embs:
        return np.zeros((0, 1), np.float32), np.zeros((0,), np.int64)
    return np.concatenate(embs, 0), np.concatenate(ys, 0).astype(np.int64)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/ov_neu.yaml")
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--root", default=None, help="覆盖 data.root（OV 视图目录）")
    ap.add_argument("--device", default=None)
    ap.add_argument("--out", default=None, help="结果 json 路径，默认与 ckpt 同目录")
    ap.add_argument("--no-teacher", action="store_true", help="跳过教师零样本对照（无网络时）")
    a = ap.parse_args()

    cfg = load_cfg(a.config)
    if a.root:
        cfg["data"]["root"] = a.root
    device = torch.device(a.device if a.device else
                          ("cuda" if torch.cuda.is_available() else "cpu"))
    root = cfg["data"]["root"]
    vis, uns = cfg["data"]["names"], cfg["data"]["unseen_names"]
    nc, imgsz = len(vis), int(cfg["data"]["imgsz"])
    profile = cfg["data"].get("profile", "neu")

    model = build_model(cfg, nc, device)
    ck = torch.load(a.ckpt, map_location="cpu", weights_only=False)
    model.load_state_dict(ck["model"], strict=False)
    model.eval()
    print(f"[INFO] 载入权重 {a.ckpt} (epoch={ck.get('epoch')}, best mAP50={ck.get('best_map50')})")
    print(f"[INFO] 参数量 {count_params(model)['params_m']} M（VL 分支不计入推理）")

    # ---------------- A. closed-set ----------------
    teacher = None if a.no_teacher else build_teacher(cfg, str(device))
    tcfg = cfg.get("teacher", {})
    pos_prompts_vis = build_class_prompts(vis, style=tcfg.get("prompt_style", "full"),
                                         profile=profile)
    pos_prompts_uns = build_class_prompts(uns, style=tcfg.get("prompt_style", "full"),
                                          profile=profile)

    results = {"ckpt": str(a.ckpt), "config": a.config, "classes": {"visible": vis, "unseen": uns}}

    # OV 视图里可见类测试集叫 test_vis；若数据源只有 train/val 两段，退回 val
    vis_split = "test_vis" if (Path(root) / "images" / "test_vis").exists() else "val"
    _, test_vis = build_loader(root, vis_split, imgsz, nc, int(cfg["train"]["batch"]),
                              int(cfg["train"]["workers"]), shuffle=False, mosaic=0.0)
    print(f"[INFO] 可见类评估划分：{vis_split}")
    res_cs = evaluate(model, test_vis, nc, conf=float(cfg["val"]["conf"]))
    results["closed_set"] = {k: res_cs[k] for k in ("mAP50", "mAP50-95", "precision", "recall")}
    # strict 口径：全类平均（零检出记 0）。基线表必须用这个口径，否则与
    # YOLO-World / Grounding-DINO 的对比不成立（它们的弱类会整类零检出）
    aps = np.asarray(res_cs["ap_per_class_all"], dtype=np.float64)
    results["closed_set"]["mAP50_strict"] = float(aps[:, 0].mean())
    results["closed_set"]["mAP50_95_strict"] = float(aps.mean())
    results["closed_set"]["n_classes_with_ap"] = int((aps[:, 0] > 0).sum())
    print(f"[A] 已知类 mAP50={res_cs['mAP50']:.4f}  mAP50-95={res_cs['mAP50-95']:.4f}  "
          f"| strict mAP50={aps[:, 0].mean():.4f}  有效类 {(aps[:, 0] > 0).sum()}/{nc}")

    # ---------------- 学生嵌入 ----------------
    align = None
    proj_roi = None
    emb_dim = int(cfg.get("model", {}).get("emb_dim", 128))
    if teacher is not None and ck.get("align") is not None:
        align = VLAlignBranch(in_dim=emb_dim, out_dim=teacher.dim).to(device)
        align.load_state_dict(ck["align"])
        align.eval()
        if float(cfg.get("loss", {}).get("vl_roi", 0)) > 0:
            proj_roi = align.proj   # 简化：ROI 与整图共用投影（训练时若启用独立 ROI 分支需改）
    proto_vis = proto_uns = None
    if teacher is not None:
        proto_vis = teacher.class_prototypes(vis, pos_prompts_vis,
                                            neg_weight=float(cfg.get("loss", {}).get("vl_neg", 0)))
        proto_uns = teacher.class_prototypes(uns, pos_prompts_uns,
                                            neg_weight=float(cfg.get("loss", {}).get("vl_neg", 0)))

    if align is not None:
        # 已知类（用已知原型，验证对齐没把可见类语义带偏）
        e_vis, y_vis, _ = collect_roi_embeddings(model, align, test_vis, device, proj_roi)
        results["known_classification"] = summarize(
            e_vis, y_vis, proto_vis.cpu().numpy(), vis)
        print(f"[B0] 已知类 top1={results['known_classification']['top1']:.4f} "
              f"F1={results['known_classification']['macro_f1']:.4f}")

    # ---------------- B. zero-shot 未见类 ----------------
    _, test_uns = build_loader(root, "test_unseen", imgsz, len(uns),
                              int(cfg["train"]["batch"]), int(cfg["train"]["workers"]),
                              shuffle=False, mosaic=0.0)
    if align is not None:
        e_uns, y_uns, _ = collect_roi_embeddings(model, align, test_uns, device, proj_roi)
        results["zero_shot_student"] = summarize(
            e_uns, y_uns, proto_uns.cpu().numpy(), uns,
            known_emb=e_vis if align is not None else None)
        z = results["zero_shot_student"]
        print(f"[B] 未见类 top1={z['top1']:.4f} (95%CI {z['top1_ci95'][1]:.3f}~"
              f"{z['top1_ci95'][2]:.3f})  F1={z['macro_f1']:.4f}  "
              f"retrieval mAP={z['retrieval_mAP']:.4f}  AUROC={z.get('auroc')}")
    else:
        print("[WARN] ckpt 中没有 VL 对齐分支，跳过学生零样本评估")

    # ---------------- C. 教师零样本对照 ----------------
    if teacher is not None and proto_uns is not None:
        t_emb, t_y = teacher_zero_shot(teacher, test_uns, proto_uns, device)
        # 教师裁剪区域是 224×224 的 letterbox 片段，与 GT 类一一对应
        keep = t_y < len(uns)
        results["zero_shot_teacher"] = summarize(
            t_emb[keep], t_y[keep], proto_uns.cpu().numpy(), uns)
        tz = results["zero_shot_teacher"]
        print(f"[C] 教师零样本 top1={tz['top1']:.4f}  F1={tz['macro_f1']:.4f}  "
              f"retrieval mAP={tz['retrieval_mAP']:.4f}")

    out = Path(a.out) if a.out else Path(a.ckpt).parent / "ov_eval.json"
    out.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[DONE] {out}")


if __name__ == "__main__":
    main()
