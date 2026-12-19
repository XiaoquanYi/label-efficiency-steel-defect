"""端到端开放词汇检测的少样本评测：与 YOLO-World / Grounding-DINO 完全同口径。

为什么用这个口径做论文主表
  - 基线（YOLO-World、Grounding-DINO）都是**自己出框 + 自己分类**的端到端检测器；
  - 我们的方法也是端到端检测器；
  - 而"冻结 CLIP + k-shot"必须依赖 GT 框（oracle 定位），不可与检测器同表，
    只能作附录里的"分类上限"参考。

流程
  1. support：每类取 k 张图里的全部 GT 框（图级，其余图不进 support）；
  2. 用学生 ROI 嵌入（去域均值 μ）算每类视觉原型；
  3. query 图：检测头出**类别无关**候选框（低阈值 + 类无关 NMS）；
  4. 每个候选框 ROI 嵌入 → 与视觉原型余弦 → 取最大类作为该框类别；
  5. 交给与基线相同的 strict compute_map。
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
from torchvision.ops import nms as tv_nms
from torchvision.ops import roi_align

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from baselines.eval_common import evaluate_dets, save_result  # noqa: E402
from data.dataset import build_loader  # noqa: E402
from engine.validate import xywh2xyxy  # noqa: E402
from models.freq_decoupled import FreqDecoupledDetector  # noqa: E402
from student_detector.vl_align_branch import VLAlignBranch  # noqa: E402
from teacher_model.siglip_teacher import VLTeacher  # noqa: E402


@torch.no_grad()
def extract(model, align, loader, device, imgsz):
    """一次前向同时拿候选框和学生 ROI 嵌入，返回按图组织的记录。"""
    recs = []
    for gi, batch in enumerate(loader):
        imgs = batch["img"].to(device)
        preds, _ = model(imgs)
        y = preds[0] if isinstance(preds, tuple) else preds
        feat = getattr(model, "_p3", None)
        B = imgs.shape[0]
        base = len(recs)
        for b in range(B):
            yb = y[b] if y.dim() == 3 else y
            boxes = xywh2xyxy(yb[:4].t())
            score, _ = yb[4:].t().max(dim=1)
            m_gt = batch["batch_idx"] == b
            gb = xywh2xyxy(batch["bboxes"][m_gt]) * imgsz
            gcls = batch["cls"][m_gt]
            recs.append({"gi": base + b, "boxes": boxes.cpu(), "score": score.cpu(),
                         "gt_boxes": gb.cpu(), "gt_cls": gcls.cpu(),
                         "feat": (feat[b:b + 1].float().cpu() if feat is not None else None)})
    return recs


def roi_embed(align, feat, boxes, device):
    if len(boxes) == 0:
        return torch.zeros(0, align.proj.out_features)
    rois = torch.cat([torch.zeros(len(boxes), 1, device=device,
                                 dtype=boxes.dtype), boxes.to(device)], 1)
    pooled = roi_align(feat.to(device), rois, output_size=1, spatial_scale=1.0,
                       aligned=True).flatten(1)
    return F.normalize(align.proj(pooled), dim=-1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/ov_neu.yaml")
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--root", default="datasets/OV/neu_fold0")
    ap.add_argument("--shots", type=int, nargs="*", default=[1, 5, 10])
    ap.add_argument("--cand-conf", type=float, default=0.005)
    ap.add_argument("--nms-iou", type=float, default=0.7)
    ap.add_argument("--max-det", type=int, default=100)
    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()

    cfg = yaml.safe_load(open(a.config, encoding="utf-8").read())
    uns = cfg["data"]["unseen_names"]
    vis = cfg["data"]["names"]
    imgsz = int(cfg["data"]["imgsz"])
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
    align = VLAlignBranch(in_dim=int(cfg["model"].get("emb_dim", 128)),
                          out_dim=teacher.dim).to(device)
    if ck.get("align") is not None:
        align.load_state_dict(ck["align"])
    align.eval()

    # 域均值 μ：可见类 test_vis 的教师嵌入均值（部署可得的统计）
    from scripts.diagnose_image_embed import crop_boxes
    Ev, _, _ = crop_boxes(Path(a.root), "test_vis", teacher, device, 0, 0.0)
    mu = Ev.mean(0)

    _, loader = build_loader(a.root, "test_unseen", imgsz, len(uns),
                             int(cfg["train"]["batch"]), int(cfg["train"]["workers"]),
                             shuffle=False, mosaic=0.0)
    recs = extract(model, align, loader, device, imgsz)
    print(f"[数据] query 图 {len(recs)} 张，GT 框 {sum(len(r['gt_cls']) for r in recs)}")

    results = {}
    for k in a.shots:
        accs = []
        for rep in range(a.repeats):
            rng = np.random.default_rng(1000 + rep)
            # support：每类随机挑 k 张图（整图），其余图作为 query
            gids = np.array([r["gi"] for r in recs])
            sup_imgs = set()
            ok = True
            for c in range(len(uns)):
                cand = [r["gi"] for r in recs if (r["gt_cls"] == c).any()]
                cand = list(dict.fromkeys(cand))
                rng.shuffle(cand)
                picked = [g for g in cand if g not in sup_imgs][:k]
                if len(picked) < k:
                    ok = False
                    break
                sup_imgs.update(picked)
            if not ok:
                print(f"  [WARN] {k}-shot 该折不足，跳过")
                break
            # 收集 support 框嵌入
            sup_e, sup_y = [], []
            for r in recs:
                if r["gi"] not in sup_imgs:
                    continue
                emb = roi_embed(align, r["feat"], r["gt_boxes"], device)
                sup_e.append((emb - mu.to(emb.device)).cpu())
                sup_y.append(r["gt_cls"])
            SE = F.normalize(torch.cat(sup_e), dim=-1)
            SY = torch.cat(sup_y)
            cents = torch.stack([SE[SY == c].mean(0) if (SY == c).any()
                                 else torch.zeros(SE.shape[1]) for c in range(len(uns))])
            cents = F.normalize(cents, dim=-1)

            # query 检测
            dets, gts = [], []
            for r in recs:
                if r["gi"] in sup_imgs:
                    continue
                keep = r["score"] > a.cand_conf
                bx, sc = r["boxes"][keep], r["score"][keep]
                if len(bx):
                    idx = tv_nms(bx, sc, a.nms_iou)[:a.max_det]
                    bx, sc = bx[idx], sc[idx]
                if len(bx) == 0:
                    dets.append({"boxes": torch.zeros(0, 4), "scores": torch.zeros(0),
                                 "cls": torch.zeros(0)})
                else:
                    emb = roi_embed(align, r["feat"], bx, device).cpu()
                    emb = F.normalize(emb - mu, dim=-1)
                    sim = (emb @ cents.t()).clamp(min=0)
                    best, cls = sim.max(1)
                    dets.append({"boxes": bx.detach(), "scores": (best * sc.sqrt()).detach(),
                                 "cls": cls.float().detach()})
                gts.append({"boxes": r["gt_boxes"], "cls": r["gt_cls"]})
            res = evaluate_dets(dets, gts, len(uns), verbose=False)
            accs.append(res["mAP50_strict"])
            if rep == 0:
                last = res
        if accs:
            results[f"{k}shot"] = {"mAP50": float(np.mean(accs)), "std": float(np.std(accs)),
                                   "n_img": len(recs) - len(sup_imgs),
                                   "ap50": last["ap50_per_class"],
                                   "n_cls_ap": last["n_classes_with_ap"]}
            print(f"  {k}-shot: mAP50(strict) = {np.mean(accs):.4f} ± {np.std(accs):.4f}  "
                  f"逐类 AP50={['%.3f' % v for v in last['ap50_per_class']]}  "
                  f"有效类 {last['n_classes_with_ap']}/{len(uns)}  query图 {len(recs)-len(sup_imgs)}")

    out = a.out or str(Path(a.ckpt).parent / "ov_fewshot_detection.json")
    save_result(out, {"ckpt": str(a.ckpt), "root": a.root, "results": results,
                      "cand_conf": a.cand_conf})
    print(f"[DONE] {out}")


if __name__ == "__main__":
    main()
