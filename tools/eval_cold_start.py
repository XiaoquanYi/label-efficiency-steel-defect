"""
冷启动评估：类无关检测器 + 冻结 CLIP 少样本分类（论文主线方案 C 的主表口径）

流程
----
1. 类无关检测器（nc=1）在每张图上出候选框，分数 = 前景置信度；
2. support：每类 k 张图，用其 GT 框裁图 → CLIP 编码；
3. query：每个候选框裁图 → CLIP 编码；
4. 去域均值（用本次 support 框嵌入的均值，无泄漏）→ 类原型 → 余弦匹配；
   置信度 = 余弦^sim_pow × 前景^obj_pow；
5. strict mAP50（零检出类记 0），与 YOLO-World / Grounding-DINO 同口径。

关键设计：候选框与 GT 框的 CLIP 嵌入在一次遍历里全部算完并缓存（与 k-shot 的
随机划分无关），所以多个 shot / 多次重复只花 CPU 时间。

用法
----
& $py tools\eval_cold_start.py --ckpt runs\agn_neu_f0_s0\best.pt --shots 1 5 10
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import yaml
from torchvision.ops import nms as tv_nms, roi_align

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from baselines.eval_common import evaluate_dets, save_result          # noqa: E402
from data.dataset import build_loader                                 # noqa: E402
from models.freq_decoupled import FreqDecoupledDetector               # noqa: E402
from teacher_model.siglip_teacher import VLTeacher                    # noqa: E402


def crop_resize(imgs, boxes_px, size=224):
    """imgs: (N,3,H,W) 0~1；boxes_px: (N,4) 像素 xyxy，与 imgs 一一对应。"""
    rois = torch.cat([torch.arange(imgs.shape[0], device=boxes_px.device,
                                   dtype=boxes_px.dtype)[:, None], boxes_px], 1)
    out = roi_align(imgs.float(), rois, output_size=size, spatial_scale=1.0, aligned=True)
    return out.clamp(0.0, 1.0)


@torch.no_grad()
def clip_encode_boxes(teacher, img_b, boxes_px, device, chunk=32):
    """img_b: (3,H,W) 单图；boxes_px: (N,4) 像素 xyxy。返回 (N,D) 归一化嵌入。"""
    if len(boxes_px) == 0:
        return torch.zeros(0, teacher.dim, device=device)
    outs = []
    idx = boxes_px.to(device).float()
    for s in range(0, len(idx), chunk):
        sel = idx[s:s + chunk]
        reps = img_b.unsqueeze(0).expand(len(sel), -1, -1, -1)
        outs.append(teacher.encode_image(crop_resize(reps, sel)))
    return torch.cat(outs, 0)


@torch.no_grad()
def predict_boxes(model, img_b):
    """单图前向，返回 (boxes_px (N,4), score (N,))，未做 NMS。"""
    preds, _ = model(img_b.unsqueeze(0))
    y = preds[0] if isinstance(preds, tuple) else preds
    yb = y[0] if y.dim() == 3 else y
    cxy, wh = yb[:2].t(), yb[2:4].t()
    boxes = torch.cat([cxy - wh / 2, cxy + wh / 2], 1)
    score = yb[4:].t().max(dim=1).values
    return boxes, score


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/agn_neu.yaml")
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--root", default="datasets/OV/neu_fold0")
    ap.add_argument("--split", default="test_unseen")
    ap.add_argument("--shots", type=int, nargs="*", default=[1, 5, 10])
    ap.add_argument("--cand-conf", type=float, default=0.01)
    ap.add_argument("--nms-iou", type=float, default=0.7)
    ap.add_argument("--max-det", type=int, default=100)
    ap.add_argument("--sim-pow", type=float, default=1.0)
    ap.add_argument("--obj-pow", type=float, default=0.5)
    ap.add_argument("--repeats", type=int, default=10)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()

    cfg = yaml.safe_load(open(a.config, encoding="utf-8").read())
    classes = (cfg["data"]["names"] if a.split == "test_vis"
               else cfg["data"].get("unseen_names", cfg["data"]["names"]))
    n_cls = len(classes)
    imgsz = int(cfg["data"]["imgsz"])
    device = torch.device(a.device)

    model = FreqDecoupledDetector(nc=1, cfg=cfg["model"]["cfg"], pretrained=None,
                                  hf_width=int(cfg["model"].get("hf_width", 32)),
                                  use_hf=bool(cfg["model"].get("use_hf", True)),
                                  gate_mode=str(cfg["model"].get("gate_mode", "class"))).to(device)
    ck = torch.load(a.ckpt, map_location="cpu", weights_only=False)
    model.load_state_dict(ck["model"], strict=False)
    model.eval()
    print(f"[INFO] 类无关检测器（nc=1）已加载：{a.ckpt}")

    teacher = VLTeacher(name=cfg["teacher"]["name"], device=str(device),
                        backend=cfg["teacher"].get("backend", "auto"),
                        cache_dir=cfg["teacher"].get("cache_dir", "runs/cache"))

    bs = int(cfg["train"]["batch"])
    _, loader = build_loader(a.root, a.split, imgsz, n_cls, bs, 0, shuffle=False, mosaic=0.0)

    # ---- 一次遍历：候选框 + GT + 两侧 CLIP 嵌入全部算完 ----
    per_img = {}
    gi_global = 0
    for batch in loader:
        imgs = batch["img"].to(device)
        B = imgs.shape[0]
        for b in range(B):
            boxes, score = predict_boxes(model, imgs[b])
            keep = score > a.cand_conf
            bx, sc = boxes[keep], score[keep]
            if len(bx):
                idx = tv_nms(bx, sc, a.nms_iou)[:a.max_det]
                bx, sc = bx[idx], sc[idx]
            m = batch["batch_idx"] == b
            gb = batch["bboxes"][m].to(device)
            cx, cy = gb[:, 0] * imgsz, gb[:, 1] * imgsz
            w, h = gb[:, 2] * imgsz, gb[:, 3] * imgsz
            gx = torch.stack([(cx - w / 2).clamp(0), (cy - h / 2).clamp(0),
                              (cx + w / 2).clamp(max=imgsz), (cy + h / 2).clamp(max=imgsz)], 1)
            per_img[gi_global] = {
                "gt": gx.cpu(), "gt_cls": batch["cls"][m].cpu(),
                "gt_emb": clip_encode_boxes(teacher, imgs[b], gx, device).cpu(),
                "cand": bx.cpu(), "cand_score": sc.cpu(),
                "cand_emb": clip_encode_boxes(teacher, imgs[b], bx, device).cpu(),
            }
            gi_global += 1
    n_gt = int(sum(len(v["gt_cls"]) for v in per_img.values()))
    n_cand = int(sum(len(v["cand"]) for v in per_img.values()))
    print(f"[数据] {a.split}: {len(per_img)} 图 / GT {n_gt} 框 / 候选 {n_cand} 框 "
          f"({n_cand / max(len(per_img), 1):.1f}/图) / {n_cls} 类")

    gids = list(per_img.keys())
    results = {}
    for k in a.shots:
        accs, last = [], None
        for rep in range(a.repeats):
            rng = np.random.default_rng(3000 + rep)
            sup = set()
            ok = True
            for c in range(n_cls):
                cand = [g for g in gids if (per_img[g]["gt_cls"] == c).any()]
                cand = [g for g in dict.fromkeys(cand) if g not in sup]
                rng.shuffle(cand)
                if len(cand) < k:
                    ok = False
                    break
                sup.update(cand[:k])
            if not ok:
                print(f"  [WARN] {k}-shot 支持集不足，跳过")
                break

            se, sy = [], []
            for g in sup:
                se.append(per_img[g]["gt_emb"])
                sy.append(per_img[g]["gt_cls"])
            SE = torch.cat(se)
            SY = torch.cat(sy)
            mu = SE.mean(0)                      # 只用 support 估计，无泄漏
            Sn = F.normalize(SE - mu, dim=-1)
            cents = F.normalize(torch.stack([
                Sn[SY == c].mean(0) if (SY == c).any() else torch.zeros(Sn.shape[1])
                for c in range(n_cls)]), dim=-1)

            dets, gts = [], []
            for g in gids:
                v = per_img[g]
                gts.append({"boxes": v["gt"], "cls": v["gt_cls"]})
                if g in sup or len(v["cand"]) == 0:
                    dets.append({"boxes": torch.zeros(0, 4), "scores": torch.zeros(0),
                                 "cls": torch.zeros(0)})
                    continue
                emb = F.normalize(v["cand_emb"] - mu, dim=-1)
                sim = (emb @ cents.t()).clamp(min=0)
                best, cls = sim.max(1)
                conf = best.pow(a.sim_pow) * v["cand_score"].pow(a.obj_pow)
                dets.append({"boxes": v["cand"], "scores": conf, "cls": cls.float()})
            res = evaluate_dets(dets, gts, n_cls, verbose=False)
            accs.append(res["mAP50_strict"])
            last = res
        if accs:
            results[f"{k}shot"] = {"mAP50": float(np.mean(accs)), "std": float(np.std(accs)),
                                   "ap50": last["ap50_per_class"],
                                   "n_cls_ap": last["n_classes_with_ap"],
                                   "n_query": len(gids) - len(sup)}
            print(f"  {k}-shot: mAP50(strict) = {np.mean(accs):.4f} ± {np.std(accs):.4f}  "
                  f"逐类={['%.3f' % v for v in last['ap50_per_class']]} "
                  f"有效类 {last['n_classes_with_ap']}/{n_cls}")

    out = a.out or str(Path(a.ckpt).parent / "cold_start.json")
    save_result(out, {"ckpt": str(a.ckpt), "root": a.root, "split": a.split,
                      "cand_conf": a.cand_conf, "results": results})
    print(f"[DONE] {out}")


if __name__ == "__main__":
    main()
