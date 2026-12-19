"""测试集配对 bootstrap 置信区间。

对每个 (配置, 种子) 在测试集上跑一遍推理，逐图缓存每个预测框的
(score, class, 与 GT 匹配的 tp 标记[10 个 IoU 阈值]), 然后对图像做有放回
重采样 B 次, 用同一组重采样索引计算两个模型的 mAP50 差值 —— 得到 Δ 的
95% CI 与单侧 p 值(Δ<=0 的比例)。

用法:
  python -m tools.bootstrap_ci --seeds 0,1,2 --B 2000 --device cpu
  python -m tools.bootstrap_ci --seeds 0,1,2,3,4 --B 2000 --device cpu
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch
import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from data.dataset import build_loader                     # noqa: E402
from engine.train import build_model                      # noqa: E402
from engine.validate import IOUV, decode_prediction, xywh2xyxy  # noqa: E402

TAGS = [("base", "Baseline", "configs/baseline.yaml"),
        ("d1", "+D1", "configs/d1_only.yaml"),
        ("d3", "+D3", "configs/d3_only.yaml"),
        ("d1d3", "D1+D3", "configs/default.yaml")]


def _match(db, dc, gb, gc, iou_thr):
    """同类最优匹配；返回 (tp[n], matched_gt_idx[n])。"""
    n = len(dc)
    tp = np.zeros(n, dtype=bool)
    n_gt = int(len(gc))
    if n_gt == 0 or n == 0:
        return tp
    from engine.validate import box_iou
    iou = box_iou(db, gb).numpy()
    used = set()
    for i in range(n):
        cand = np.where(gc.numpy() == int(dc[i]))[0]
        if len(cand) == 0:
            continue
        best = int(cand[np.argmax(iou[i, cand])])
        if iou[i, best] >= iou_thr and best not in used:
            tp[i] = True
            used.add(best)
    return tp


@torch.no_grad()
def infer_cache(weights: Path, cfg_path: str, cache: Path, device: str):
    """返回 list[dict]: 每张测试图一个 {scores, cls, tp(n,10), ngt}。"""
    cfg = yaml.safe_load(open(ROOT / cfg_path, encoding="utf-8"))
    nc = int(cfg["data"]["nc"])
    dev = torch.device(device)
    model = build_model(cfg, nc, dev)
    ck = torch.load(weights, map_location="cpu", weights_only=False)
    model.load_state_dict(ck["model"], strict=False)
    model.eval()

    _, dl = build_loader(cfg["data"]["root"], "test", int(cfg["data"]["imgsz"]), nc,
                         8, 0, shuffle=False, mosaic=0.0)
    recs = []
    for bi, batch in enumerate(dl):
        imgs = batch["img"].to(dev)
        imgsz = imgs.shape[-1]
        out = model(imgs)
        y = out[0][0] if isinstance(out[0], tuple) else out[0]
        if isinstance(y, dict):
            y = y["scores"]
        for b in range(imgs.shape[0]):
            boxes, scores, cls = decode_prediction(y[b], 0.001)
            m = batch["batch_idx"] == b
            gb = xywh2xyxy(batch["bboxes"][m].cpu()) * imgsz
            gc = batch["cls"][m].cpu().long()
            if len(cls):
                tp = np.stack([_match(boxes, cls, gb, gc, t) for t in IOUV], axis=1)
            else:
                tp = np.zeros((0, len(IOUV)), dtype=bool)
            recs.append({"scores": scores.numpy().astype(np.float32),
                         "cls": cls.numpy().astype(np.int16),
                         "tp": tp.astype(bool),
                         "ngt": np.bincount(gc.numpy(), minlength=nc).astype(np.int32)})
        print(f"  batch {bi + 1}/{len(dl)}", end="\r", flush=True)

    cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        cache,
        scores=np.concatenate([r["scores"] for r in recs]) if any(len(r["scores"]) for r in recs) else np.zeros(0, np.float32),
        cls=np.concatenate([r["cls"] for r in recs]) if any(len(r["cls"]) for r in recs) else np.zeros(0, np.int16),
        tp=np.concatenate([r["tp"] for r in recs]) if any(len(r["tp"]) for r in recs) else np.zeros((0, len(IOUV)), bool),
        ngt=np.stack([r["ngt"] for r in recs]),
        nper=np.array([len(r["scores"]) for r in recs], dtype=np.int32),
    )
    print(f"\n  cached -> {cache}")
    return recs


def _ap(scores, tps, n_gt):
    if n_gt == 0 or len(scores) == 0:
        return 0.0
    order = np.argsort(-scores)
    tp = tps[order]
    tp_cum = np.cumsum(tp)
    fp_cum = np.cumsum(~tp)
    rec = tp_cum / (n_gt + 1e-9)
    prec = tp_cum / (tp_cum + fp_cum + 1e-9)
    r_u, idx = np.unique(rec, return_index=True)
    p_i = np.interp(np.linspace(0, 1, 101), r_u, prec[idx])
    return float(p_i.mean())


def map_from_ids(cache_npz, ids, nc, thr_index):
    """用给定的图像 id 列表重算 mAP(某个 IoU 阈值)。"""
    nper = cache_npz["nper"]
    offs = np.concatenate([[0], np.cumsum(nper)])
    aps = []
    for c in range(nc):
        parts, n_gt = [], 0
        for i in ids:
            a, b = offs[i], offs[i + 1]
            n_gt += int(cache_npz["ngt"][i, c])
            if b > a:
                cls = cache_npz["cls"][a:b]
                sel = cls == c
                if sel.any():
                    parts.append((cache_npz["scores"][a:b][sel],
                                  cache_npz["tp"][a:b, thr_index][sel]))
        if n_gt == 0 or not parts:
            continue
        s = np.concatenate([p[0] for p in parts])
        t = np.concatenate([p[1] for p in parts])
        aps.append(_ap(s, t, n_gt))
    return float(np.mean(aps)) if aps else 0.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--split", default="test", choices=["test", "val"])
    ap.add_argument("--B", type=int, default=2000)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--cache", default="runs/_boot_cache")
    ap.add_argument("--out", default="runs/bootstrap_ci.json")
    a = ap.parse_args()

    seeds = [int(s) for s in a.seeds.split(",")]
    cdir = ROOT / a.cache

    # 1) 缓存推理结果（每图检测数单独存，便于按图重采样）
    for tag, _, cfgp in TAGS:
        for s in seeds:
            w = ROOT / f"runs/{tag}_s{s}/best.pt"
            cfile = cdir / f"{tag}_s{s}.npz"
            if cfile.exists():
                print(f"[cache] {tag}_s{s} 已存在，跳过推理")
                continue
            if not w.exists():
                print(f"[warn] 缺权重 {w}，跳过")
                continue
            print(f"[infer] {tag}_s{s} on {a.split} ({a.device})")
            infer_cache(w, cfgp, cfile, a.device)

    # 2) 载入缓存
    data = {}
    for tag, _, _ in TAGS:
        for s in seeds:
            f = cdir / f"{tag}_s{s}.npz"
            if not f.exists():
                continue
            z = np.load(f)
            if "nper" not in z:
                print(f"[error] {f.name} 缺少 nper，请删除该缓存后重跑")
                return
            data[(tag, s)] = dict(scores=z["scores"], cls=z["cls"], tp=z["tp"],
                                  ngt=z["ngt"], nper=z["nper"])
    if not data:
        print("没有可用缓存")
        return

    nimg = int(next(iter(data.values()))["nper"].shape[0])
    nc = int(next(iter(data.values()))["ngt"].shape[1])
    rng = np.random.default_rng(20261125)
    res = {"split": a.split, "seeds": seeds, "B": a.B, "n_images": nimg}

    # 3) 点估计（全量，校验与 metrics.json 一致）
    point = {}
    for (tag, s), d in data.items():
        point[(tag, s)] = map_from_ids(d, np.arange(nimg), nc, 0)
    res["point_mAP50"] = {f"{t}_s{s}": round(v, 4) for (t, s), v in point.items()}
    print("\n== 全量点估计 (test mAP50) ==")
    for k, v in res["point_mAP50"].items():
        print(f"  {k}: {v}")

    # 4) 配对 bootstrap
    ids_pool = np.arange(nimg)
    out_ci = {}
    for tag in ("d1", "d3", "d1d3"):
        avail = [s for s in seeds if (tag, s) in data and ("base", s) in data]
        if not avail:
            continue
        deltas_pooled = []
        per_seed = {}
        for s in avail:
            db, dm = data[("base", s)], data[(tag, s)]
            diffs = np.empty(a.B)
            for b in range(a.B):
                ids = rng.choice(ids_pool, size=nimg, replace=True)
                diffs[b] = map_from_ids(dm, ids, nc, 0) - map_from_ids(db, ids, nc, 0)
            ci = np.percentile(diffs, [2.5, 97.5])
            p1 = float((diffs <= 0).mean())
            per_seed[f"s{s}"] = {"delta": round(float(point[(tag, s)] - point[("base", s)]), 4),
                                 "mean_boot": round(float(diffs.mean()), 4),
                                 "ci95": [round(float(ci[0]), 4), round(float(ci[1]), 4)],
                                 "p_one_sided": round(p1, 4)}
            deltas_pooled.append(diffs)
        pooled = np.mean(np.stack(deltas_pooled), axis=0)
        ci = np.percentile(pooled, [2.5, 97.5])
        out_ci[tag] = {"per_seed": per_seed,
                       "pooled": {"mean": round(float(pooled.mean()), 4),
                                  "ci95": [round(float(ci[0]), 4), round(float(ci[1]), 4)],
                                  "p_one_sided": round(float((pooled <= 0).mean()), 4),
                                  "n_seeds": len(avail)}}
        print(f"\n== {tag} vs base (test mAP50) ==")
        for k, v in per_seed.items():
            print(f"  {k}: Δ={v['delta']:+.4f}  CI95=[{v['ci95'][0]:+.4f},{v['ci95'][1]:+.4f}]  p={v['p_one_sided']:.3f}")
        print(f"  pooled({len(avail)} seeds): Δ={out_ci[tag]['pooled']['mean']:+.4f}  "
              f"CI95=[{out_ci[tag]['pooled']['ci95'][0]:+.4f},{out_ci[tag]['pooled']['ci95'][1]:+.4f}]  "
              f"p={out_ci[tag]['pooled']['p_one_sided']:.3f}")

    res["paired_bootstrap"] = out_ci
    Path(ROOT / a.out).write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n写入 {a.out}")


if __name__ == "__main__":
    main()
