"""5 折 CV 的逐图配对 bootstrap（1800 张全量）。

每折测试集 360 张，5 折互不重叠、并集恰好是全 1800 张。把 5 折的逐图预测
按 fold 顺序拼接成一个 1800 张的池，在这个池上做有放回重采样，用同一组
重采样索引同时重算 Baseline 与对比配置的 mAP50，差值即 Δ 的 bootstrap 分布。

实现要点：把"重复某张图 m 次"表示成该图所有检测框的权重 m，然后用加权 AP
（加权 cumsum）计算，避免每轮真的复制数组，1800 张 × 2000 轮可在数分钟内完成。

用法：
    python -m tools.bootstrap_ci_cv --B 2000 --device 0
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from data.dataset import build_loader                        # noqa: E402
from engine.train import build_model                          # noqa: E402
from engine.validate import IOUV, decode_prediction, xywh2xyxy  # noqa: E402

TAGS = [("base", "Baseline", "configs/baseline.yaml"),
        ("d1", "+D1", "configs/d1_only.yaml"),
        ("d3", "+D3", "configs/d3_only.yaml"),
        ("d1d3", "D1+D3", "configs/default.yaml")]


def _match(db, dc, gb, gc, iou_thr):
    n = len(dc)
    tp = np.zeros(n, dtype=bool)
    if len(gc) == 0 or n == 0:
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
def infer_cache(weights: Path, cfg_path: str, fold: int, cache: Path, device: str):
    cfg = yaml.safe_load(open(ROOT / cfg_path, encoding="utf-8"))
    cfg["data"]["root"] = f"datasets/NEU-DET_cv/fold{fold}"
    nc = int(cfg["data"]["nc"])
    dev = torch.device(device if device in ("cpu", "mps") else f"cuda:{device}")
    model = build_model(cfg, nc, dev)
    ck = torch.load(weights, map_location="cpu", weights_only=False)
    model.load_state_dict(ck["model"], strict=False)
    model.eval()

    _, dl = build_loader(cfg["data"]["root"], "test", int(cfg["data"]["imgsz"]), nc,
                         8, 0, shuffle=False, mosaic=0.0)
    recs = []
    for batch in dl:
        imgs = batch["img"].to(dev)
        imgsz = imgs.shape[-1]
        out = model(imgs)
        y = out[0][0] if isinstance(out[0], tuple) else out[0]
        if isinstance(y, dict):
            y = y["scores"]
        for b in range(imgs.shape[0]):
            boxes, scores, cls = decode_prediction(y[b], 0.001)
            boxes, scores, cls = boxes.cpu(), scores.cpu(), cls.cpu()
            m = batch["batch_idx"] == b
            gb = xywh2xyxy(batch["bboxes"][m].cpu()) * imgsz
            gc = batch["cls"][m].cpu().long()
            tp = (np.stack([_match(boxes, cls, gb, gc, t) for t in IOUV], axis=1)
                  if len(cls) else np.zeros((0, len(IOUV)), bool))
            recs.append({"scores": scores.detach().cpu().numpy().astype(np.float32),
                         "cls": cls.detach().cpu().numpy().astype(np.int16),
                         "tp": tp.astype(bool),
                         "ngt": np.bincount(gc.numpy(), minlength=nc).astype(np.int32)})
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        cache,
        scores=np.concatenate([r["scores"] for r in recs]) if any(len(r["scores"]) for r in recs) else np.zeros(0, np.float32),
        cls=np.concatenate([r["cls"] for r in recs]) if any(len(r["cls"]) for r in recs) else np.zeros(0, np.int16),
        tp=np.concatenate([r["tp"] for r in recs]) if any(len(r["tp"]) for r in recs) else np.zeros((0, len(IOUV)), bool),
        ngt=np.stack([r["ngt"] for r in recs]),
        nper=np.array([len(r["scores"]) for r in recs], dtype=np.int32),
    )
    return len(recs)


def _wap(scores, tp, w, n_gt_w):
    if n_gt_w <= 0 or len(scores) == 0:
        return 0.0
    order = np.argsort(-scores, kind="stable")
    t = tp[order]
    ww = w[order]
    tp_cum = np.cumsum(t * ww)
    fp_cum = np.cumsum((~t) * ww)
    rec = tp_cum / n_gt_w
    prec = tp_cum / (tp_cum + fp_cum + 1e-12)
    r_u, idx = np.unique(rec, return_index=True)
    p_i = np.interp(np.linspace(0, 1, 101), r_u, prec[idx])
    return float(p_i.mean())


class ModelCache:
    """把逐图检测记录摊平，保留每框所属图像索引，便于按重采样权重算 mAP。"""

    def __init__(self, z, fold_offsets_imgs):
        self.scores = z["scores"]
        self.cls = z["cls"].astype(np.int16)
        self.tp = z["tp"][:, 0]                       # 只用 IoU=0.5
        self.ngt = z["ngt"]
        self.nper = z["nper"]
        self.img = np.repeat(np.arange(len(self.nper)) + fold_offsets_imgs, self.nper)
        self.nc = self.ngt.shape[1]
        self.prep = {}
        for c in range(self.nc):
            sel = self.cls == c
            self.prep[c] = (self.scores[sel], self.tp[sel], sel)

    def map50(self, w_img):
        aps = []
        for c in range(self.nc):
            s, t, sel = self.prep[c]
            n_gt_w = float((self.ngt[:, c] * w_img).sum())
            if len(s) == 0 or n_gt_w <= 0:
                continue
            aps.append(_wap(s, t, w_img[self.img[sel]], n_gt_w))
        return float(np.mean(aps)) if aps else 0.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--folds", default="0,1,2,3,4")
    ap.add_argument("--tags", default="base,d1,d3,d1d3")
    ap.add_argument("--B", type=int, default=2000)
    ap.add_argument("--device", default="0")
    ap.add_argument("--cache", default="runs/_boot_cv")
    ap.add_argument("--out", default="runs/bootstrap_ci_cv.json")
    a = ap.parse_args()
    folds = [int(x) for x in a.folds.split(",")]
    tags = [x.strip() for x in a.tags.split(",")]
    tag_cfg = {t: c for t, _, c in TAGS}
    cdir = ROOT / a.cache

    # 1) 逐折推理缓存
    for k in folds:
        for t in tags:
            name = f"cv_f{k}_{t}"
            cf = cdir / f"{name}.npz"
            if cf.exists():
                continue
            w = ROOT / f"runs/{name}/last.pt"
            if not w.exists():
                print(f"[warn] 缺权重 {w}")
                continue
            print(f"[infer] {name} on fold{k} test", flush=True)
            n = infer_cache(w, tag_cfg[t], k, cf, a.device)
            print(f"  {n} 张图已缓存", flush=True)

    # 2) 拼接成 1800 张的池（按 fold 顺序，折间图像互不重叠）
    models, offsets = {}, {}
    off = 0
    for k in folds:
        nimg = None
        for t in tags:
            f = cdir / f"cv_f{k}_{t}.npz"
            if not f.exists():
                continue
            z = np.load(f)
            nimg = len(z["nper"])
            offsets.setdefault(k, off)
            models.setdefault(t, []).append((k, z))
        off += nimg if nimg else 0
    for t in tags:
        parts = models.get(t, [])
        if len(parts) != len(folds):
            print(f"[error] {t} 缓存不完整：{len(parts)}/{len(folds)} 折")
            return
        zs = [z for _, z in parts]
        merged = {"scores": np.concatenate([z["scores"] for z in zs]),
                  "cls": np.concatenate([z["cls"] for z in zs]),
                  "tp": np.concatenate([z["tp"] for z in zs]),
                  "ngt": np.concatenate([z["ngt"] for z in zs]),
                  "nper": np.concatenate([z["nper"] for z in zs])}
        models[t] = ModelCache(merged, 0)   # 拼接后索引从 0 连续编号

    nimg = models[tags[0]].ngt.shape[0]
    nc = models[tags[0]].nc
    print(f"\n池规模：{nimg} 张图（{len(folds)} 折）")
    w_all = np.ones(nimg)
    point = {t: models[t].map50(w_all) for t in tags}
    print("== 全量点估计 (test mAP50, last.pt) ==")
    for t in tags:
        print(f"  {t}: {point[t]:.4f}")

    # 3) 配对 bootstrap（同一组索引同时重算两配置）
    rng = np.random.default_rng(20261127)
    res = {"protocol": "5-fold CV, final-epoch weights, image-level paired bootstrap over 1800 test images",
           "n_images": nimg, "B": a.B, "point_mAP50": {t: round(v, 4) for t, v in point.items()},
           "pairs": {}}
    for t in [x for x in tags if x != "base"]:
        diffs = np.empty(a.B)
        for b in range(a.B):
            w = rng.multinomial(nimg, np.full(nimg, 1.0 / nimg)).astype(np.float64)
            diffs[b] = models[t].map50(w) - models["base"].map50(w)
        ci = np.percentile(diffs, [2.5, 97.5])
        p1 = float((diffs <= 0).mean())
        res["pairs"][t] = {"delta": round(float(point[t] - point["base"]), 4),
                           "boot_mean": round(float(diffs.mean()), 4),
                           "ci95": [round(float(ci[0]), 4), round(float(ci[1]), 4)],
                           "p_one_sided": round(p1, 4)}
        print(f"  {t:5s} Δ={res['pairs'][t]['delta']:+.4f}  "
              f"CI95=[{ci[0]:+.4f}, {ci[1]:+.4f}]  单侧 p={p1:.4f}", flush=True)

    Path(ROOT / a.out).write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n写入 {a.out}")


if __name__ == "__main__":
    main()
