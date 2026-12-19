"""
新缺陷冷启动：k-shot 微调（验证"少量标注能否让检测器上线新类"）

为什么需要这一版
----------------
实测发现：即使把检测头改成类无关（nc=1），对完全没见过的缺陷类别，候选框召回
也只有 0.06——检测器只学过 3 类外观，对异质纹理不响应。零样本这条路在"小数据
训练的检测器"上不成立（YOLO-World 能到 0.19 是靠大规模图文预训练）。

工业冷启动的真实含义是：新缺陷出现后，从产线收 k 张标注图，快速适配。所以本脚本
做的是 few-shot fine-tune：
  1. 从类无关/多类 ckpt 出发，重建 nc=3 的分类头；
  2. 冻结主干与 neck，只训检测头（分类 + 回归）；
  3. 用每类 k 张图训 N 个 iter；
  4. 在排除 support 图的 test_unseen 上评估 strict mAP50。

用法
----
& $py tools\finetune_cold.py --ckpt runs\agn_neu_f0_s0\best.pt --shots 1 5 10 --iters 100
"""
from __future__ import annotations

import argparse
import copy
import sys
import time
from pathlib import Path

import numpy as np
import random
import torch
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from data.dataset import build_loader                                  # noqa: E402
from engine.validate import evaluate                                   # noqa: E402
from models.freq_decoupled import FreqDecoupledDetector                # noqa: E402
from ultralytics.utils.loss import v8DetectionLoss                      # noqa: E402


def make_model(cfg, nc, device, pretrained=None):
    return FreqDecoupledDetector(nc=nc, cfg=cfg["model"]["cfg"], pretrained=pretrained,
                                 hf_width=int(cfg["model"].get("hf_width", 32)),
                                 use_hf=bool(cfg["model"].get("use_hf", True)),
                                 gate_mode=str(cfg["model"].get("gate_mode", "class"))).to(device)


def split_support(loader_ds_gids, gt_cls_of, n_cls, k, rng):
    sup = set()
    for c in range(n_cls):
        cand = [g for g in loader_ds_gids if c in gt_cls_of[g]]
        cand = [g for g in dict.fromkeys(cand) if g not in sup]
        rng.shuffle(cand)
        if len(cand) < k:
            return None
        sup.update(cand[:k])
    return sup


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/agn_neu.yaml")
    ap.add_argument("--bs", type=int, default=0,
                    help="覆盖 cfg 的 batch（0=用 cfg）；k 大时降 bs 可避免显存打满导致换页")
    ap.add_argument("--amp", type=int, default=0, choices=[0, 1],
                    help="0=fp32（默认，精度优先）；1=混合精度（实测掉点，慎用）")
    ap.add_argument("--ckpt", default=None, help="起点 ckpt；--from-scratch / --pretrained 时可省略")
    ap.add_argument("--pretrained", default=None,
                    help="COCO 预训练权重（如 yolov8s.pt）：同架构、同计划、同超参，"
                         "唯一差别是初始权重来自 COCO 而非本领域类无关底座。"
                         "用于回答'evaluator 为什么不直接微调一个现成预训练模型'。")
    ap.add_argument("--root", default="datasets/OV/neu_fold0")
    ap.add_argument("--shots", type=int, nargs="*", default=[1, 5, 10])
    ap.add_argument("--iters", type=int, default=100)
    ap.add_argument("--lr", type=float, default=0.002)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--train-backbone", action="store_true",
                    help="默认只训检测头；加上则解冻全部（对照用）")
    ap.add_argument("--from-scratch", action="store_true",
                    help="对照组：不加载任何预训练权重，用同样 k 张图从零训")
    ap.add_argument("--seeds", type=int, nargs="*", default=None,
                    help="多种子；省略则用 repeats 作为种子数")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    a.amp = bool(a.amp)

    cfg = yaml.safe_load(open(a.config, encoding="utf-8").read())
    uns = cfg["data"]["unseen_names"]
    n_cls = len(uns)
    imgsz = int(cfg["data"]["imgsz"])
    device = torch.device(a.device)

    _bs = a.bs if a.bs > 0 else int(cfg["train"]["batch"])
    _, loader = build_loader(a.root, "test_unseen", imgsz, n_cls, _bs,
                             0, shuffle=False, mosaic=0.0)
    ds = loader.dataset
    print(f"[配置] batch={_bs}  amp={a.amp}  iters={a.iters}")
    gids = list(range(len(ds)))
    gt_cls_of = {}
    for g in gids:
        _, cl, _ = ds.load_labels(g)
        gt_cls_of[g] = set(int(c) for c in cl)
    print(f"[数据] {a.root} test_unseen: {len(gids)} 图 / 类 {uns}")

    results = {}
    for k in a.shots:
        accs = []
        _t0 = time.time()
        for rep in range(a.repeats):
            # 真种子：此前没有任何种子设置，n 次重复实为 n 次无种子随机运行，
            # 导致同一配置两次调用可以相差 5 个点（k=10 实测 11.38 vs 16.44）。
            # 固定全局 RNG 与 cuDNN 后，重复之间的差异只来自种子本身。
            if a.seeds and rep < len(a.seeds):
                _seed = int(a.seeds[rep])
            else:
                _seed = 1000 + rep
            torch.manual_seed(_seed)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(_seed)
            np.random.seed(_seed)
            random.seed(_seed)
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
            print(f"  [seed] rep={rep} seed={_seed}", flush=True)

            rng = np.random.default_rng(4000 + rep)
            sup = split_support(gids, gt_cls_of, n_cls, k, rng)
            if sup is None:
                print(f"  [WARN] {k}-shot 支持集不足")
                break

            model = make_model(cfg, n_cls, device, a.pretrained)
            if a.pretrained:
                if rep == 0:
                    print(f"  [INFO] 起点 = COCO 预训练 {a.pretrained}"
                          f"（检测头按 nc=1→{n_cls} 重建）")
            elif a.from_scratch:
                if rep == 0:
                    print("  [INFO] 对照组：从零训练（不加载任何预训练）")
            else:
                ck = torch.load(a.ckpt, map_location="cpu", weights_only=False)
                # strict=False 只容忍缺失/多余键，形状不匹配仍会抛错，所以先按形状过滤：
                # 分类头（nc=1 → nc=3）、gates、aux_cls 都保留随机初始化，其余全部继承。
                cur = model.state_dict()
                sd = {k2: v for k2, v in ck["model"].items()
                      if k2 in cur and cur[k2].shape == v.shape}
                dropped = len(ck["model"]) - len(sd)
                model.load_state_dict(sd, strict=False)
                if rep == 0:
                    print(f"  [INFO] 继承 {len(sd)} 项，丢弃 {dropped} 项"
                          f"（分类头按 nc=1→{n_cls} 重建）")
            if not a.train_backbone:
                for n_, p_ in model.named_parameters():
                    if not n_.startswith("det.model.22"):
                        p_.requires_grad = False
            params = [p_ for p_ in model.parameters() if p_.requires_grad]
            opt = torch.optim.SGD(params, lr=a.lr, momentum=0.9, weight_decay=0.0005)
            criterion = v8DetectionLoss(model.det)
            scaler = torch.amp.GradScaler("cuda", enabled=a.amp)

            # 构造 support 子集 loader（只保留 support 图）
            sup_batches = []
            for i, b in enumerate(loader):
                B = b["img"].shape[0]
                sel = [j for j in range(B) if (i * B + j) in sup]
                if not sel:
                    continue
                sel_t = torch.tensor(sel)
                nb = {}
                keep = torch.zeros(b["img"].shape[0], dtype=torch.bool)
                keep[sel_t] = True
                nb["img"] = b["img"][keep]
                m = keep[b["batch_idx"].long()]
                nb["bboxes"] = b["bboxes"][m]
                nb["cls"] = b["cls"][m]
                # batch_idx 重映射到 0..len(sel)-1
                old2new = {int(o): n2 for n2, o in enumerate(sel)}
                nb["batch_idx"] = torch.tensor(
                    [old2new[int(v)] for v in b["batch_idx"][m]]).float()
                sup_batches.append(nb)
            if not sup_batches:
                continue

            model.train()
            _t_tr = time.time()
            for step in range(a.iters):
                nb = sup_batches[step % len(sup_batches)]
                imgs = nb["img"].to(device)
                tb = {k2: (v.to(device) if torch.is_tensor(v) else v) for k2, v in nb.items()}
                with torch.amp.autocast("cuda", enabled=a.amp):
                    preds, _ = model(imgs)
                    det_loss, _ = criterion(preds, tb)
                    loss = det_loss.sum()
                opt.zero_grad(set_to_none=True)
                scaler.scale(loss).backward()
                scaler.step(opt)
                scaler.update()
                if (step + 1) % 200 == 0:
                    _el = time.time() - _t_tr
                    print(f"    iter {step + 1}/{a.iters}  loss={float(loss):.4f}  "
                          f"{_el:.0f}s ({_el / (step + 1) * 1000:.0f} ms/iter)", flush=True)
            model.eval()

            # 评估：排除 support 图；按 EVAL_BS 批处理（逐图单张前向太慢）
            EVAL_BS = 8
            keep_ids = [g for g in gids if g not in sup]
            dets, gts = [], []
            imgsz_ = imgsz
            from engine.validate import xywh2xyxy, decode_prediction
            for i0 in range(0, len(keep_ids), EVAL_BS):
                chunk = keep_ids[i0:i0 + EVAL_BS]
                ims = torch.stack([ds[g]["img"] for g in chunk]).to(device)
                with torch.no_grad(), torch.amp.autocast("cuda", enabled=a.amp):
                    out = model(ims)
                y = out[0][0] if isinstance(out[0], tuple) else out[0]
                for bi, g in enumerate(chunk):
                    if y.dim() == 3:
                        yb = y[bi] if y.shape[0] > 1 else y[0]
                    else:
                        yb = y
                    bx, sc, cl = decode_prediction(yb, 0.001)
                    dets.append({"boxes": bx.cpu(), "scores": sc.cpu(), "cls": cl.cpu()})
                    d = ds[g]
                    gts.append({"boxes": xywh2xyxy(d["bboxes"]) * imgsz_,
                                "cls": d["cls"].long()})
            from baselines.eval_common import evaluate_dets
            res = evaluate_dets(dets, gts, n_cls, verbose=False)
            accs.append(res["mAP50_strict"])
            last = res
        _t_k = time.time() - _t0
        if accs:
            results[f"{k}shot"] = {"mAP50": float(np.mean(accs)), "std": float(np.std(accs)),
                                   "per_seed": [round(float(v), 4) for v in accs],
                                   "ap50": last["ap50_per_class"],
                                   "n_cls_ap": last["n_classes_with_ap"],
                                   "wall_sec": round(_t_k, 1)}
            print(f"  {k}-shot: mAP50(strict) = {np.mean(accs):.4f} ± {np.std(accs):.4f}  "
                  f"逐类={['%.3f' % v for v in last['ap50_per_class']]} "
                  f"有效类 {last['n_classes_with_ap']}/{n_cls}  耗时 {_t_k:.0f}s")

    if a.out:
        out = a.out
    elif a.ckpt:
        out = str(Path(a.ckpt).parent / "cold_finetune.json")
    else:
        out = "runs/cold_finetune.json"
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    import json
    json.dump({"ckpt": str(a.ckpt) if a.ckpt else None, "pretrained": a.pretrained,
               "root": a.root, "iters": a.iters, "amp": a.amp,
               "train_backbone": a.train_backbone,
               "seeds": [int(s) for s in a.seeds] if a.seeds else [1000 + r for r in range(a.repeats)],
               "results": results},
              open(out, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print(f"[DONE] {out}")


if __name__ == "__main__":
    main()
