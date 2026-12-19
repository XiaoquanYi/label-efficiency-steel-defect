"""少样本开放词汇评测：学生（蒸馏后）vs 冻结 CLIP 教师。

这是论文的核心对照表：同样的 k-shot 标注预算下，
  - 冻结 CLIP 直接做视觉原型（不经过我们的蒸馏）
  - 蒸馏后的学生检测器嵌入做视觉原型
若后者显著更好，说明"蒸馏让学生嵌入空间可被少量样本校准"，这就是方法贡献。

口径
  * ROI 用 GT 框（与 OV-COCO 一致，把"识别"与"定位"解耦）
  * few-shot support 与 query **图级不重叠**
  * 域均值 μ 只用可见类样本估计（部署时可得），不用测试集统计
  * 每行报 mean ± std over repeats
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
from torchvision.ops import roi_align

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.dataset import build_loader  # noqa: E402
from models.freq_decoupled import FreqDecoupledDetector  # noqa: E402
from student_detector.vl_align_branch import VLAlignBranch  # noqa: E402
from teacher_model.siglip_teacher import VLTeacher  # noqa: E402


@torch.no_grad()
def collect(cfg, ckpt, root, split, device, n_cls, pad=0.0, emb_mode="proj"):
    """返回 学生嵌入 / 教师嵌入 / 标签 / 图 id，全部来自同一批 GT 框。"""
    model = FreqDecoupledDetector(nc=int(cfg["data"]["nc_vis"]) if "nc_vis" in cfg["data"]
                                  else len(cfg["data"]["names"]),
                                  cfg=cfg["model"]["cfg"], pretrained=None,
                                  hf_width=int(cfg["model"].get("hf_width", 32)),
                                  use_hf=bool(cfg["model"].get("use_hf", True)),
                                  gate_mode=str(cfg["model"].get("gate_mode", "class"))).to(device)
    ck = torch.load(ckpt, map_location="cpu", weights_only=False)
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
    # 框级嵌入必须走训练过的那条路径：ROIAligner（vl_roi>0 时训练并在 ckpt 里）
    roi_mod = None
    probe_ch = None
    if ck.get("roi_align") is not None:
        from student_detector.vl_align_branch import ROIAligner
        for k_, v_ in ck["roi_align"].items():
            if k_.endswith("0.weight"):
                probe_ch = int(v_.shape[1])
                break
        roi_mod = ROIAligner(in_ch=probe_ch, out_dim=teacher.dim).to(device)
        roi_mod.load_state_dict(ck["roi_align"])
        roi_mod.eval()
        print(f"[INFO] 使用已训练的 ROIAligner（in_ch={probe_ch}）提取框嵌入")
    else:
        print("[WARN] ckpt 无 roi_align：退回未训练的 align.proj，少数样本精度会被低估"
              "（应设置 loss.vl_roi>0 重新训练）")

    imgsz = int(cfg["data"]["imgsz"])
    _, loader = build_loader(root, split, imgsz, n_cls, int(cfg["train"]["batch"]),
                             int(cfg["train"]["workers"]), shuffle=False, mosaic=0.0)
    S, T, Y, G = [], [], [], []
    for gi, batch in enumerate(loader):
        imgs = batch["img"].to(device)
        _, aux = model(imgs)
        feat = getattr(model, "_p3", None)
        B = imgs.shape[0]
        for b in range(B):
            m = batch["batch_idx"] == b
            if m.sum() == 0:
                continue
            gb = batch["bboxes"][m].to(device)          # 归一化 xywh
            cls = batch["cls"][m]
            # 归一化 -> 像素 xyxy（当前 imgsz 空间）
            cx, cy = gb[:, 0] * imgsz, gb[:, 1] * imgsz
            w, h = gb[:, 2] * imgsz, gb[:, 3] * imgsz
            if pad:
                cx, cy, w, h = cx, cy, w * (1 + 2 * pad), h * (1 + 2 * pad)
            x1, y1 = (cx - w / 2).clamp(0), (cy - h / 2).clamp(0)
            x2, y2 = (cx + w / 2).clamp(max=imgsz), (cy + h / 2).clamp(max=imgsz)
            xyxy = torch.stack([x1, y1, x2, y2], 1)
            if len(xyxy) == 0:
                continue
            rois = torch.cat([torch.zeros(len(xyxy), 1, device=device), xyxy], 1)
            pooled = roi_align(feat[b:b + 1].float(), rois, output_size=1,
                               spatial_scale=1.0, aligned=True).flatten(1)
            if emb_mode == "p3":
                # 上限对照：完全不投影，直接用 P3 池化特征（未蒸馏、未被压扁）
                s_emb = F.normalize(pooled, dim=-1)
            elif roi_mod is not None:
                # 训练过的框级投影
                s_emb = F.normalize(roi_mod.proj(pooled), dim=-1)
            else:
                s_emb = F.normalize(align.proj(pooled), dim=-1)
            # 教师：在同一 ROI 上编码（imgs 已是 0~1），尺寸不一要先各自 resize
            ts = teacher.image_size
            crops = []
            for (a_, b_, c_, d_) in xyxy.tolist():
                ia, ib = int(a_), int(b_)
                ic, id_ = max(ia + 2, int(c_)), max(ib + 2, int(d_))
                patch = imgs[b, :, ib:id_, ia:ic].unsqueeze(0)
                crops.append(F.interpolate(patch, size=(ts, ts), mode="bilinear",
                                           align_corners=False))
            t_emb = teacher.encode_image(torch.cat(crops, 0))
            S.append(s_emb.cpu()); T.append(t_emb.cpu())
            Y.append(cls); G += [gi * B + b] * len(cls)
    return (torch.cat(S), torch.cat(T), torch.cat(Y), np.array(G))


def fs_eval(X, y, gid, shots, repeats, seed=0, method="proto"):
    """图级划分的 k-shot 校准；method: proto（视觉原型）| ridge | logreg。"""
    M = int(y.max().item()) + 1
    out = {}
    if shots == 0:
        return out
    from sklearn.linear_model import LogisticRegression, RidgeClassifier
    accs = []
    for rep in range(repeats):
        rng = np.random.default_rng(seed + rep)
        sup, used = [], set()
        for c in range(M):
            cand = np.where(y.numpy() == c)[0]
            rng.shuffle(cand)
            got = 0
            for i in cand:
                if got >= shots:
                    break
                if gid[i] in used:
                    continue
                sup.append(i); used.add(gid[i]); got += 1
        sup = np.array(sup)
        qry = np.where(~np.isin(gid, list(used)))[0]
        if len(sup) < M or len(qry) < M:
            continue
        ys = y.numpy()[sup]
        yq = y.numpy()[qry]
        if method == "proto":
            cents = np.stack([X[sup][ys == c].mean(0) if (ys == c).any()
                              else np.zeros(X.shape[1]) for c in range(M)])
            cents /= np.linalg.norm(cents, axis=1, keepdims=True) + 1e-8
            pred = (X[qry] @ cents.T).argmax(1)
        elif method == "ridge":
            pred = RidgeClassifier(alpha=1.0).fit(X[sup], ys).predict(X[qry])
        else:
            pred = LogisticRegression(max_iter=3000).fit(X[sup], ys).predict(X[qry])
        accs.append((pred == yq).mean())
    if not accs:
        return out
    out["top1"] = float(np.mean(accs))
    out["std"] = float(np.std(accs))
    out["n"] = len(accs)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/ov_neu.yaml")
    ap.add_argument("--ckpt", nargs="*", default=None,
                    help="多个 ckpt 会逐种子评测后汇总")
    ap.add_argument("--root", default="datasets/OV/neu_fold0")
    ap.add_argument("--shots", type=int, nargs="*", default=[1, 5, 10])
    ap.add_argument("--repeats", type=int, default=10)
    ap.add_argument("--methods", nargs="*", default=["proto", "ridge"],
                    help="少样本校准器：proto 视觉原型 / ridge / logreg")
    ap.add_argument("--pad", type=float, default=0.0)
    ap.add_argument("--emb", default="proj", choices=["proj", "p3"],
                    help="proj=训练过的框级投影；p3=不投影的上限对照")
    ap.add_argument("--out", default="runs/fewshot_ov.json")
    a = ap.parse_args()

    cfg = yaml.safe_load(open(a.config, encoding="utf-8").read())
    if a.root:
        cfg["data"]["root"] = a.root
    uns = cfg["data"]["unseen_names"]
    vis = cfg["data"]["names"]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpts = a.ckpt or [str(p) for p in sorted(Path("runs").glob("ov_neu_f0_s*/best.pt"))]

    # 域均值 μ：用可见类 test_vis 的教师嵌入估计（部署可得）
    from scripts.diagnose_image_embed import crop_boxes
    teacher = VLTeacher(name=cfg["teacher"]["name"], device=str(device),
                        backend=cfg["teacher"].get("backend", "auto"),
                        cache_dir=cfg["teacher"].get("cache_dir", "runs/cache"))
    Ev, _, _ = crop_boxes(Path(a.root), "test_vis", teacher, device, 0, a.pad)
    mu = Ev.mean(0)

    results = []
    for ck in ckpts:
        if not Path(ck).exists():
            print(f"[SKIP] {ck} 不存在")
            continue
        S, T, Y, G = collect(cfg, ck, a.root, "test_unseen", device, len(uns), a.pad,
                             emb_mode=a.emb)
        row = {"ckpt": str(ck), "n_roi": int(len(Y))}
        for name, X in (("teacher", T), ("student", S)):
            # 去域均值：与学生/教师同维时才用教师侧 mu；P3 原始特征维数不同（128 vs 512），
            # 退回用该侧自身均值（诊断口径，会轻微泄漏，仅用于上限对照）
            mux = mu if X.shape[1] == mu.numel() else X.mean(0)
            Xn = F.normalize(X - mux, dim=-1).numpy()
            for k in a.shots:
                for meth in a.methods:
                    r = fs_eval(Xn, Y, G, k, a.repeats, method=meth)
                    if r:
                        tag = f"{name}_{k}shot_{meth}"
                        row[tag] = r["top1"]
                        row[tag + "_std"] = r["std"]
        results.append(row)
        print(f"[{Path(ck).parent.name}]")
        for k, v in row.items():
            if isinstance(v, float) and not k.endswith("_std"):
                sd = row.get(k + "_std", 0.0)
                print(f"    {k:26s} {v:.4f} ± {sd:.4f}")

    if results:
        print("\n=== 汇总（跨种子 mean±std）===")
        keys = [k for k in results[0] if isinstance(results[0][k], float)
                and not k.endswith("_std")]
        summary = {}
        for k in keys:
            v = np.array([r[k] for r in results if k in r])
            summary[k] = {"mean": float(v.mean()), "std": float(v.std())}
            print(f"  {k:16s} {v.mean():.4f} ± {v.std():.4f}")
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps({"per_ckpt": results, "summary": summary},
                                          ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"\n[DONE] {a.out}")


if __name__ == "__main__":
    main()
