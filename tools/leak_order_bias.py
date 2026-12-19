"""旧协议对"开放词汇能力强"的方法惩罚更重的量化（C2 的排序偏差证据）。

思路：用同一个类无关检测器，在旧划分（360 图，只标可见类）上评估。
构造一个"完美未知类检出者"Q —— 在检测器输出上追加 GT 未见类框（score=0.95，
即未知类召回 100%、定位 100%）。Q 在旧协议下这些框全部变成 FP。

若 Q 在旧协议下的已知类 mAP 明显低于原方法 P，而两者在修正后的纯可见划分上
不应有差别，则说明旧协议把"越能检出未知缺陷"惩罚得越重 —— 这正是与开放词汇
目标背道而驰的排序偏差。
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from data.dataset import build_loader                    # noqa: E402
from engine.validate import compute_map, decode_prediction  # noqa: E402
from models.freq_decoupled import FreqDecoupledDetector   # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
DST = ROOT / "datasets" / "OV" / "neu_fold0_old"
N_VIS = 3
IMGSZ = 640


def read_gt(split, keep_max):
    """归一化 xyxy 的 GT，按图名索引。"""
    out = {}
    for f in sorted((DST / "labels" / split).glob("*.txt")):
        rows = [l.split() for l in f.read_text().splitlines() if l.strip()]
        b, c = [], []
        for r in rows:
            k = int(float(r[0]))
            if keep_max is not None and k >= keep_max:
                continue
            x, y, w, h = (float(v) for v in r[1:])
            b.append([x - w / 2, y - h / 2, x + w / 2, y + h / 2])
            c.append(0)
        out[f.stem] = (np.array(b, dtype=np.float32).reshape(-1, 4),
                       np.array(c, dtype=np.float32))
    return out


dev = torch.device("cuda")
m = FreqDecoupledDetector(nc=1, cfg="yolov8s.yaml", pretrained=None,
                          hf_width=32, use_hf=True, gate_mode="class").to(dev)
ck = torch.load(ROOT / "runs" / "agn_neu_f0_s0" / "best.pt", map_location="cpu",
                weights_only=False)
m.load_state_dict(ck["model"], strict=False)
m.eval()

ds, dl = build_loader(str(DST), "test_full", IMGSZ, 6, 8, 0, shuffle=False, mosaic=0.0)
dets = {}
with torch.no_grad():
    i = 0
    for batch in dl:
        y = m(batch["img"].to(dev))[0]
        y = y[0] if isinstance(y, tuple) else y
        n = batch["img"].shape[0]
        for b in range(n):
            bx, sc, cl = decode_prediction(y[b], 0.001)
            # 归一化到 0..1，与标签同尺度
            dets[Path(ds.files[i + b]).stem] = (bx.cpu().numpy() / IMGSZ,
                                                sc.cpu().numpy(),
                                                np.zeros(len(sc), dtype=np.float32))
        i += n
print(f"检测完成：{len(dets)} 图")

gt_vis = read_gt("test_vis", N_VIS)    # 497 框
gt_mix = read_gt("test_full", None)    # 827 框（含未见类）


def pack(dd, inject_unseen=False):
    d_list, g_list = [], []
    for stem in sorted(dets):
        bx, sc, cl = dd[stem]
        if inject_unseen:
            ub, _ = gt_mix[stem]
            vb, _ = gt_vis[stem]
            unseen = [q for q in ub.tolist() if not any(
                abs(q[0] - p[0]) < 1e-6 and abs(q[1] - p[1]) < 1e-6 for p in vb.tolist())]
            if unseen:
                bx = np.concatenate([bx, np.array(unseen, dtype=np.float32)], 0)
                sc = np.concatenate([sc, np.full(len(unseen), 0.95, dtype=np.float32)], 0)
                cl = np.concatenate([cl, np.zeros(len(unseen), dtype=np.float32)], 0)
        d_list.append({"boxes": torch.from_numpy(bx), "scores": torch.from_numpy(sc),
                       "cls": torch.from_numpy(cl)})
        gb, gc = gt_vis[stem]
        g_list.append({"boxes": torch.from_numpy(gb), "cls": torch.from_numpy(gc)})
    return d_list, g_list


dP, g = pack(dets, False)
dQ, _ = pack(dets, True)
rP = compute_map(dP, g, 1, verbose=False)
rQ = compute_map(dQ, g, 1, verbose=False)

# 完整标注口径（827 框），作为"若标注完整"的参照
dD, gD = [], []
for stem in sorted(dets):
    bx, sc, cl = dets[stem]
    dD.append({"boxes": torch.from_numpy(bx), "scores": torch.from_numpy(sc),
               "cls": torch.from_numpy(cl)})
    gb, gc = gt_mix[stem]
    gD.append({"boxes": torch.from_numpy(gb), "cls": torch.from_numpy(gc)})
rD = compute_map(dD, gD, 1, verbose=False)

out = {
    "protocol": "leaked (360 imgs, only visible boxes labelled)",
    "P_ours_mAP50": round(rP["mAP50"], 4),
    "Q_perfect_OV_mAP50": round(rQ["mAP50"], 4),
    "D_full_label_mAP50": round(rD["mAP50"], 4),
}
print(f"P（当前方法，未知类几乎不检出）旧协议 mAP50 = {rP['mAP50']:.4f}")
print(f"Q（完美未知类检出，100% 召回+定位）旧协议 mAP50 = {rQ['mAP50']:.4f}")
print(f"D（同一检测器，标注完整）mAP50 = {rD['mAP50']:.4f}")
print(f"→ 旧协议对未知类检出能力的惩罚 = {rQ['mAP50'] - rP['mAP50']:+.4f}")

p = ROOT / "runs" / "leak_order_bias.json"
p.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
print(f"[DONE] {p}")
