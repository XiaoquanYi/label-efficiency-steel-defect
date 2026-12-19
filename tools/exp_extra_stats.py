r"""
A / B / C 三组补充实验的汇总统计（无 scipy 依赖，t 尾概率与配对区间由
tools/headonly_stats.py 里已有的实现提供，口径与正文 Table 5/6 一致）。

产出
----
runs/supp_extra/summary.md    人读摘要（可直接贴进正文或答复信）
runs/supp_extra/summary.json  机器可读数值

三组分别回答
------------
A：初始权重换成公开 COCO 预训练（其余完全不变），标注效率曲线是否改变
   → 若 COCO 臂全面胜出，正文主张要改；若不如本领域类无关底座，则是加分论据
B：把"哪三个类当未见"换成备选划分，交叉点是否仍是十几张的量级
C：只训检测头的回补比例在 k=20 上是否同样约一半

用法
----
& $py tools\exp_extra_stats.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from tools.headonly_stats import paired  # noqa: E402

RUNS = ROOT / "runs"
OUT = RUNS / "supp_extra"


def cell(rel: str, key_contains: str = "shot"):
    """读 finetune_cold 的输出，返回该折的种子均值与逐种子值；缺失返回 (None, None)。"""
    p = RUNS / rel
    if not p.exists():
        return None, None
    try:
        d = json.loads(p.read_text(encoding="utf-8"))
    except Exception:  # noqa: BLE001
        return None, None
    res = d.get("results") or {}
    if not res:
        return None, None
    for k, r in res.items():
        if key_contains in k:
            return float(r["mAP50"]), r.get("per_seed")
    k = next(iter(res))
    return float(res[k]["mAP50"]), res[k].get("per_seed")


def flat_map(rel: str):
    """读零样本基线输出（mAP50 在顶层，不在 results 里）。"""
    p = RUNS / rel
    if not p.exists():
        return None
    try:
        return float(json.loads(p.read_text(encoding="utf-8"))["mAP50"])
    except Exception:  # noqa: BLE001
        return None


def series(pattern: str, folds=range(5), ks=(), key="shot"):
    """返回 (per_fold: dict k->list[float|None], means: dict k->float)。"""
    per_fold = {k: [] for k in ks}
    for k in ks:
        for f in folds:
            v, _ = cell(pattern.format(f=f, k=k), key)
            per_fold[k].append(v)
    means = {}
    for k, vals in per_fold.items():
        ok = [v for v in vals if v is not None]
        means[k] = float(np.mean(ok)) if ok else None
    return per_fold, means


def stat_block(a, b, label):
    """逐折配对：a=对照，b=新臂。返回字典。"""
    pa = np.array([v for v in a], dtype=float)
    pb = np.array([v for v in b], dtype=float)
    m = ~(np.isnan(pa) | np.isnan(pb))
    base = {"label": label, "n_folds": int(m.sum())}
    if m.sum() >= 1:
        base.update({"mean_a": float(np.mean(pa[m])), "mean_b": float(np.mean(pb[m])),
                     "sd_a": (float(np.std(pa[m], ddof=1)) if m.sum() > 1 else None),
                     "sd_b": (float(np.std(pb[m], ddof=1)) if m.sum() > 1 else None),
                     "per_fold_a": [round(float(v), 4) for v in pa[m]],
                     "per_fold_b": [round(float(v), 4) for v in pb[m]]})
    if m.sum() < 2:
        base["note"] = "折数不足，暂不做配对检验"
        return base
    diff = pb[m] - pa[m]
    md, sd, t, p, lo, hi = paired(diff)
    base.update({"diff": float(md), "t": float(t), "p": float(p),
                 "ci95": [float(lo), float(hi)]})
    return base


def crossover(ks, curve, baseline, per_fold=False):
    """曲线首次达到 baseline 的 k（相邻两点线性插值）。curve/baseline 同单位。"""
    ks = list(ks)
    for i in range(1, len(ks)):
        y0, y1 = curve[i - 1], curve[i]
        if y0 is None or y1 is None:
            continue
        if y0 < baseline <= y1:
            if y1 == y0:
                return float(ks[i])
            t = (baseline - y0) / (y1 - y0)
            return float(ks[i - 1] + t * (ks[i] - ks[i - 1]))
    return None


def pct(x):
    return "—" if x is None else f"{100 * x:.2f}"


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    A = {}
    C = {}
    B = {}
    lines = []

    def w(s=""):
        lines.append(s)

    w("# 三组补充实验汇总")
    w()

    # ================================================== A：COCO 起点
    w("## A. 初始权重换成公开 COCO 预训练（其余完全不变）")
    w()
    ksA = (5, 10, 20, 50)
    main_f, main_m = series("rebuild/neu_f{f}_ft_k{k}.json", ks=ksA)
    coco_f, coco_m = series("coco/coco_f{f}_k{k}.json", ks=ksA)
    if any(v is not None for v in coco_m.values()):
        w("| k | 本领域类无关底座 | COCO 预训练起点 | 差值 | t(4) | p | 95% CI |")
        w("|---|---|---|---|---|---|---|")
        for k in ksA:
            if coco_m.get(k) is None:
                continue
            st = stat_block(main_f[k], coco_f[k], f"k={k}")
            A[f"k{k}"] = st
            w(f"| {k} | {pct(st.get('mean_a'))} | {pct(st.get('mean_b'))} | "
              f"{'—' if 'diff' not in st else '%+.2f' % (100 * st['diff'])} | "
              f"{'—' if 't' not in st else '%.2f' % st['t']} | "
              f"{'—' if 'p' not in st else ('%.2e' % st['p'])} | "
              f"{'—' if 'ci95' not in st else '[%+.2f, %+.2f]' % (100 * st['ci95'][0], 100 * st['ci95'][1])} |")
        w()
        w("判读：差值列为「COCO 臂 − 主臂」的逐折配对均值（单位：mAP50 点）。")
        w()

    # ================================================== C：head-only k=20
    w("## C. 只训检测头在 k=20 上的回补比例")
    w()
    rows = []
    for k, newdir in ((10, "headonly"), (20, "headonly20")):
        head_f, head_m = series(f"{newdir}/head_f{{f}}_k{k}.json", ks=(k,))
        full_f, full_m = series("rebuild/neu_f{f}_ft_k{k}.json", ks=(k,))
        scr_f, scr_m = series("rebuild/neu_f{f}_scratch_k{k}.json", ks=(k,))
        h, fu, sc = head_m[k], full_m[k], scr_m[k]
        rec = None if (h is None or fu is None or sc is None or fu == sc) else (h - sc) / (fu - sc)
        rows.append((k, h, fu, sc, rec))
        C[f"k{k}"] = {"head": h, "full": fu, "scratch": sc, "recovered": rec,
                      "per_fold_head": head_f[k], "per_fold_full": full_f[k]}
        if h is not None and fu is not None:
            C[f"k{k}"]["stat"] = stat_block(full_f[k], head_f[k], f"full-vs-head k={k}")
    if any(r[1] is not None for r in rows):
        w("| k | 只训头 | 全网络 | 从零臂 | 回补比例 |")
        w("|---|---|---|---|---|")
        for k, h, fu, sc, rec in rows:
            w(f"| {k} | {pct(h)} | {pct(fu)} | {pct(sc)} | "
              f"{'—' if rec is None else '%.1f%%' % (100 * rec)} |")
        w()

    # ================================================== B：替代划分
    w("## B. 替代 seen/unseen 划分（neu_hard）")
    w()
    ksB = (10, 14, 18, 20)
    alt_f, alt_m = series("altproto/alt_f{f}_k{k}.json", ks=ksB)
    zw_vals = [flat_map(f"altproto/zw_yw_name_f{f}.json") for f in range(5)]
    if zw_vals and all(v is not None for v in zw_vals):
        zw = float(np.mean(zw_vals))
    else:
        zw = None
    if any(v is not None for v in alt_m.values()):
        w("替代划分下的标注效率曲线（5 折均值，mAP50）：")
        w()
        w("| k | " + " | ".join(str(k) for k in ksB) + " |")
        w("|---|" + "---|" * len(ksB))
        w("| 迁移臂 | " + " | ".join(pct(alt_m[k]) for k in ksB) + " |")
        w()
        if zw is not None:
            w(f"同一划分上的零样本基线（YOLO-World v2-s, 类名提示）：**{100 * zw:.2f}**")
            w()
            per_fold_x = []
            for f in range(5):
                cv = [alt_f[k][f] for k in ksB]
                x = crossover(ksB, cv, zw_vals[f])
                per_fold_x.append(x)
            xs = [x for x in per_fold_x if x is not None]
            if xs:
                w("逐折交叉点：" + " / ".join(
                    "—" if x is None else f"{x:.1f}" for x in per_fold_x))
                w()
                w(f"均值 {np.mean(xs):.2f} ± {np.std(xs, ddof=1) if len(xs) > 1 else 0:.2f}"
                  f"（n={len(xs)} 折落在曲线覆盖范围内）")
            B["alt_curve"] = {str(k): alt_m[k] for k in ksB}
            B["zero_shot"] = zw
            B["crossover_per_fold"] = per_fold_x
            if xs:
                B["crossover_mean"] = float(np.mean(xs))
                B["crossover_sd"] = float(np.std(xs, ddof=1)) if len(xs) > 1 else 0.0
        w()

    # 底座强度对照：证明两套划分的底座本身不同，读数时不能直接并列
    def base_map(path):
        p = RUNS / path
        if not p.exists():
            return None
        try:
            return json.loads(p.read_text(encoding="utf-8")).get("best_map50")
        except Exception:  # noqa: BLE001
            return None

    main_base = [base_map(f"agn_neu_f{f}_s0/summary.json") for f in range(5)]
    hard_base = [base_map(f"agn_neuH_f{f}_s0/summary.json") for f in range(5)]
    if any(v is not None for v in hard_base):
        mb = [v for v in main_base if v is not None]
        hb = [v for v in hard_base if v is not None]
        w("两套划分的类无关底座（可见类 mAP50，5 折）：")
        w()
        w(f"- 主划分 neu：{100 * np.mean(mb):.2f} ± {100 * np.std(mb, ddof=1):.2f}"
          f"（训练图 {sum(1 for _ in (ROOT / 'datasets/OV/neu_fold0/images/train').iterdir())} 张/折）")
        if hb:
            w(f"- 替代 neu_hard：{100 * np.mean(hb):.2f} ± {100 * np.std(hb, ddof=1):.2f}"
              f"（训练图 {sum(1 for _ in (ROOT / 'datasets/OV/neuH_fold0/images/train').iterdir())} 张/折）")
        w()
        w("注意：两套划分的可见类集合不同，底座可用的训练图像数也不同（见上），"
          "因此 **绝对精度不可与主表并列**，只能比较曲线形状与交叉点所在的量级。")
        B["base_map_neu"] = float(np.mean(mb))
        B["base_map_neuhard"] = float(np.mean(hb)) if hb else None
        w()

    (OUT / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (OUT / "summary.json").write_text(
        json.dumps({"A": A, "C": C, "B": B}, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n".join(lines))
    print(f"[DONE] {OUT / 'summary.md'}")


if __name__ == "__main__":
    main()
