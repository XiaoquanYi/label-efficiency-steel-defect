# -*- coding: utf-8 -*-
"""加密采样后的标注效率曲线与交叉点（NEU-DET 未见类，k = 5/10/12/14/16/18/20/50）。

产出：
  runs/dense/summary.md   人读汇总
  runs/dense/summary.json 机器读

三点口径说明
  1. 每个 (k, fold) 格是 10 个种子的均值（k = 50 为 5 个种子，沿用主实验）。
  2. 交叉点按折分别求：该折的迁移曲线与"该折的最强零样本基线"相交的 k，
     相邻两点之间线性插值。于是交叉点本身有 5 个折值，可给均值与折间 sd，
     而不是一个不带不确定度的插值数。
  3. 基线取 YOLO-World v2-s 类名提示（五折均值最强，18.89）；逐折基线值
     取自 runs/baselines 下同折的结果文件。
"""
from __future__ import annotations

import glob
import json
from pathlib import Path

import numpy as np

PROJ = Path(__file__).resolve().parents[1]
DENSE_KS = [12, 14, 16, 18]
MAIN_KS = [5, 10, 20, 50]
OUT = PROJ / "runs" / "dense"


def ft_mean(fold: int, k: int) -> float | None:
    p = PROJ / "runs" / "rebuild" / f"neu_f{fold}_ft_k{k}.json"
    if not p.exists():
        return None
    return json.load(open(p, encoding="utf-8"))["results"][f"{k}shot"]["mAP50"] * 100


def dense_mean(fold: int, k: int) -> float | None:
    p = OUT / f"dense_f{fold}_k{k}.json"
    if not p.exists():
        return None
    return json.load(open(p, encoding="utf-8"))["results"][f"{k}shot"]["mAP50"] * 100


def baseline_per_fold() -> dict[int, float]:
    """YW v2-s 类名提示，逐折 strict mAP50（%）。fold0 的单折结果在默认路径下。"""
    out = {}
    p0 = PROJ / "runs" / "baselines" / "yolo_world_test_unseen_name.json"
    if p0.exists():
        out[0] = json.load(open(p0, encoding="utf-8"))["mAP50"] * 100
    for f in range(5):
        p = PROJ / "runs" / "baselines" / "5fold" / f"yw_name_f{f}.json"
        if p.exists():
            out[f] = json.load(open(p, encoding="utf-8"))["mAP50"] * 100
    return out


def crossing(ks: list[int], vals: list[float], level: float) -> float | None:
    """vals 与水平线 level 的交点（相邻两点线性插值）。"""
    for i in range(len(ks) - 1):
        a, b = vals[i], vals[i + 1]
        if (a - level) * (b - level) <= 0 and a != b:
            return ks[i] + (level - a) / (b - a) * (ks[i + 1] - ks[i])
    return None


def main():
    base = baseline_per_fold()
    if not base:
        print("[缺] 找不到零样本基线结果")
        return
    best = float(np.mean(list(base.values())))

    # 曲线：每折每 k
    curve: dict[int, dict[int, float | None]] = {}
    for k in MAIN_KS:
        curve[k] = {f: ft_mean(f, k) for f in range(5)}
    for k in DENSE_KS:
        curve[k] = {f: dense_mean(f, k) for f in range(5)}
    ks = [k for k in sorted(curve) if all(curve[k][f] is not None for f in range(5))]

    lines = []
    lines.append("# 加密采样后的标注效率曲线与交叉点\n")
    lines.append(f"最强零样本基线（五折均值）：{best:.2f} mAP50\n")
    lines.append("| k | " + " | ".join(f"fold{f}" for f in range(5)) + " | 均值 ± 折间sd |")
    lines.append("|---|" + "---|" * 5 + "---|")
    fold_means = {}
    for k in ks:
        vals = [curve[k][f] for f in range(5)]
        arr = np.array(vals)
        fold_means[k] = arr
        lines.append(f"| {k} | " + " | ".join(f"{v:.2f}" for v in vals) +
                     f" | **{arr.mean():.2f} ± {arr.std(ddof=1):.2f}** |")
    lines.append("")

    # 交叉点：逐折
    per_fold = {}
    for f in range(5):
        vals = [curve[k][f] for k in ks]
        per_fold[f] = crossing(ks, vals, base[f])
    ok = {f: v for f, v in per_fold.items() if v is not None}
    lines.append("## 交叉点（逐折，与该折最强基线相交处，单位：张/类）\n")
    lines.append("| fold | 该折基线 | 交叉点 k* |")
    lines.append("|---|---|---|")
    for f in range(5):
        lines.append(f"| {f} | {base[f]:.2f} | "
                     + (f"{per_fold[f]:.2f}" if per_fold[f] is not None else "区间内未相交") + "|")
    if len(ok) == 5:
        arr = np.array(list(ok.values()))
        rng = np.random.default_rng(0)
        boot = np.array([rng.choice(arr, size=5, replace=True).mean() for _ in range(20000)])
        lo, hi = np.percentile(boot, [2.5, 97.5])
        lines.append("")
        lines.append(f"五折交叉点 **{arr.mean():.2f} ± {arr.std(ddof=1):.2f}** 张/类，"
                     f"bootstrap 95% 区间 [{lo:.2f}, {hi:.2f}]")
        lines.append("")
        lines.append(f"论文现用值 17.03（10 与 20 之间线性插值、用五折均值曲线与 18.89 求得）。"
                     f"加密后按折求得的均值 {'与之接近' if abs(arr.mean() - 17.03) < 1.5 else '与之有偏差，需改稿'}。")
    else:
        arr = None
        lines.append("")
        lines.append("[注意] 有折在给定 k 区间内未与基线相交，需扩大 k 范围或检查该折曲线。")

    # 单调性检查
    means = [fold_means[k].mean() for k in ks]
    mono = all(b > a for a, b in zip(means, means[1:]))
    lines.append("")
    lines.append(f"五折均值随 k 单调递增：{'是' if mono else '**否**'}")
    lines.append(f"均值序列：{', '.join(f'{k}:{m:.2f}' for k, m in zip(ks, means))}")

    (OUT / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    json.dump({
        "ks": ks,
        "curve_mean": {str(k): float(fold_means[k].mean()) for k in ks},
        "curve_sd": {str(k): float(fold_means[k].std(ddof=1)) for k in ks},
        "per_fold_curve": {str(k): {str(f): curve[k][f] for f in range(5)} for k in ks},
        "baseline_per_fold": {str(f): base[f] for f in base},
        "baseline_mean": best,
        "crossover_per_fold": {str(f): per_fold[f] for f in per_fold},
        "crossover_mean": float(np.mean(list(ok.values()))) if ok else None,
        "crossover_sd": float(np.std(list(ok.values()), ddof=1)) if len(ok) > 1 else None,
        "monotone": bool(mono),
    }, open(OUT / "summary.json", "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print("\n".join(lines))
    print("\nsaved", OUT / "summary.md")


if __name__ == "__main__":
    main()
