# -*- coding: utf-8 -*-
"""head-only 与全网络微调的 5 折配对比较（k = 10, NEU-DET 未见类）。

数据源：
  runs/headonly/head_f{f}_k10.json   本次头-only 对照（10 seeds/折）
  runs/rebuild/neu_f{f}_ft_k10.json  主实验全网络微调（10 seeds/折）

口径：
  每折先对 10 个种子取均值，得到 5 个折值，再在 5 折上做配对 t 检验与
  bootstrap 95% 区间——与论文第 4 章其余统计同口径（折内种子不独立，不进
  t 检验的分母）。
"""
from __future__ import annotations

import json
from math import gamma, pi, sqrt
from pathlib import Path

import numpy as np

PROJ = Path(__file__).resolve().parents[1]
K = 10


def load(path: Path) -> dict:
    d = json.load(open(path, encoding="utf-8"))
    r = d["results"][f"{K}shot"]
    return {"mean": r["mAP50"], "std": r["std"], "per_seed": r["per_seed"],
            "ap": r.get("ap50") or r.get("ap50_per_class"),
            "n_cls": r.get("n_cls_ap"), "wall": r.get("wall_sec")}


def t_sf(x: float, df: int) -> float:
    xs = np.linspace(x, x + 200, 20000)
    c = gamma((df + 1) / 2) / (sqrt(df * pi) * gamma(df / 2))
    trap = getattr(np, "trapezoid", None) or np.trapz
    return float(trap(c * (1 + xs ** 2 / df) ** (-(df + 1) / 2), xs))


def paired(diff: np.ndarray):
    n = len(diff)
    md = diff.mean()
    sd = diff.std(ddof=1)
    t = md / (sd / sqrt(n)) if sd > 0 else float("inf")
    p = 2 * t_sf(abs(t), n - 1)
    rng = np.random.default_rng(0)
    boot = np.array([rng.choice(diff, size=n, replace=True).mean() for _ in range(20000)])
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return md, sd, t, p, lo, hi


def main():
    head, full = {}, {}
    for f in range(5):
        p1 = PROJ / "runs" / "headonly" / f"head_f{f}_k{K}.json"
        p2 = PROJ / "runs" / "rebuild" / f"neu_f{f}_ft_k{K}.json"
        if not p1.exists():
            print(f"[缺] {p1}")
            return
        head[f] = load(p1)
        full[f] = load(p2)

    print(f"k = {K}，每折 10 种子\n")
    print(f"{'fold':>4} | {'head-only':>18} | {'full network':>18} | {'差值':>7}")
    print("-" * 62)
    for f in range(5):
        h, u = head[f], full[f]
        print(f"{f:>4} | {h['mean']*100:8.2f} ± {h['std']*100:4.2f}   | "
              f"{u['mean']*100:8.2f} ± {u['std']*100:4.2f}   | {(u['mean']-h['mean'])*100:+7.2f}")

    hh = np.array([head[f]["mean"] for f in range(5)]) * 100
    uu = np.array([full[f]["mean"] for f in range(5)]) * 100
    diff = uu - hh
    md, sd, t, p, lo, hi = paired(diff)

    print("-" * 62)
    print(f"head-only  5 折均值 {hh.mean():.2f} ± {hh.std(ddof=1):.2f}")
    print(f"full       5 折均值 {uu.mean():.2f} ± {uu.std(ddof=1):.2f}")
    print(f"差值 {md:+.2f}  sd {sd:.2f}  t({4}) = {t:.2f}  p = {p:.4f}  "
          f"95% CI [{lo:+.2f}, {hi:+.2f}]")
    print(f"逐折差值 {[round(float(x), 2) for x in diff]}")

    # 参考：逐种子配对（n=50），折内种子不独立，仅作稳健性提示，不进论文正文
    ds = []
    for f in range(5):
        for a, b in zip(head[f]["per_seed"], full[f]["per_seed"]):
            ds.append((b - a) * 100)
    ds = np.array(ds)
    md2, sd2, t2, p2, lo2, hi2 = paired(ds)
    print(f"[参考] 逐种子配对 n={len(ds)}: 差值 {md2:+.2f} ± {sd2:.2f}  t={t2:.2f}  p={p2:.2e}")

    out = PROJ / "runs" / "headonly" / "headonly_vs_full_k10.json"
    json.dump({
        "k": K, "protocol": "5 folds x 10 seeds, per-fold mean then paired t over folds",
        "head_only": {str(f): head[f]["mean"] for f in range(5)},
        "full_network": {str(f): full[f]["mean"] for f in range(5)},
        "head_mean": float(hh.mean()), "head_sd": float(hh.std(ddof=1)),
        "full_mean": float(uu.mean()), "full_sd": float(uu.std(ddof=1)),
        "diff": float(md), "t": float(t), "p": float(p), "ci": [float(lo), float(hi)],
        "per_seed_paired": {"n": int(len(ds)), "diff": float(md2), "p": float(p2)},
    }, open(out, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print("saved", out)


if __name__ == "__main__":
    main()
