"""合并 fold0~4 结果，出五折均值±标准差、配对 t 检验、Bootstrap 置信区间。

fold0 的结果在 runs/seed/（早期未记 per_seed），fold1~4 在 runs/folds/。
配对单位是「折」：每折取 3 种子均值，5 折构成 5 对样本。
"""
import json
import re
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
KS = [5, 10, 20, 50]


def load(path):
    d = json.loads(path.read_text(encoding="utf-8"))
    key = list(d["results"].keys())[0]
    return d["results"][key]


def collect():
    """返回 {(group, k): {fold: mean}}"""
    table = {}
    # fold0
    for grp, prefix in (("ft", "ft_k"), ("scr", "scr_k")):
        for f in (ROOT / "runs" / "seed").glob(f"{prefix}*.json"):
            k = int(re.search(r"k(\d+)", f.stem).group(1))
            table.setdefault((grp, k), {})[0] = load(f)["mAP50"]
    # fold1..4
    for grp, prefix in (("ft", "ft_f"), ("scr", "scr_f")):
        for f in (ROOT / "runs" / "folds").glob(f"{prefix}*.json"):
            m = re.match(rf"{prefix}(\d+)_k(\d+)", f.stem)
            fold, k = int(m.group(1)), int(m.group(2))
            table.setdefault((grp, k), {})[fold] = load(f)["mAP50"]
    return table


def paired_test(ft, scr):
    """ft/scr: 5 折均值数组。返回差值、t 检验 p、Bootstrap 95% CI。"""
    diff = ft - scr
    n = len(diff)
    md = diff.mean()
    sd = diff.std(ddof=1)
    t = md / (sd / np.sqrt(n)) if sd > 0 else float("inf")

    # 双侧 p（t 分布，df=n-1），不依赖 scipy
    try:
        from scipy import stats
        p = float(2 * stats.t.sf(abs(t), n - 1))
    except Exception:
        # 手算 t 分布尾概率（学生 t，较小自由度用数值积分）
        from math import gamma, pi, sqrt

        def t_sf(x, df):
            # 数值积分 ∫_x^inf
            xs = np.linspace(x, x + 200, 20000)
            c = gamma((df + 1) / 2) / (sqrt(df * pi) * gamma(df / 2))
            dens = c * (1 + xs**2 / df) ** (-(df + 1) / 2)
            return float(np.trapz(dens, xs))

        p = 2 * t_sf(abs(t), n - 1)

    rng = np.random.default_rng(0)
    boot = np.array([rng.choice(diff, size=n, replace=True).mean() for _ in range(10000)])
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return md, t, p, lo, hi


def main():
    table = collect()
    print("五折结果（每折 3 种子均值，n=5 折）\n")
    print(f"{'k':>3} | {'迁移 mean±std':>18} | {'从零 mean±std':>18} | {'差值':>7} | {'t':>6} | {'p':>7} | {'95% CI':>16}")
    print("-" * 100)

    rows = []
    for k in KS:
        ft = np.array([table[("ft", k)][f] for f in range(5)])
        scr = np.array([table[("scr", k)][f] for f in range(5)])
        md, t, p, lo, hi = paired_test(ft, scr)
        print(f"{k:>3} | {ft.mean():.4f}±{ft.std(ddof=1):.4f}    | "
              f"{scr.mean():.4f}±{scr.std(ddof=1):.4f}    | {md:+.4f} | {t:6.2f} | {p:7.4f} | "
              f"[{lo:+.4f}, {hi:+.4f}]")
        rows.append((k, ft, scr, md, t, p, lo, hi))

    print("\n逐折明细（迁移 / 从零）")
    for k, ft, scr, *_ in rows:
        print(f"  k={k:>2}: " + "  ".join(f"f{i}:{ft[i]:.3f}/{scr[i]:.3f}" for i in range(5)))

    out = ROOT / "runs" / "folds" / "summary_5fold.json"
    out.write_text(json.dumps({
        f"k{k}": {"ft_mean": float(ft.mean()), "ft_std": float(ft.std(ddof=1)),
                  "scr_mean": float(scr.mean()), "scr_std": float(scr.std(ddof=1)),
                  "diff": float(md), "t": float(t), "p": float(p),
                  "ci95": [float(lo), float(hi)],
                  "per_fold_ft": ft.tolist(), "per_fold_scr": scr.tolist()}
        for k, ft, scr, md, t, p, lo, hi in rows
    }, indent=2), encoding="utf-8")
    print(f"\n[DONE] {out}")


if __name__ == "__main__":
    main()
