"""GC10-DET 5 折交叉验证统计汇总（对应 NEU 上的 tools/cv_stats.py）。

口径与 NEU 主线一致：
  * 主口径 = final-epoch（metrics_last.json）
  * 敏感性口径 = best-on-val（metrics.json，若存在）
  * 配对 t 检验：每折与同折 baseline 配对
  * bootstrap：对 5 个折内差值做 10000 次重采样，估 Δ 的 95% CI
  * 逐类 AP50：同时给出 10 类均值与"剔除极小样本类"的 9 类均值

用法：
    python -m tools.cv_stats_gc10                     # 主口径
    python -m tools.cv_stats_gc10 --protocol best     # 敏感性口径
    python -m tools.cv_stats_gc10 --dataset neu       # 若想复用同一脚本看 NEU
输出：runs/gc10_cv_stats_<protocol>.json + 屏幕表格
"""
from __future__ import annotations

import argparse
import itertools
import json
import math
from pathlib import Path

import numpy as np
import yaml
from scipy import stats as sps

TAGS = ["base", "d1", "d3", "d1d3"]
# 类内框数 < 100 的极小样本类（GC10-DET），不参与"9 类均值"，但保留在 10 类均值里
RARE_CLASSES = {"rolled_pit"}
BOOT_N = 10000
BOOT_SEED = 0


def load_names(cfg_path: Path) -> list[str]:
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    return list(cfg["data"]["names"])


def collect(root: Path, prefix: str, protocol: str, folds: list[int]) -> dict[str, dict[int, dict]]:
    """返回 {tag: {fold: metrics}}，缺文件则该折缺失。"""
    fname = "metrics_last.json" if protocol == "last" else "metrics.json"
    out: dict[str, dict[int, dict]] = {t: {} for t in TAGS}
    for tag, k in itertools.product(TAGS, folds):
        p = root / f"{prefix}f{k}_{tag}" / "report" / fname
        if not p.exists():
            alt = root / f"{prefix}f{k}_{tag}" / "report" / (
                "metrics.json" if fname == "metrics_last.json" else "metrics_last.json"
            )
            if alt.exists():
                print(f"  [warn] {p.name} 缺失，回退到 {alt.name}  ({p.parent.parent.name})")
                p = alt
            else:
                print(f"  [miss] {p.parent.parent.name}: 无报告，跳过")
                continue
        out[tag][k] = json.loads(p.read_text(encoding="utf-8"))
    return out


def boot_ci(deltas: np.ndarray, n: int = BOOT_N, seed: int = BOOT_SEED) -> tuple[float, float, float]:
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(deltas), size=(n, len(deltas)))
    means = deltas[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    p = float((means <= 0).mean())
    p = 2 * min(p, 1 - p)  # 双侧
    return float(lo), float(hi), float(p)


def paired_t(a: np.ndarray, b: np.ndarray) -> tuple[float, float, float]:
    """a vs b 配对（同折）。返回 (diff_pct, t, p)。"""
    if len(a) < 2:
        return float("nan"), float("nan"), float("nan")
    t, p = sps.ttest_rel(a, b)
    return float((a.mean() - b.mean()) * 100), float(t), float(p)


def fmt_p(p: float) -> str:
    return "nan" if math.isnan(p) else f"{p:.4f}"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="runs")
    ap.add_argument("--prefix", default="gc10_cv_")
    ap.add_argument("--config", default="configs/gc10_base.yaml")
    ap.add_argument("--protocol", choices=["last", "best"], default="last")
    ap.add_argument("--folds", default=None, help="逗号分隔，默认取所有存在 base 报告的折")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    root = Path(args.root)
    names = load_names(Path(args.config))
    nc = len(names)

    if args.folds:
        folds = [int(x) for x in args.folds.split(",")]
    else:
        folds = []
        k = 0
        while True:
            if any((root / f"{args.prefix}f{k}_{t}" / "report" /
                    ("metrics_last.json" if args.protocol == "last" else "metrics.json")).exists()
                   for t in TAGS):
                folds.append(k)
                k += 1
            else:
                break
    print(f"[i] protocol={args.protocol}  folds={folds}  nc={nc}")

    data = collect(root, args.prefix, args.protocol, folds)
    for t in TAGS:
        print(f"    {t:5s}: {sorted(data[t])}")

    common = sorted(set.intersection(*[set(data[t]) for t in TAGS]))
    print(f"[i] 四配置齐全的折: {common}\n")
    if not common:
        raise SystemExit("没有任何一折四配置齐全，无法统计。")

    # ---------- 1. 总体 mAP50 ----------
    print("=" * 78)
    print(f"表 1  总体 test mAP50（{args.protocol} 口径，{len(common)} 折）")
    print("=" * 78)
    per_tag = {t: np.array([data[t][k]["test"]["mAP50"] for k in common]) for t in TAGS}
    base = per_tag["base"]
    rows = {}
    for t in TAGS:
        v = per_tag[t]
        d = (v - base) * 100
        tstat, pval = (float("nan"), float("nan")) if t == "base" else sps.ttest_rel(v, base)
        lo, hi, pb = (0.0, 0.0, float("nan")) if t == "base" else boot_ci(d)
        wins = int((d > 0).sum())
        rows[t] = dict(
            mean=float(v.mean()), std=float(v.std(ddof=1)) if len(v) > 1 else 0.0,
            delta_pct=float(d.mean()), delta_std=float(d.std(ddof=1)) if len(d) > 1 else 0.0,
            t=float(tstat), p=float(pval), ci95=[lo, hi], p_boot=pb,
            folds_win=f"{wins}/{len(common)}", per_fold=[round(float(x), 4) for x in v],
        )
        print(f"{t:6s} {v.mean():.4f} ± {rows[t]['std']:.4f}   Δ={d.mean():+.2f} pt   "
              f"t={fmt_p(tstat):>7s} p={fmt_p(pval):>7s}  CI95=[{lo:+.2f},{hi:+.2f}]  "
              f"bootstrap p={fmt_p(pb)}  胜 {wins}/{len(common)}")

    # ---------- 2. 逐折明细 ----------
    print("\n" + "=" * 78)
    print("表 2  逐折 test mAP50")
    print("=" * 78)
    print("fold  " + "  ".join(f"{t:>8s}" for t in TAGS))
    for k in common:
        print(f"f{k:<4d}" + "  ".join(f"{data[t][k]['test']['mAP50']:8.4f}" for t in TAGS))

    # ---------- 3. 逐类 AP50 ----------
    print("\n" + "=" * 78)
    print("表 3  逐类 test AP50（各折均值）与相对 baseline 的变化（pt）")
    print("=" * 78)
    print(f"{'class':<15s}{'base':>8s}{'d1':>8s}{'d3':>8s}{'d1d3':>8s}"
          f"{'Δd1':>8s}{'Δd3':>8s}{'Δd1d3':>8s}")
    per_class = {}
    for ci, cname in enumerate(names):
        vals = {t: np.array([data[t][k]["test"]["ap50_per_class"][ci] for k in common]) for t in TAGS}
        m = {t: float(vals[t].mean()) for t in TAGS}
        dd = {t: (m[t] - m["base"]) * 100 for t in ("d1", "d3", "d1d3")}
        per_class[cname] = dict(base=m["base"], d1=m["d1"], d3=m["d3"], d1d3=m["d1d3"],
                                delta={k: v for k, v in dd.items()})
        flag = "  <-rare" if cname in RARE_CLASSES else ""
        print(f"{cname:<15s}{m['base']:8.4f}{m['d1']:8.4f}{m['d3']:8.4f}{m['d1d3']:8.4f}"
              f"{dd['d1']:+8.1f}{dd['d3']:+8.1f}{dd['d1d3']:+8.1f}{flag}")

    keep = [c for c in names if c not in RARE_CLASSES]
    excl = {t: float(np.mean([per_class[c][t] for c in keep])) for t in TAGS}
    print(f"\n{'ALL(10)':<15s}" + "".join(f"{per_tag[t].mean():8.4f}" for t in TAGS))
    print(f"{'ALL(9)':<15s}" + "".join(f"{excl[t]:8.4f}" for t in TAGS)
          + f"   Δd3={100*(excl['d3']-excl['base']):+.2f}  Δd1={100*(excl['d1']-excl['base']):+.2f}")

    # ---------- 4. 汇总写盘 ----------
    out = Path(args.out) if args.out else root / f"gc10_cv_stats_{args.protocol}.json"
    payload = dict(
        protocol=args.protocol, folds=common, tags=TAGS, classes=names,
        rare_classes=sorted(RARE_CLASSES),
        overall={t: rows[t] for t in TAGS},
        per_fold={t: {f"f{k}": round(float(data[t][k]["test"]["mAP50"]), 6) for k in common} for t in TAGS},
        per_class=per_class,
        mean_excluding_rare=excl,
        pairwise={f"{a}_vs_base": dict(
            delta_pct=paired_t(per_tag[a], base)[0], t=paired_t(per_tag[a], base)[1],
            p=paired_t(per_tag[a], base)[2]) for a in ("d1", "d3", "d1d3")},
    )
    out.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n[ok] 写出 {out}")


if __name__ == "__main__":
    main()
