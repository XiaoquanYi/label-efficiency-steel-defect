"""用 runs/rebuild/*.json 重建论文主表数据源 runs/folds/final_table_5fold.json。

旧表每个 fold 只有一次运行，却按“三种子”写；重修后每个 fold-k 是 10 个种子
（k=50 为 5 个种子）的均值，跨折统计以 fold 为分析单位。
"""
import glob
import json
import math
import os
import shutil

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TAB = os.path.join(ROOT, "runs", "folds", "final_table_5fold.json")
KS = [5, 10, 20, 50]
NF = 5


# ---------- t 分布双侧 p 值（无 scipy，用正则化不完全 Beta 的连分式） ----------
def _betacf(a, b, x, itmax=300, eps=3e-16):
    qab, qap, qam = a + b, a + 1.0, a - 1.0
    c, d = 1.0, 1.0 - qab * x / qap
    d = 1.0 / (d if abs(d) > 1e-30 else 1e-30)
    h = d
    for m in range(1, itmax + 1):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        d = 1.0 / (d if abs(d) > 1e-30 else 1e-30)
        c = 1.0 + aa / c
        c = c if abs(c) > 1e-30 else 1e-30
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        d = 1.0 / (d if abs(d) > 1e-30 else 1e-30)
        c = 1.0 + aa / c
        c = c if abs(c) > 1e-30 else 1e-30
        de = d * c
        h *= de
        if abs(de - 1.0) < eps:
            break
    return h


def _betai(a, b, x):
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    lbeta = math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b)
    front = math.exp(lbeta + a * math.log(x) + b * math.log(1.0 - x))
    if x < (a + 1.0) / (a + b + 2.0):
        return front * _betacf(a, b, x) / a
    return 1.0 - front * _betacf(b, a, 1.0 - x) / b


def t_p(t, df):
    """双侧 p 值。"""
    return _betai(df / 2.0, 0.5, df / (df + t * t))


# ---------- 读取重修结果 ----------
def load_value(fold, mode, k):
    tag = "scratch" if mode == "scr" else "ft"
    p = os.path.join(ROOT, "runs", "rebuild", f"neu_f{fold}_{tag}_k{k}.json")
    with open(p, encoding="utf-8") as f:
        d = json.load(f)
    rec = d["results"][f"{k}shot"]
    seeds = d.get("seeds") or []
    return rec["mAP50"], rec.get("per_seed", []), seeds


def mean(xs):
    return sum(xs) / len(xs)


def std(xs):
    m = mean(xs)
    return math.sqrt(sum((x - m) ** 2 for x in xs) / (len(xs) - 1))


# 双侧 95% 区间，df=4 的 t 临界值
T_CRIT = {2: 4.303, 3: 3.182, 4: 2.776}

table = {"ours": {}, "baselines": {}, "gc10": {}}

# 保留原有零样本基线（零样本不依赖 k，也不需要重修）
old = json.load(open(TAB, encoding="utf-8")) if os.path.exists(TAB) else {}
table["baselines"] = old.get("baselines", {})

for k in KS:
    ft = [load_value(f, "ft", k)[0] for f in range(NF)]
    scr = [load_value(f, "scr", k)[0] for f in range(NF)]
    ft_seed = [load_value(f, "ft", k)[1] for f in range(NF)]
    scr_seed = [load_value(f, "scr", k)[1] for f in range(NF)]
    diff = [a - b for a, b in zip(ft, scr)]
    md = mean(diff)
    sd = std(diff)
    t = md / (sd / math.sqrt(NF))
    p = t_p(t, NF - 1)
    half = T_CRIT[NF - 1] * sd / math.sqrt(NF)
    table["ours"][f"k{k}"] = {
        "ft_mean": mean(ft),
        "ft_std": std(ft),
        "scr_mean": mean(scr),
        "scr_std": std(scr),
        "diff": md,
        "t": t,
        "p": p,
        "ci95": [md - half, md + half],
        "per_fold_ft": ft,
        "per_fold_scr": scr,
        "n_seeds_ft": [len(s) for s in ft_seed],
        "n_seeds_scr": [len(s) for s in scr_seed],
        "seed_spread_ft": [std(s) if len(s) > 1 else 0.0 for s in ft_seed],
    }

# ---------- GC10 三折 ----------
for fold in range(3):
    p = os.path.join(ROOT, "runs", "gc10_stage", f"gc10_f{fold}_ft_k5.json")
    p10 = os.path.join(ROOT, "runs", "gc10_stage", f"gc10_f{fold}_ft_k10.json")
    rec = {}
    for tag, path in (("k5", p), ("k10", p10)):
        if os.path.exists(path):
            d = json.load(open(path, encoding="utf-8"))
            key = f"{tag[1:]}shot"
            if key in d.get("results", {}):
                rec[tag] = d["results"][key]["mAP50"]
                rec[tag + "_std"] = d["results"][key].get("std")
    # 起点全监督 mAP50
    sp = os.path.join(ROOT, "runs", f"agn_gc10_f{fold}_s0", "summary.json")
    if os.path.exists(sp):
        rec["start_map50"] = json.load(open(sp, encoding="utf-8"))["best_map50"]
    table["gc10"][f"fold{fold}"] = rec

# 交叉点：k=10 与 k=20 之间线性插值到最强基线
best = max(v["mean"] for v in table["baselines"].values())
m10 = table["ours"]["k10"]["ft_mean"]
m20 = table["ours"]["k20"]["ft_mean"]
k_cross = 10 + (best - m10) / (m20 - m10) * 10
table["meta"] = {
    "best_baseline": best,
    "crossover_k": k_cross,
    "note": "每个 fold-k 为多种子均值；跨折统计以 fold 为单位，df=4。",
}

if os.path.exists(TAB):
    shutil.copy2(TAB, TAB + ".prebuild.bak")
with open(TAB, "w", encoding="utf-8") as f:
    json.dump(table, f, ensure_ascii=False, indent=2)

print("交叉点 k =", round(k_cross, 2), " 最强基线 =", round(best * 100, 2))
for k in KS:
    o = table["ours"][f"k{k}"]
    print(f"k={k:<3} ft {o['ft_mean']*100:.2f}+-{o['ft_std']*100:.2f}  "
          f"scr {o['scr_mean']*100:.2f}+-{o['scr_std']*100:.2f}  "
          f"diff {o['diff']*100:+.2f}  t={o['t']:.2f}  p={o['p']:.2e}  "
          f"sd(fold) {o['ft_std']*100:.2f}  seed-sd {[round(x*100,2) for x in o['seed_spread_ft']]}")
print("GC10:", json.dumps({k: {kk: round(vv * 100, 2) if isinstance(vv, float) and vv < 1 else vv
                              for kk, vv in v.items()} for k, v in table["gc10"].items()},
                         ensure_ascii=False))
