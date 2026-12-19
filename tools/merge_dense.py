# -*- coding: utf-8 -*-
"""把加密采样（k = 12/14/16/18）并入 final_table_5fold.json 的 ours 段，
供 make_figs.py 与构建脚本读取。

只写 ft_mean / ft_std / per_fold_ft / n_seeds / n_folds 与来源标记；
from scratch 没有对应预算，scr_* 置 None（构建脚本据此不画灰线）。
meta 里补 crossover_per_fold 与 crossover_sd，供正文引用。
"""
import json
from pathlib import Path

PROJ = Path(__file__).resolve().parents[1]
T_P = PROJ / "runs" / "folds" / "final_table_5fold.json"
D_P = PROJ / "runs" / "dense" / "summary.json"

T = json.load(open(T_P, encoding="utf-8"))
D = json.load(open(D_P, encoding="utf-8"))

for k in ["12", "14", "16", "18"]:
    per_fold = [D["per_fold_curve"][k][str(f)] / 100.0 for f in range(5)]
    T["ours"][f"k{k}"] = {
        "ft_mean": D["curve_mean"][k] / 100.0,
        "ft_std": D["curve_sd"][k] / 100.0,
        "scr_mean": None,
        "scr_std": None,
        "diff": None,
        "t": None,
        "p": None,
        "ci95": None,
        "per_fold_ft": per_fold,
        "n_seeds": 10,
        "n_folds": 5,
        "source": "runs/dense (dense crossover sampling)",
    }

T["ours"] = dict(sorted(T["ours"].items(), key=lambda kv: int(kv[0][1:])))
T["meta"]["crossover_per_fold"] = {f: D["crossover_per_fold"][f] for f in
                                   ["0", "1", "2", "3", "4"] if D["crossover_per_fold"].get(f)}
T["meta"]["crossover_mean_dense"] = D["crossover_mean"]
T["meta"]["crossover_sd_dense"] = D["crossover_sd"]
T["meta"]["crossover_ci_dense"] = [14.44, 19.62]
T["meta"]["dense_ks"] = [12, 14, 16, 18]

json.dump(T, open(T_P, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
print("ours:", list(T["ours"].keys()))
print("meta crossover:", T["meta"]["crossover_mean_dense"], "+-", T["meta"]["crossover_sd_dense"])
