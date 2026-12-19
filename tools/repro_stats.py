"""统计 k=10 少样本微调的 run-to-run 分布。

主表的 "std" 来自同一次调用内的 3 次重复，样本太少且未固定随机种子。
这里用 10 次独立调用（每次 repeats=1）量化真实波动，对比主表报告值。
"""
import json
import statistics as st
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
vals = []
for p in sorted((ROOT / "runs" / "repro").glob("k10_r*.json")):
    d = json.loads(p.read_text(encoding="utf-8"))
    vals.append(d["results"]["10shot"]["mAP50"])

vals.sort()
n = len(vals)
mean = st.mean(vals)
sd = st.stdev(vals) if n > 1 else 0.0
qs = st.quantiles(vals, n=4) if n >= 4 else [vals[0], mean, vals[-1]]
cv = sd / mean

print(f"n={n}")
print("逐次：" + ", ".join(f"{v:.4f}" for v in vals))
print(f"mean={mean:.4f}  sd={sd:.4f}  cv={cv*100:.1f}%")
print(f"min={vals[0]:.4f}  q1={qs[0]:.4f}  median={qs[1]:.4f}  q3={qs[2]:.4f}  max={vals[-1]:.4f}")
print(f"极差={vals[-1]-vals[0]:.4f}")
print()
print("对照主表（fold0, k=10, iters=750, 3 次重复）: mean 0.11376, std 0.0042")
print(f"本次 10 次的均值比主表高 {mean - 0.11376:+.4f}，sd 是主表报告的 {sd/0.0042:.1f} 倍")

out = {"n": n, "values": vals, "mean": round(mean, 5), "sd": round(sd, 5),
       "min": round(vals[0], 5), "max": round(vals[-1], 5),
       "q1": round(qs[0], 5), "median": round(qs[1], 5), "q3": round(qs[2], 5),
       "cv": round(cv, 4),
       "main_table_mean": 0.11376, "main_table_std": 0.0042}
p = ROOT / "runs" / "repro_k10_dist.json"
p.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
print(f"[DONE] {p}")
