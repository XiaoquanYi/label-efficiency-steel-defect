"""
5 折交叉验证汇总：把 runs/cv_f<k>_<tag>/report/metrics.json 汇成论文表格与统计检验。

每个 fold 使用各自那 20% 的测试集（360 张，60/类），5 折合计覆盖全部 1800 张。
配对检验以 fold 为单位（n=5, df=4），t 临界值（双侧 α=0.05）= 2.776。

用法：
    python tools/cv_stats.py                     # 读 runs/cv_f*，写 runs/cv_stats.json + runs/cv_table.csv
    python tools/cv_stats.py --tags base,d1,d3,d1d3 --folds 0,1,2,3,4
"""
from __future__ import annotations

import argparse
import csv
import json
import statistics as st
from pathlib import Path

CLASSES = ["crazing", "inclusion", "patches", "pitted_surface", "rolled_in_scale", "scratches"]
TAGS = ["base", "d1", "d3", "d1d3"]
LABELS = {"base": "Baseline", "d1": "+D1", "d3": "+D3", "d1d3": "D1+D3"}


def load_runs(folds, tags, report_file="metrics.json"):
    out = {}
    for t in tags:
        for k in folds:
            p = Path(f"runs/cv_f{k}_{t}/report/{report_file}")
            if p.exists():
                out[(t, k)] = json.loads(p.read_text(encoding="utf-8"))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--folds", default="0,1,2,3,4")
    ap.add_argument("--tags", default="base,d1,d3,d1d3")
    ap.add_argument("--out-json", default="runs/cv_stats.json")
    ap.add_argument("--out-csv", default="runs/cv_table.csv")
    ap.add_argument("--report-file", default="metrics.json",
                    help="每个 run 的报告文件名，切换协议时用 metrics_last.json")
    a = ap.parse_args()

    folds = [int(x) for x in a.folds.split(",")]
    tags = [x.strip() for x in a.tags.split(",")]
    runs = load_runs(folds, tags, a.report_file)
    if not runs:
        print("没有任何 cv run 的报告")
        return

    try:
        from scipy import stats as sps
    except Exception:  # noqa: BLE001
        sps = None

    res = {"protocol": "5-fold CV over all 1800 images, clean eval (no test-time augmentation)",
           "weights": a.report_file.replace("metrics_", "").replace(".json", "") if "metrics_" in a.report_file else "best-on-val",
           "folds": folds, "per_fold": {}, "summary": {}, "paired_t": {}, "per_class_test": {}}

    for (t, k), m in sorted(runs.items()):
        res["per_fold"].setdefault(t, {})[f"f{k}"] = {
            "val": {kk: round(m["val"][kk], 4) for kk in ("mAP50", "mAP50-95", "precision", "recall")},
            "test": {kk: round(m["test"][kk], 4) for kk in ("mAP50", "mAP50-95", "precision", "recall")},
            "epoch": m.get("epoch"),
        }

    print(f"{'config':10s} {'n':>2s}  {'test mAP50':>18s}  {'test mAP50-95':>18s}  {'val mAP50':>18s}")
    for t in tags:
        if t not in res["per_fold"]:
            continue
        n = len(res["per_fold"][t])
        for split in ("val", "test"):
            for key in ("mAP50", "mAP50-95", "precision", "recall"):
                v = [d[split][key] for d in res["per_fold"][t].values()]
                res["summary"].setdefault(f"{split}_{key}", {})[t] = {
                    "mean": round(st.mean(v), 4),
                    "std": round(st.stdev(v), 4) if n > 1 else 0.0, "n": n}
        v = [d["val"]["mAP50"] for d in res["per_fold"][t].values()]
        res["summary"].setdefault("val_mAP50", {})[t] = {
            "mean": round(st.mean(v), 4), "std": round(st.stdev(v), 4) if n > 1 else 0.0, "n": n}
        s1 = res["summary"]["test_mAP50"][t]
        s2 = res["summary"]["test_mAP50-95"][t]
        s3 = res["summary"]["val_mAP50"][t]
        print(f"{LABELS.get(t, t):10s} {n:2d}  {s1['mean']:.4f} ± {s1['std']:.4f}  "
              f"{s2['mean']:.4f} ± {s2['std']:.4f}  {s3['mean']:.4f} ± {s3['std']:.4f}")

    # 配对检验（以 fold 为单位）
    if "base" in res["per_fold"] and sps is not None:
        print("\n配对检验（vs Baseline，以 fold 为单位）")
        for t in [x for x in tags if x != "base"]:
            if t not in res["per_fold"]:
                continue
            common = [f"f{k}" for k in folds
                      if f"f{k}" in res["per_fold"][t] and f"f{k}" in res["per_fold"]["base"]]
            for key in ("mAP50", "mAP50-95"):
                e = [res["per_fold"][t][f]["test"][key] for f in common]
                b = [res["per_fold"]["base"][f]["test"][key] for f in common]
                d = [x - y for x, y in zip(e, b)]
                tt = sps.ttest_rel(e, b)
                res["paired_t"][f"{t}_vs_base_test_{key}"] = {
                    "n": len(d), "delta": round(st.mean(d), 4),
                    "sd": round(st.stdev(d), 4) if len(d) > 1 else 0.0,
                    "t": round(float(tt.statistic), 3),
                    "p_two_sided": round(float(tt.pvalue), 4),
                    "p_one_sided": round(float(tt.pvalue) / 2, 4),
                    "dz": round(st.mean(d) / st.stdev(d), 2) if len(d) > 1 and st.stdev(d) else None,
                }
                r = res["paired_t"][f"{t}_vs_base_test_{key}"]
                print(f"  {LABELS.get(t, t):6s} {key:9s} Δ={r['delta']:+.4f}  t={r['t']:.2f}  "
                      f"p(2-sided)={r['p_two_sided']:.4f}  dz={r['dz']}  n={r['n']}")

    # 逐类 test AP50
    print("\n逐类 test AP50 (mean ± std over folds)")
    print(f"{'class':16s} " + " ".join(f"{LABELS.get(t, t):>18s}" for t in tags))
    for i, c in enumerate(CLASSES):
        row = {}
        for t in tags:
            if t not in res["per_fold"]:
                continue
            ap = [runs[(t, int(f[1:]))]["test"]["ap50_per_class"][i]
                  for f in res["per_fold"][t] if (t, int(f[1:])) in runs]
            row[t] = (st.mean(ap), st.stdev(ap) if len(ap) > 1 else 0.0)
            res["per_class_test"].setdefault(c, {})[t] = {"mean": round(st.mean(ap), 4),
                                                          "std": round(st.stdev(ap), 4) if len(ap) > 1 else 0.0}
        print(f"{c:16s} " + " ".join(f"{row[t][0]:.4f}±{row[t][1]:.4f}" if t in row else " " * 18
                                     for t in tags))

    Path(a.out_json).write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
    with open(a.out_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["config", "fold", "val_mAP50", "val_mAP50-95", "test_mAP50", "test_mAP50-95",
                    "test_P", "test_R", "epoch"])
        for t in tags:
            for fk, d in res["per_fold"].get(t, {}).items():
                w.writerow([LABELS.get(t, t), fk, d["val"]["mAP50"], d["val"]["mAP50-95"],
                            d["test"]["mAP50"], d["test"]["mAP50-95"],
                            d["test"]["precision"], d["test"]["recall"], d["epoch"]])
    print(f"\n写出 {a.out_json} / {a.out_csv}")


if __name__ == "__main__":
    main()
