"""汇总多种子实验结果，输出 mean ± std（论文 Table 3 用）。"""
import argparse
import json
import os
import statistics as st

CONFIGS = {"base": "Baseline YOLOv8s", "d1": "+ D1", "d3": "+ D3", "d1d3": "D1 + D3"}
METRICS = ["mAP50", "mAP50-95", "precision", "recall"]
CLASSES = ["crazing", "inclusion", "patches", "pitted_surface", "rolled_in_scale", "scratches"]


def load_runs(root):
    runs = {}
    for tag in CONFIGS:
        for name in sorted(os.listdir(root)):
            if not name.startswith(tag + "_s"):
                continue
            p = os.path.join(root, name, "report", "metrics.json")
            if not os.path.exists(p):
                continue
            with open(p, encoding="utf-8") as f:
                m = json.load(f)
            runs.setdefault(tag, []).append(m)
    return runs


def ms(vals):
    if not vals:
        return "—"
    if len(vals) == 1:
        return f"{vals[0]:.4f}"
    return f"{st.mean(vals):.4f} ± {st.stdev(vals):.4f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="runs")
    ap.add_argument("--out", default=None, help="导出 CSV 的路径")
    a = ap.parse_args()
    runs = load_runs(a.root)
    if not runs:
        print("没有找到 <tag>_s<seed> 形式的报告")
        return

    rows = []
    print("\n==== Table 3 (mean ± std, seeds: %d) ====" % max(len(v) for v in runs.values()))
    for tag, label in CONFIGS.items():
        rs = runs.get(tag, [])
        if not rs:
            continue
        cells = {"config": label, "n": len(rs)}
        for split in ("val", "test"):
            for k in METRICS:
                cells[f"{split}_{k}"] = ms([r[split][k] for r in rs if split in r])
        p = rs[0].get("params", {}).get("params_m")
        cells["params"] = p
        cells["gflops"] = rs[0].get("gflops")
        rows.append(cells)
        print(f"\n{label}  (n={len(rs)})   Params={p}M  GFLOPs={cells['gflops']}")
        for split in ("val", "test"):
            print(f"  {split:>4}: " + "  ".join(f"{k}={cells[f'{split}_{k}']}" for k in METRICS))

    print("\n==== Per-class AP50 (val) ====")
    header = f"{'class':16s}" + "".join(f"{CONFIGS[t]:>22s}" for t in CONFIGS if t in runs)
    print(header)
    for i, c in enumerate(CLASSES):
        line = f"{c:16s}"
        for t in CONFIGS:
            if t not in runs:
                continue
            line += f"{ms([r['val']['ap50_per_class'][i] for r in runs[t]]):>22s}"
        print(line)

    print("\n==== Per-class AP50 (test) ====")
    print(header)
    for i, c in enumerate(CLASSES):
        line = f"{c:16s}"
        for t in CONFIGS:
            if t not in runs:
                continue
            line += f"{ms([r['test']['ap50_per_class'][i] for r in runs[t]]):>22s}"
        print(line)

    if a.out:
        import csv
        keys = list(rows[0].keys())
        with open(a.out, "w", encoding="utf-8-sig", newline="") as f:
            w = csv.DictWriter(f, fieldnames=keys)
            w.writeheader()
            w.writerows(rows)
        print(f"\nCSV 已写入 {a.out}")


if __name__ == "__main__":
    main()
