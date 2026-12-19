"""汇总 fold0 三种子网格结果"""
import json
from pathlib import Path

root = Path(__file__).resolve().parents[1] / "runs" / "seed"
rows = {}
for f in sorted(root.glob("*.json")):
    d = json.loads(f.read_text(encoding="utf-8"))
    grp = "ft" if f.stem.startswith("ft") else "scr"
    k = int(f.stem.split("k")[-1])
    key = list(d["results"].keys())[0]
    r = d["results"][key]
    rows.setdefault(k, {})[grp] = r

print(f"{'k':>3} {'迁移':>18} {'从零':>18} {'倍数':>7}")
for k in sorted(rows):
    ft, scr = rows[k]["ft"], rows[k]["scr"]
    ratio = ft["mAP50"] / scr["mAP50"] if scr["mAP50"] > 0 else float("inf")
    print(f"{k:>3} {ft['mAP50']:.4f}±{ft['std']:.4f}      "
          f"{scr['mAP50']:.4f}±{scr['std']:.4f}      {ratio:.2f}×")

print("\n逐类 AP50（迁移组）")
for k in sorted(rows):
    ap = rows[k]["ft"]["ap50"]
    print(f"  k={k:>2}: " + " / ".join(f"{v:.3f}" for v in ap))
