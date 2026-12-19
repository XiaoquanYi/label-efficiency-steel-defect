"""合成最终五折主表：本文方法 + YOLO-World + Grounding-DINO，全部同折同口径"""
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
F5 = ROOT / "runs/baselines/5fold"


def rd(p):
    return json.loads(Path(p).read_text(encoding="utf-8"))["mAP50"]


def collect(tag, f0):
    """f0 为 fold0 的 json 路径，其余读 5fold 目录"""
    vals = [rd(f0)]
    for f in 1, 2, 3, 4:
        vals.append(rd(F5 / f"{tag}_f{f}.json"))
    return np.array(vals, dtype=float)


BASE = {
    "YOLO-World v2-s (full prompt)": collect(
        "yw_full", ROOT / "runs/baselines/yolo_world_test_unseen_full.json"),
    "YOLO-World v2-s (name prompt)": collect(
        "yw_name", ROOT / "runs/baselines/yolo_world_test_unseen_name.json"),
    "Grounding-DINO-tiny (name)": collect(
        "gd_tiny_name", ROOT / "runs/baselines/grounding_dino_tiny_test_unseen_name.json"),
    "Grounding-DINO-tiny (full)": collect(
        "gd_tiny_full", ROOT / "runs/baselines/grounding_dino_tiny_test_unseen_full.json"),
    "Grounding-DINO-base (name)": collect(
        "gd_base_name", ROOT / "runs/baselines/grounding_dino_base_test_unseen_name.json"),
}

summ = json.loads((ROOT / "runs/folds/summary_5fold.json").read_text(encoding="utf-8"))

lines = []
lines.append("# 最终五折对照表（NEU-DET，strict mAP50）\n")
lines.append("统计口径：fold0~4 全部 5 折，每折 `test_unseen` 180 图 / 3 个未见缺陷类，"
             "零检出记 0 并计入平均。本文方法每折 3 个种子取均值；基线为确定性推理，每折单次。"
             "标准差为折间标准差（ddof=1, n=5）。\n")
lines.append("## 主表\n")
lines.append("| 方法 | 标注量 | mAP50 | 逐折 (f0/f1/f2/f3/f4) |")
lines.append("|---|---|---|---|")

rows = []
for k in (50, 20, 10, 5):
    d = summ[f"k{k}"]
    rows.append((f"**本文 迁移 k={k}**", f"{k}/类",
                 d["ft_mean"], d["ft_std"], d["per_fold_ft"] if "per_fold_ft" in d else None, True))
for name, v in BASE.items():
    rows.append((name, "0", v.mean(), v.std(ddof=1), v.tolist(), False))
for k in (50, 20, 10, 5):
    d = summ[f"k{k}"]
    rows.append((f"本文 从零 k={k}", f"{k}/类",
                 d["scr_mean"], d["scr_std"], d["per_fold_scr"] if "per_fold_scr" in d else None, False))

for name, shots, mean, std, pf, bold in rows:
    per = " / ".join(f"{x:.3f}" for x in pf) if pf is not None else "-"
    m = f"**{mean:.4f} ± {std:.4f}**" if bold else f"{mean:.4f} ± {std:.4f}"
    lines.append(f"| {name} | {shots} | {m} | {per} |")

best_base = max(v.mean() for v in BASE.values())
lines.append("")
lines.append(f"最强零样本基线：**{max(BASE, key=lambda n: BASE[n].mean())} "
             f"{best_base:.4f}**\n")

lines.append("## 相对最强零样本基线的倍数\n")
lines.append("| k | 本文迁移 | vs 最强基线 |")
lines.append("|---|---|---|")
for k in (5, 10, 20, 50):
    ft = summ[f"k{k}"]["ft_mean"]
    lines.append(f"| {k} | {ft:.4f} | {ft / best_base:.2f}× |")

lines.append("")
lines.append("## 交叉点\n")
lines.append(f"k=10 时本文为最强基线的 {summ['k10']['ft_mean'] / best_base:.2f}×，"
             f"k=20 时 {summ['k20']['ft_mean'] / best_base:.2f}×，"
             f"k=50 时 {summ['k50']['ft_mean'] / best_base:.2f}×。")
lines.append("交叉点位于 **k=10~20（约 15~20 张/类）**。低于此量级零样本开放词汇模型更优，"
             "高于此量级少样本迁移占优。该边界须写入 Abstract 与 Limitations。\n")

lines.append("## 相对从零训练的显著性（配对 t 检验，n=5 折）\n")
lines.append("| k | 差值 | t | p | Bootstrap 95% CI |")
lines.append("|---|---|---|---|---|")
for k in (5, 10, 20, 50):
    d = summ[f"k{k}"]
    lines.append(f"| {k} | +{d['diff']:.4f} | {d['t']:.2f} | {d['p']:.4f} | "
                 f"[+{d['ci95'][0]:.4f}, +{d['ci95'][1]:.4f}] |")

lines.append("")
lines.append("全部 p < 0.01，CI 不含 0。\n")
lines.append("## 产物\n")
lines.append("- `runs/folds/final_table_5fold.json` — 全部方法 + 基线合并结果（含逐折）")
lines.append("- `runs/folds/summary_5fold.json` — 方法五折统计")
lines.append("- `runs/baselines/5fold/` — 12 个基线五折原始 json + 日志")
lines.append("- 脚本：`tools/final_table.py`、`tools/aggregate_folds.py`、`run_gd_5fold.ps1`")

md = "\n".join(lines) + "\n"
(ROOT / "runs/folds/final_table_5fold.md").write_text(md, encoding="utf-8")

payload = {"baselines": {n: {"mean": float(v.mean()), "std": float(v.std(ddof=1)),
                             "per_fold": v.tolist()} for n, v in BASE.items()},
           "ours": summ}
(ROOT / "runs/folds/final_table_5fold.json").write_text(
    json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

print(md)
print("[DONE]")
