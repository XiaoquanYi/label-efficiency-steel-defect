"""
把 runs/baselines/*.json 与本文方法的 ov_eval.json 汇总成一张可进论文的表。

    python baselines/summarize_baselines.py
    python baselines/summarize_baselines.py --ours runs/ov_neu_f0_s0/ov_eval.json

输出：
  * 终端表格（Markdown 可直接贴进稿子）
  * runs/baselines/table2_ov.md 与 table2_ov.csv

口径说明（写进表注）：
  所有 mAP 均为 **strict 全类平均**，某类零检出记 0。不要用 compute_map 的默认
  平均（会剔除空类），否则基线的 1/3 类有效会被平均成高分。
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BASE_DIR = ROOT / "runs" / "baselines"


def load_all():
    rows = []
    for p in sorted(BASE_DIR.glob("*.json")):
        try:
            d = json.loads(p.read_text(encoding="utf-8"))
        except Exception:  # noqa: BLE001
            continue
        if "baseline" not in d:
            continue
        rows.append({
            "method": f"{d['baseline']} [{d.get('prompt_style','-')}]",
            "split": d.get("split", "-"),
            "mAP50": d.get("mAP50"),
            "mAP50_95": d.get("mAP50_95"),
            "ap_per_class": d.get("ap50_per_class"),
            "n_classes_with_ap": d.get("n_classes_with_ap"),
            "n_boxes": d.get("n_boxes_pred"),
            "sec_per_image": d.get("sec_per_image"),
            "src": p.name,
        })
    return rows


def load_ours(path):
    if not path or not Path(path).exists():
        return None
    d = json.loads(Path(path).read_text(encoding="utf-8"))
    zs = d.get("zero_shot_student", {})
    cs = d.get("closed_set", {})
    return {
        "method": "Ours (VL-Distill)",
        "split": "test_unseen + test_vis",
        "mAP50": None,                       # 未见类不做检测 mAP，只做 zero-shot
        "mAP50_95": None,
        "zero_shot_top1": zs.get("top1"),
        "zero_shot_f1": zs.get("macro_f1"),
        "retrieval_mAP": zs.get("retrieval_mAP"),
        "auroc": zs.get("auroc"),
        "closed_mAP50": cs.get("mAP50_strict", cs.get("mAP50")),
        "src": Path(path).name,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ours", default="runs/smoke_real/ov_eval.json")
    ap.add_argument("--out", default="runs/baselines/table2_ov")
    a = ap.parse_args()

    rows = [r for r in load_all() if r["split"] == "test_unseen"]
    rows.sort(key=lambda r: (r["mAP50"] if r["mAP50"] is not None else -1), reverse=True)

    md = ["# Table 2 (开放词汇部分，NEU-DET fold0, test_unseen)", "",
          "| 方法 | prompt | mAP50 (strict) | mAP50-95 | 有效类 | 预测框 | AP50 逐类 |",
          "|---|---|---:|---:|---:|---:|---|"]
    for r in rows:
        ap_str = ", ".join(f"{v:.3f}" for v in (r["ap_per_class"] or []))
        md.append(f"| {r['method'].split(' [')[0]} | {r['method'].split('[')[-1].rstrip(']')} | "
                  f"{r['mAP50']:.4f} | {r['mAP50_95']:.4f} | "
                  f"{r['n_classes_with_ap']}/3 | {r['n_boxes']} | {ap_str} |")

    ours = load_ours(a.ours)
    if ours:
        md += ["", "## 本文方法（student，GT 框 oracle 定位）", "",
               "| 指标 | 数值 |", "|---|---:|",
               f"| Zero-shot Top-1 | {ours['zero_shot_top1']} |",
               f"| Macro-F1 | {ours['zero_shot_f1']} |",
               f"| Retrieval mAP | {ours['retrieval_mAP']} |",
               f"| Open-Set AUROC | {ours['auroc']} |",
               f"| 已知类 mAP50 (strict) | {ours['closed_mAP50']} |"]

    text = "\n".join(md) + "\n"
    out_md = Path(a.out).with_suffix(".md")
    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text(text, encoding="utf-8")
    print(text)

    out_csv = Path(a.out).with_suffix(".csv")
    with open(out_csv, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()) if rows else ["method"])
        w.writeheader()
        for r in rows:
            w.writerow(r)
    print(f"[DONE] {out_md}\n[DONE] {out_csv}")


if __name__ == "__main__":
    main()
