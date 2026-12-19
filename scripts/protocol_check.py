"""
开放词汇协议的可分性诊断 + 划分方案枚举。

为什么需要这个脚本：未见类之间如果文本原型高度相似（例如 pitted_surface /
inclusion / crazing 三者相似度 0.85+），教师自己都分不开，zero-shot 指标必然很低。
这不是方法的问题，而是"协议本身不可分"。审稿人会直接质疑实验设定。

脚本做三件事：
  1. 打印全类相似度矩阵（full vs name 两种 prompt 风格），验证提示校准是否拉开距离；
  2. 枚举所有 K/|C|-K 划分，计算
       sep_unseen  未见类两两平均相似度（越低越好，代表开放词汇任务可解）
       sep_cross   未见类与可见类的最大相似度均值（越低越好，代表开放集判别清晰）
  3. 给出推荐划分（sep_unseen 与 sep_cross 的帕累托前沿），并和当前配置对比。

    python scripts/protocol_check.py --profile neu
    python scripts/protocol_check.py --profile gc10
"""
from __future__ import annotations

import argparse
import itertools
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from data.ov_split import PROFILES  # noqa: E402
from teacher_model.prompt_template import build_class_prompts  # noqa: E402
from teacher_model.siglip_teacher import VLTeacher  # noqa: E402


def sim_matrix(teacher, classes, style):
    prompts = build_class_prompts(classes, style=style)
    proto = teacher.class_prototypes(classes, prompts)
    return (proto @ proto.t()).float().cpu(), proto


def partition_scores(sim, idx_unseen):
    idx_vis = [i for i in range(sim.shape[0]) if i not in idx_unseen]
    u = torch.tensor(idx_unseen)
    v = torch.tensor(idx_vis)
    su = sim[u][:, u]
    m = ~torch.eye(len(idx_unseen), dtype=torch.bool)
    sep_unseen = float(su[m].mean())
    sep_cross = float(sim[u][:, v].max(dim=1).values.mean())
    return sep_unseen, sep_cross


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--profile", default="neu", choices=list(PROFILES))
    ap.add_argument("--model", default="openclip_vitb16")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--k", type=int, default=None, help="未见类数量，默认取当前配置")
    a = ap.parse_args()

    prof = PROFILES[a.profile]
    classes, cur_vis, cur_uns = prof["classes"], prof["visible"], prof["unseen"]
    k = a.k if a.k is not None else len(cur_uns)

    t = VLTeacher(name=a.model, device=a.device, backend="auto")

    for style in ("full", "name"):
        sim, _ = sim_matrix(t, classes, style)
        print(f"\n===== prompt_style={style} =====")
        print("            " + " ".join(f"{c[:9]:>9}" for c in classes))
        for i, c in enumerate(classes):
            print(f"{c[:11]:<12}" + " ".join(f"{sim[i, j]:+9.3f}" for j in range(len(classes))))
        off = float(sim[~torch.eye(len(classes), dtype=torch.bool)].mean())
        print(f"非对角平均相似度 = {off:+.4f}")

    sim, _ = sim_matrix(t, classes, "full")
    cur_idx = [classes.index(c) for c in cur_uns]
    s_u, s_c = partition_scores(sim, cur_idx)
    print(f"\n当前协议未见集 {cur_uns}")
    print(f"  未见内部平均相似度 = {s_u:+.4f}   未见-可见最大相似度均值 = {s_c:+.4f}")

    # 枚举划分（固定第一个类在可见侧，去掉互补重复）
    rows = []
    for combo in itertools.combinations(range(len(classes)), k):
        if 0 in combo:
            continue
        su, sc = partition_scores(sim, list(combo))
        rows.append({"unseen": [classes[i] for i in combo],
                     "visible": [classes[i] for i in range(len(classes)) if i not in combo],
                     "sep_unseen": round(su, 4), "sep_cross": round(sc, 4),
                     "score": round(su + sc, 4)})
    rows.sort(key=lambda r: r["score"])
    print(f"\n===== {len(rows)} 种 {len(classes)-k}/{k} 划分，按 sep_unseen+sep_cross 升序 =====")
    print(f"{'sep_u':>7} {'sep_c':>7} {'sum':>7}  未见类")
    for r in rows[:10]:
        flag = " ← 当前" if r["unseen"] == cur_uns else ""
        print(f"{r['sep_unseen']:+7.3f} {r['sep_cross']:+7.3f} {r['score']:+7.3f}  "
              f"{', '.join(r['unseen'])}{flag}")

    print("\n选择建议：")
    print("  * sep_unseen 决定零样本可解性上限，sep_cross 决定开放集判别难度；")
    print("  * 不要直接取 sum 最小的划分（会被质疑挑容易的类）。建议选"
          "「sep_unseen 中等偏低、且包含至少一个形态描述清晰的类」，")
    print("    并在论文里说明划分依据是类间形态可分性统计，而非实验结果调参。")
    out = Path("runs/protocol_check") / f"{a.profile}_partitions.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"classes": classes, "current_unseen": cur_uns,
                               "rows": rows}, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n[DONE] 全部分划结果：{out}")


if __name__ == "__main__":
    main()
