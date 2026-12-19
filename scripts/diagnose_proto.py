"""诊断：为什么未见类 zero-shot 退化成常数预测。

打印三样东西：
  1. 每个类实际送去编码的 prompt 文本（全量，不省略）—— 检查是否为空/退化模板
  2. 每个文本原型的 L2 范数 —— 若某类范数显著偏大且相似度未归一化，就会"永远赢"
  3. 归一化后的两两余弦矩阵 —— 检查是否真的可分
分别对可见类和未见类各做一遍（zero-shot 退化发生在未见类，已知类 patches 全错也要查）。
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from teacher_model.prompt_template import build_class_prompts, dump_prompts  # noqa: E402
from teacher_model.siglip_teacher import VLTeacher  # noqa: E402


def show(tag, classes, prompts, teacher, cfg):
    print(f"\n{'='*70}\n[{tag}] classes={classes}\n{'='*70}")
    for c in classes:
        ps = prompts[c]
        print(f"\n--- {c}  (n_prompts={len(ps)}) ---")
        for i, p in enumerate(ps):
            flag = ""
            if not p.strip():
                flag = "  <<< 空"
            elif len(p) < 12:
                flag = "  <<< 过短"
            print(f"  [{i}] {p!r}{flag}")

    # 逐条 prompt 的嵌入范数（不归一化）与归一化后的相似度
    print(f"\n--- 逐条 prompt 嵌入范数 ---")
    for c in classes:
        ns = []
        for p in prompts[c]:
            e = teacher.encode_text([p])
            ns.append(float(e.norm(dim=-1).mean()))
        print(f"  {c:20s} norms={['%.3f' % n for n in ns]}")

    # 类原型
    proto = teacher.class_prototypes(classes, prompts)
    print(f"\n--- 类原型（多 prompt 平均后）范数 ---")
    pn = proto.norm(dim=-1)
    for c, n in zip(classes, pn.tolist()):
        print(f"  {c:20s} ||proto|| = {n:.4f}")

    pz = torch.nn.functional.normalize(proto, dim=-1)
    sim = pz @ pz.t()
    print(f"\n--- 归一化后余弦矩阵 ---")
    print("            " + "".join(f"{c[:10]:>12s}" for c in classes))
    for i, c in enumerate(classes):
        print(f"  {c:10s}" + "".join(f"{sim[i, j]:12.4f}" for j in range(len(classes))))
    n = len(classes)
    off = (sim.sum() - sim.diag().sum()) / max(1, n * (n - 1))
    print(f"\n  非对角平均相似度 = {off:.4f}   (越小越可分)")

    # 直接模拟 zero-shot：原型未归一化 vs 已归一化，看预测分布
    print(f"\n--- 预测分布对比（单条 prompt 当样本，与类原型互判）---")
    alts = []
    for c in classes:
        for p in prompts[c]:
            alts.append((c, teacher.encode_text([p]).mean(0)))
    E = torch.nn.functional.normalize(torch.stack([a[1] for a in alts]), dim=-1)
    P_raw = proto
    P_norm = pz
    for name, P in (("原型未归一化", P_raw), ("原型已归一化", P_norm)):
        s = E @ P.t()
        pred = s.argmax(1)
        from collections import Counter
        cnt = Counter(classes[int(i)] for i in pred)
        print(f"  {name}: " + ", ".join(f"{c}={cnt.get(c,0)}" for c in classes))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/ov_neu.yaml")
    ap.add_argument("--teacher", default=None)
    ap.add_argument("--style", default=None)
    a = ap.parse_args()

    cfg = yaml.safe_load(open(a.config, encoding="utf-8").read())
    tname = a.teacher or cfg["teacher"]["name"]
    style = a.style or cfg["teacher"].get("prompt_style", "full")
    profile = cfg["data"].get("profile", "neu")
    vis = cfg["data"]["names"]
    uns = cfg["data"]["unseen_names"]

    teacher = VLTeacher(name=tname, device="cuda",
                        backend=cfg["teacher"].get("backend", "auto"),
                        cache_dir=cfg["teacher"].get("cache_dir", "runs/cache"))
    print(f"[teacher] {tname}  dim={teacher.dim}  style={style}  profile={profile}")

    pv = build_class_prompts(vis, style=style, profile=profile)
    pu = build_class_prompts(uns, style=style, profile=profile)
    show("VISIBLE", vis, pv, teacher, cfg)
    show("UNSEEN", uns, pu, teacher, cfg)

    # 交叉：可见原型 vs 未见原型
    pva = teacher.class_prototypes(vis, pv)
    pua = teacher.class_prototypes(uns, pu)
    a_ = torch.nn.functional.normalize(pva, dim=-1)
    b_ = torch.nn.functional.normalize(pua, dim=-1)
    print(f"\n--- 可见×未见 交叉余弦 ---")
    print("            " + "".join(f"{c[:10]:>12s}" for c in uns))
    for i, c in enumerate(vis):
        print(f"  {c:10s}" + "".join(f"{float(a_[i] @ b_[j]):12.4f}" for j in range(len(uns))))


if __name__ == "__main__":
    main()
