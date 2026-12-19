"""
从 configs/ov_neu.yaml 派生全套消融配置到 configs/abl/。

    python scripts/make_ablations.py

生成的组（对应论文 Table 3）：
  a0_baseline        纯检测基线（关教师、关蒸馏）—— 与第一篇基线的差异仅在于可见类只有 3 类
  a1_feat_only       只开特征余弦对齐
  a2_feat_dist       特征 + 相似度分布（去掉样本级对比）
  a3_feat_dist_proto 完整三项（论文默认，等价于 ov_neu.yaml）
  a4_no_calib        prompt_style=name（验证工业提示校准的作用）
  a5_neg_suppress    prompt_style=full+neg + vl_neg=0.3（歧义抑制）
  a6_roi             完整 + vl_roi=0.2（框级细粒度）
  a7_noramp          去掉 ramp（验证阶段式权重的必要性）
  a8_teacher_l14     换更强教师 ViT-L/14（教师规模敏感性）

每组只改必要键，其余继承主配置 —— 保证消融是单变量对比。
"""
from __future__ import annotations

import copy
from pathlib import Path

import yaml

BASE = Path("configs/ov_neu.yaml")
OUT = Path("configs/abl")

ABLATIONS = {
    "a0_baseline": dict(
        teacher={"enable": False},
        loss={"vl_feat": 0.0, "vl_dist": 0.0, "vl_proto": 0.0, "vl_roi": 0.0}),
    "a1_feat_only": dict(
        loss={"vl_feat": 0.5, "vl_dist": 0.0, "vl_proto": 0.0, "vl_roi": 0.0}),
    "a2_feat_dist": dict(
        loss={"vl_feat": 0.5, "vl_dist": 0.5, "vl_proto": 0.0, "vl_roi": 0.0}),
    "a3_feat_dist_proto": dict(
        loss={"vl_feat": 0.5, "vl_dist": 0.5, "vl_proto": 0.2, "vl_roi": 0.0}),
    "a4_no_calib": dict(
        teacher={"prompt_style": "name"}),
    "a5_neg_suppress": dict(
        teacher={"prompt_style": "full+neg"},
        loss={"vl_neg": 0.3}),
    "a6_roi": dict(
        loss={"vl_roi": 0.2}),
    "a7_noramp": dict(
        loss={"vl_ramp_epochs": 0}),
    "a8_teacher_l14": dict(
        teacher={"name": "openclip_vitl14"}),
}


def deep_update(dst: dict, src: dict):
    for k, v in src.items():
        if isinstance(v, dict) and isinstance(dst.get(k), dict):
            deep_update(dst[k], v)
        else:
            dst[k] = v


def main():
    base = yaml.safe_load(BASE.read_text(encoding="utf-8"))
    OUT.mkdir(parents=True, exist_ok=True)
    for name, patch in ABLATIONS.items():
        cfg = copy.deepcopy(base)
        cfg["name"] = f"ov_neu_{name}"
        deep_update(cfg, patch)
        p = OUT / f"{name}.yaml"
        p.write_text(yaml.safe_dump(cfg, allow_unicode=True, sort_keys=False), encoding="utf-8")
        print(f"[OK] {p}")


if __name__ == "__main__":
    main()
