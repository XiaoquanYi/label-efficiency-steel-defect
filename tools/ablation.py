"""
消融实验批处理（论文 Table 3）。

五个变体对应论文里的消融行：
    baseline    纯 YOLOv8s（不注入高频特征）
    hf          + 高频分支（常数门控）
    hf_hsic     + HSIC 解耦约束
    hf_hsic_gate + 类条件门控
    full        + 掩码/原型正则（D3 全套）

用法：
    python tools/ablation.py --config configs/default.yaml --epochs 100 --only baseline,full
"""
from __future__ import annotations

import argparse
import copy
import sys
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from engine.train import train  # noqa: E402

VARIANTS = {
    "baseline": {"model": {"use_hf": False}, "loss": {"hsic": 0.0, "proto": 0.0, "aux": 0.0, "gate_l1": 0.0}},
    "hf": {"model": {"use_hf": True, "gate_mode": "const"},
           "loss": {"hsic": 0.0, "proto": 0.0, "aux": 0.0, "gate_l1": 0.0}},
    "hf_hsic": {"model": {"use_hf": True, "gate_mode": "const"}, "loss": {"hsic": 0.5}},
    "hf_hsic_gate": {"model": {"use_hf": True, "gate_mode": "class"}, "loss": {"hsic": 0.5}},
    "full": {"model": {"use_hf": True, "gate_mode": "class"},
             "loss": {"hsic": 0.5, "proto": 0.5, "aux": 0.2, "gate_l1": 0.01}},
}


def deep_update(base, patch):
    for k, v in patch.items():
        if isinstance(v, dict) and isinstance(base.get(k), dict):
            deep_update(base[k], v)
        else:
            base[k] = v
    return base


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--only", default=None, help="逗号分隔的变体名")
    ap.add_argument("--device", default=None)
    a = ap.parse_args()

    base = yaml.safe_load(open(a.config, encoding="utf-8"))
    names = list(VARIANTS) if not a.only else [x.strip() for x in a.only.split(",")]
    ckpt = Path("runs") / "ablation"
    ckpt.mkdir(parents=True, exist_ok=True)

    for name in names:
        cfg = deep_update(copy.deepcopy(base), VARIANTS[name])
        cfg["name"] = f"ablation_{name}"
        if a.epochs:
            cfg["train"]["epochs"] = a.epochs
        p = ckpt / f"{name}.yaml"
        p.write_text(yaml.safe_dump(cfg, allow_unicode=True), encoding="utf-8")
        print(f"\n===== 运行变体 {name} → {cfg['name']} =====")
        class Args:
            device = a.device
            name = cfg["name"]
            resume = None
        train(cfg, Args())


if __name__ == "__main__":
    main()
