"""
真实教师自检：下载（首次）并编码文本/图像，打印类间原型相似度矩阵。

    python scripts/check_teacher.py --model openclip_vitb16
    python scripts/check_teacher.py --model siglip_base     # 需要 transformers

首次运行会从 HuggingFace 下载权重（ViT-B/16 ≈ 600MB），慢是正常的。
类间相似度矩阵用来看"工业提示校准"是否把近邻类（patches / rolled_in_scale）
拉开了——这是 prompt 消融的先验证据，可以直接进论文附录。
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from teacher_model.prompt_template import build_class_prompts  # noqa: E402
from teacher_model.siglip_teacher import DEFAULT_MODELS, VLTeacher  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="openclip_vitb16", choices=list(DEFAULT_MODELS))
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--style", default="full", choices=["name", "form", "full", "full+neg"])
    a = ap.parse_args()

    classes = ["rolled_in_scale", "patches", "scratches", "pitted_surface",
               "inclusion", "crazing"]
    t = VLTeacher(name=a.model, device=a.device, backend="auto")
    prompts = build_class_prompts(classes, style=a.style)
    proto = t.class_prototypes(classes, prompts)
    print(f"[OK] 原型 {tuple(proto.shape)}，prompt_style={a.style}")

    sim = (proto @ proto.t()).cpu()
    print("\n类间原型相似度（越接近 1 越易混淆）：")
    print("            " + " ".join(f"{c[:9]:>9}" for c in classes))
    for i, c in enumerate(classes):
        print(f"{c[:11]:<12}" + " ".join(f"{sim[i, j]:+9.3f}" for j in range(len(classes))))
    off = sim[~torch.eye(len(classes), dtype=torch.bool)].mean().item()
    print(f"\n非对角平均相似度 = {off:+.4f}（越小越好；name 风格下通常明显更高）")

    img = torch.rand(2, 3, 640, 640, device=a.device)
    print("图像嵌入:", tuple(t.encode_image(img).shape))


if __name__ == "__main__":
    main()
