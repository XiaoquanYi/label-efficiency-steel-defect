"""
基线 2：Grounding-DINO（zero-shot 开放词汇检测器，transformers 实现）。

用 transformers 而不是官方仓库，是为了绕开 CUDA 扩展编译（Windows 上基本编不过），
且 IDEA-Research 权重在 Hub 上与原版一致，结果可复现。

文本格式（Grounding-DINO 的硬性要求）：
  * 短语必须小写，用 ". " 分隔，末尾加 "."
  * 不能带下划线（用空格）

用法：
    python baselines/eval_grounding_dino.py --model tiny --split test_unseen
    python baselines/eval_grounding_dino.py --model tiny --prompt-style full

与 YOLO-World 一样，阈值给到很低（--box-threshold 0.0），保证基线不被阈值卡死。
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "baselines"))

from baselines.eval_common import (build_gts, evaluate_dets, load_ov_split,  # noqa: E402
                                   match_label, prompt_texts, save_result)

MODELS = {"tiny": "IDEA-Research/grounding-dino-tiny",
          "base": "IDEA-Research/grounding-dino-base"}


def to_dino_text(phrases: list[str]) -> str:
    return ". ".join(p.lower().replace("_", " ").strip().rstrip(".") for p in phrases) + "."


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="datasets/OV/neu_fold0")
    ap.add_argument("--split", default="test_unseen")
    ap.add_argument("--profile", default="neu")
    ap.add_argument("--prompt-style", default="name", choices=["name", "full"])
    ap.add_argument("--model", default="tiny", choices=list(MODELS))
    ap.add_argument("--box-threshold", type=float, default=0.0)
    ap.add_argument("--text-threshold", type=float, default=0.05)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()

    from data.ov_split import PROFILES
    prof = PROFILES[a.profile]
    classes = prof["unseen"] if a.split == "test_unseen" else prof["visible"]
    phrases = prompt_texts(classes, a.prompt_style, a.profile)
    text = to_dino_text(phrases)
    print(f"[INFO] 类别 {classes}")
    print(f"[INFO] 文本输入：{text}")

    items = load_ov_split(a.root, a.split, a.limit)
    print(f"[INFO] {len(items)} 张图，GT 框 {sum(len(i['cls']) for i in items)}")

    from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor
    mid = MODELS[a.model]
    proc = AutoProcessor.from_pretrained(mid)
    model = AutoModelForZeroShotObjectDetection.from_pretrained(
        mid, use_kernels=False).to("cuda").eval()
    print(f"[INFO] 模型 {mid} 已加载")

    dets, gts = [], []
    n_box, n_mapped = 0, 0
    t0 = time.time()
    for k, it in enumerate(items):
        img = Image.open(it["path"]).convert("RGB")
        w, h = img.size
        inputs = proc(images=img, text=text, return_tensors="pt").to("cuda")
        with torch.no_grad():
            out = model(**inputs)
        res = proc.post_process_grounded_object_detection(
            out, inputs.input_ids, threshold=a.box_threshold,
            text_threshold=a.text_threshold, target_sizes=[(h, w)])[0]

        boxes = res["boxes"].float().cpu()
        scores = res["scores"].float().cpu()
        labels = res.get("labels", res.get("text_labels")) or []
        cls = torch.tensor([match_label(str(l), classes) for l in labels], dtype=torch.float32)
        keep = cls >= 0
        dets.append({"boxes": boxes[keep], "scores": scores[keep], "cls": cls[keep]})
        n_box += int(keep.sum())
        n_mapped += len(labels) - int(keep.sum())   # 没对上任何类的短语

        # GT：归一化 -> 像素
        gb = it["boxes"].clone()
        gb[:, [0, 2]] *= w
        gb[:, [1, 3]] *= h
        gts.append({"boxes": gb, "cls": it["cls"].clone()})
        if (k + 1) % 30 == 0:
            print(f"  {k+1}/{len(items)}  框 {n_box}  未映射短语 {n_mapped}  "
                  f"{time.time()-t0:.0f}s")

    res_final = evaluate_dets(dets, gts, len(classes), verbose=True)
    payload = {
        "baseline": f"Grounding-DINO-{a.model}", "model_id": mid,
        "root": str(a.root), "split": a.split, "prompt_style": a.prompt_style,
        "text_input": text, "phrases": phrases, "classes": classes,
        "box_threshold": a.box_threshold, "text_threshold": a.text_threshold,
        "n_images": len(items), "n_boxes_pred": n_box,
        "n_unmapped_phrases": n_mapped,
        "mAP50": res_final["mAP50_strict"], "mAP50_95": res_final["mAP50_95_strict"],
        "mAP50_official_excl_empty": res_final["mAP50"],
        "n_classes_with_ap": res_final["n_classes_with_ap"],
        "ap50_per_class": res_final["ap50_per_class"],
        "precision": res_final["precision"], "recall": res_final["recall"],
        "sec_per_image": round((time.time() - t0) / max(len(items), 1), 3),
    }
    out = a.out or str(Path("runs/baselines") /
                       f"grounding_dino_{a.model}_{a.split}_{a.prompt_style}.json")
    save_result(out, payload)
    print(f"[SUMMARY] Grounding-DINO-{a.model} mAP50(strict)={res_final['mAP50_strict']:.4f}  "
          f"mAP50-95={res_final['mAP50_95_strict']:.4f}  "
          f"有效类 {res_final['n_classes_with_ap']}/{len(classes)}  框 {n_box}")
    print(f"          逐类 AP50 = {res_final['ap50_per_class']}")


if __name__ == "__main__":
    main()
