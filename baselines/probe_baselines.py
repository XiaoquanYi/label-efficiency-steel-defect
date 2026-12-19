"""
两条开放词汇 SOTA 基线的 API 探针：只跑 2 张图，打印输出结构。

先跑这个再跑正式评估，原因是
  * transformers 5.x 把 Grounding-DINO 的后处理签名改过，老教程的
    post_process_grounded_object_detection(outputs, input_ids, ...) 可能变；
  * YOLO-World 的 set_classes / predict 返回值在不同 ultralytics 版本间有差异。
探针把这两件事一次确认清楚，正式评估脚本就不用反复试错。

    python baselines/probe_baselines.py
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

UNSEEN = ["pitted_surface", "rolled_in_scale", "scratches"]
SPLIT = ROOT / "datasets" / "OV" / "neu_fold0" / "images" / "test_unseen"


def first_images(n=2):
    return sorted(p for p in SPLIT.iterdir() if p.suffix.lower() in (".jpg", ".png"))[:n]


def mem(tag):
    if torch.cuda.is_available():
        print(f"  [显存] {tag}: 已用 {torch.cuda.memory_allocated()/1e9:.2f} GB / "
              f"峰值 {torch.cuda.max_memory_allocated()/1e9:.2f} GB")


def probe_yolo_world(paths):
    print("\n===== YOLO-World v2-s =====")
    from ultralytics import YOLOWorld
    t0 = time.time()
    m = YOLOWorld("yolov8s-worldv2.pt")
    print(f"  加载 {time.time()-t0:.1f}s")
    m.set_classes([c.replace("_", " ") for c in UNSEEN])
    print(f"  classes = {m.names}")
    res = m.predict([str(p) for p in paths], conf=0.01, iou=0.7, verbose=False)
    for r in res:
        b = r.boxes
        print(f"  {Path(r.path).name}: {len(b)} 框  "
              f"conf[:5]={[round(float(v),3) for v in b.conf[:5]]}  "
              f"cls[:5]={[int(v) for v in b.cls[:5]]}")
    mem("YOLO-World")
    del m
    torch.cuda.empty_cache()


def probe_grounding_dino(paths):
    print("\n===== Grounding-DINO-tiny (transformers) =====")
    from PIL import Image
    from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor
    mid = "IDEA-Research/grounding-dino-tiny"
    t0 = time.time()
    proc = AutoProcessor.from_pretrained(mid)
    # transformers 5.x 默认尝试加载 fused kernels（需要 kernels 0.19.x 包），
    # 纯 Python 推理显式关掉，避免为了一个可选加速包引入新依赖
    model = AutoModelForZeroShotObjectDetection.from_pretrained(
        mid, use_kernels=False).to("cuda").eval()
    print(f"  加载 {time.time()-t0:.1f}s")

    # Grounding-DINO 的文本格式：小写、句号分隔
    text = ". ".join(c.replace("_", " ") for c in UNSEEN) + "."
    names = [c.replace("_", " ") for c in UNSEEN]
    for p in paths:
        img = Image.open(p).convert("RGB")
        inputs = proc(images=img, text=text, return_tensors="pt").to("cuda")
        with torch.no_grad():
            out = model(**inputs)
        print(f"  {p.name}: logits{tuple(out.logits.shape)} pred_boxes{tuple(out.pred_boxes.shape)}")
        # 后处理：签名在 transformers 5.x 里是 (outputs, input_ids, ...) 或 (outputs, text_labels=...)
        try:
            res = proc.post_process_grounded_object_detection(
                out, inputs.input_ids, box_threshold=0.01, text_threshold=0.05,
                target_sizes=[(img.height, img.width)])
            r = res[0]
            print(f"    后处理OK: {len(r['boxes'])} 框  keys={list(r.keys())}")
            if len(r["boxes"]):
                print(f"    scores[:5]={[round(float(v),3) for v in r['scores'][:5]]}")
                print(f"    labels[:5]={r.get('labels', r.get('text_labels'))[:5]}")
        except Exception as e:  # noqa: BLE001
            print(f"    后处理失败（需按实际签名调整）：{type(e).__name__}: {e}")
            break
    mem("Grounding-DINO")


if __name__ == "__main__":
    paths = first_images(2)
    print(f"探针图片：{[p.name for p in paths]}")
    print(f"文本类别：{UNSEEN}")
    probe_yolo_world(paths)
    probe_grounding_dino(paths)
    print("\n[PROBE DONE]")
