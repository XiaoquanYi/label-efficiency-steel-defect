"""
开放词汇基线的公共评估栈。

所有基线（YOLO-World / Grounding-DINO / 本文）共用同一套：
  * 数据读取：直接读 OV 视图的 images/labels（标签已是 0..K-1 的未见类空间）
  * mAP 计算：直接调用 engine.validate.compute_map —— 与主表**同一个函数**，
    这是避免"口径不一致"质疑的关键，别自己再写一套 COCO eval
  * 文本标签 → 类索引的匹配：Grounding-DINO 返回自由文本，需归一到候选类
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import torch

import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from engine.validate import compute_map  # noqa: E402

IMG_EXTS = (".jpg", ".jpeg", ".png", ".bmp")


def load_ov_split(root: str | Path, split: str = "test_unseen", limit: int = 0):
    """返回 [{'path':str, 'boxes':(N,4) xyxy 像素, 'cls':(N,)}]。"""
    root = Path(root)
    img_dir, lab_dir = root / "images" / split, root / "labels" / split
    if not img_dir.exists():
        raise FileNotFoundError(f"缺少划分目录 {img_dir}，先跑 scripts/make_ov_views.ps1")
    files = sorted(p for p in img_dir.iterdir() if p.suffix.lower() in IMG_EXTS)
    if limit:
        files = files[:limit]
    out = []
    for p in files:
        lab = lab_dir / f"{p.stem}.txt"
        boxes, cls = [], []
        if lab.exists():
            for line in lab.read_text(encoding="utf-8", errors="ignore").splitlines():
                parts = line.split()
                if len(parts) != 5:
                    continue
                c, cx, cy, w, h = (float(v) for v in parts)
                boxes.append([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2])
                cls.append(int(c))
        out.append({"path": str(p),
                    "boxes": torch.tensor(boxes, dtype=torch.float32).reshape(-1, 4),
                    "cls": torch.tensor(cls, dtype=torch.float32)})
    return out


def scale_boxes_to_pixels(items, size_wh):
    """GT 是归一化坐标；检测器输出是像素坐标，统一乘到像素后再算 IoU。"""
    w, h = size_wh
    for it in items:
        b = it["boxes"].clone()
        b[:, [0, 2]] *= w
        b[:, [1, 3]] *= h
        it["boxes"] = b
    return items


def norm_text(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", s.lower()).strip()


def match_label(label: str, classes: list[str]) -> int:
    """把检测器返回的自由文本对到类索引；匹配不上返回 -1。"""
    n = norm_text(label)
    if not n:
        return -1
    cands = [(i, norm_text(c)) for i, c in enumerate(classes)]
    # 1) 完全一致
    for i, c in cands:
        if n == c:
            return i
    # 2) 包含关系（取最长匹配，避免 "pit" 抢 "pitted surface"）
    best, best_len = -1, 0
    for i, c in cands:
        if c and (c in n or n in c) and len(c) > best_len:
            best, best_len = i, len(c)
    return best


def evaluate_dets(dets, gts, nc: int, verbose: bool = True):
    """
    计算 mAP，并额外给一版 **strict 全类平均**口径。

    为什么必须要 strict：engine.validate.compute_map 只对"至少检出一个框"的类做
    平均（present 列表）。开放词汇基线经常整类零检出（YOLO-World 对 rolled_in_scale
    就是 0 框），此时官方口径会把该类从分母里剔除，mAP 被虚高 —— 实测 3 类里只有
    1 类有效，仍报出 0.55。基线表必须用全类平均（零检出记 0），否则本文方法与基线
    不可比。
    """
    res = compute_map(dets, gts, nc, verbose=verbose)
    aps = np.asarray(res["ap_per_class_all"], dtype=np.float64)   # (nc, 10)
    res["mAP50_strict"] = float(aps[:, 0].mean()) if aps.size else 0.0
    res["mAP50_95_strict"] = float(aps.mean()) if aps.size else 0.0
    res["n_classes_with_ap"] = int((aps[:, 0] > 0).sum())
    res["ap50_per_class"] = aps[:, 0].round(4).tolist()
    if verbose:
        print(f"[STRICT] mAP50={res['mAP50_strict']:.4f}  "
              f"mAP50-95={res['mAP50_95_strict']:.4f}  "
              f"有效类 {res['n_classes_with_ap']}/{nc}")
    return res


def build_gts(items):
    return [{"boxes": it["boxes"].clone(), "cls": it["cls"].clone()} for it in items]


def save_result(path, payload):
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[DONE] {p}")


def pick_classes(profile: str = "neu", split: str = "test_unseen") -> list[str]:
    from data.ov_split import PROFILES
    prof = PROFILES[profile]
    return prof["unseen"] if split == "test_unseen" else prof["visible"]


def prompt_texts(classes: list[str], style: str, profile: str = "neu") -> list[str]:
    """给通用检测器的文本输入。
    name  -> 裸类名（最保守，基线默认）
    full  -> 本文的工业描述（验证 prompt 校准是否能迁移到现成 OV 检测器）
    """
    if style == "name":
        return [c.replace("_", " ") for c in classes]
    from teacher_model.prompt_template import build_class_prompts
    p = build_class_prompts(classes, style="full", profile=profile)
    return [p[c][0] for c in classes]
