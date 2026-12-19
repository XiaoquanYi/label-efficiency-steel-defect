"""
YOLO 格式缺陷检测数据集（含 mosaic / letterbox / 灰度域增广）。

batch 的键与 ultralytics 的 v8DetectionLoss 完全对齐：
    img       (B,3,H,W) float32 0~1
    cls       (N,)      float32  类别索引
    bboxes    (N,4)     float32  归一化 xywh（相对 imgsz）
    batch_idx (N,)      float32  所属图像索引
"""
from __future__ import annotations

import math
import random
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

IMG_EXTS = (".jpg", ".jpeg", ".png", ".bmp")


def letterbox(img: np.ndarray, boxes: np.ndarray, new_shape: int, color=(114, 114, 114)):
    """等比例缩放 + 灰边填充。boxes 为原图像素 xywh。返回 img 与缩放后的 xywh。"""
    h, w = img.shape[:2]
    r = min(new_shape / h, new_shape / w)
    nw, nh = int(round(w * r)), int(round(h * r))
    img = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
    canvas = np.full((new_shape, new_shape, 3), color, dtype=np.uint8)
    dw, dh = (new_shape - nw) // 2, (new_shape - nh) // 2
    canvas[dh:dh + nh, dw:dw + nw] = img
    if len(boxes):
        boxes = boxes * r
        boxes[:, 0] += dw
        boxes[:, 1] += dh
    return canvas, boxes


def xywhn2xywh_px(boxes: np.ndarray, w: int, h: int) -> np.ndarray:
    out = boxes.copy()
    out[:, [0, 2]] *= w
    out[:, [1, 3]] *= h
    return out


def xywh_px2xywhn(boxes: np.ndarray, w: int, h: int) -> np.ndarray:
    out = boxes.copy()
    out[:, [0, 2]] /= w
    out[:, [1, 3]] /= h
    return out


class YoloDataset(Dataset):
    def __init__(self, root: str | Path, split: str, imgsz: int = 640, nc: int = 6,
                 mosaic: float = 1.0, hsv_v: float = 0.4, flip_lr: float = 0.5,
                 scale: float = 0.5, seed: int = 0):
        self.root = Path(root)
        self.imgsz = imgsz
        self.nc = nc
        # 只有 train 划分做几何/光度增广；val / test 必须是确定性的原图评估，
        # 否则同一权重每次评估结果都会漂移（mAP 抖动可达 5 个点）。
        self.is_train = (str(split).strip().lower() == "train")
        self.mosaic = mosaic if self.is_train else 0.0
        hsv_v = hsv_v if self.is_train else 0.0
        flip_lr = flip_lr if self.is_train else 0.0
        self.hsv_v = hsv_v
        self.flip_lr = flip_lr
        self.scale = scale
        self.img_dir = self.root / "images" / split
        self.lab_dir = self.root / "labels" / split
        self.files = sorted([p for p in self.img_dir.iterdir() if p.suffix.lower() in IMG_EXTS])
        if not self.files:
            raise FileNotFoundError(f"{self.img_dir} 下没有图片，请先运行 data/prepare_neudet.py")
        self.rng = random.Random(seed)

    def __len__(self):
        return len(self.files)

    # ---------------- 标签 ----------------
    def load_labels(self, index: int):
        img_path = self.files[index]
        label_path = self.lab_dir / f"{img_path.stem}.txt"
        cls, boxes = [], []
        if label_path.exists():
            for line in label_path.read_text(encoding="utf-8").splitlines():
                parts = line.split()
                if len(parts) != 5:
                    continue
                c = int(float(parts[0]))
                if not (0 <= c < self.nc):
                    continue
                cls.append(c)
                boxes.append([float(v) for v in parts[1:]])
        img = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
        if img is None:
            raise FileNotFoundError(img_path)
        h, w = img.shape[:2]
        b = np.array(boxes, dtype=np.float32).reshape(-1, 4)
        b = xywhn2xywh_px(b, w, h)
        return img, np.array(cls, dtype=np.float32), b

    # ---------------- mosaic ----------------
    def load_mosaic(self, index: int):
        s = self.imgsz
        yc = int(self.rng.uniform(s * 0.5, s * 1.5))
        xc = int(self.rng.uniform(s * 0.5, s * 1.5))
        canvas = np.full((s * 2, s * 2, 3), 114, dtype=np.uint8)
        idxs = [index] + [self.rng.randrange(len(self)) for _ in range(3)]
        cls_list, box_list = [], []
        for i, idx in enumerate(idxs):
            img, cls, boxes = self.load_labels(idx)
            h, w = img.shape[:2]
            # 每张先缩放到 s×s 区域内（保持长宽比），再按象限摆放
            r = s / max(h, w)
            nw, nh = int(round(w * r)), int(round(h * r))
            img_r = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
            boxes = boxes * r
            if i == 0:      # 左上
                x1a, y1a = max(xc - nw, 0), max(yc - nh, 0)
                x2a, y2a = xc, yc
                x1b, y1b = x1a - (xc - nw), y1a - (yc - nh)
                x2b, y2b = nw, nh
            elif i == 1:    # 右上
                x1a, y1a = xc, max(yc - nh, 0)
                x2a, y2a = min(xc + nw, s * 2), yc
                x1b, y1b = 0, y1a - (yc - nh)
                x2b, y2b = x2a - xc, nh
            elif i == 2:    # 左下
                x1a, y1a = max(xc - nw, 0), yc
                x2a, y2a = xc, min(yc + nh, s * 2)
                x1b, y1b = x1a - (xc - nw), 0
                x2b, y2b = nw, y2a - yc
            else:           # 右下
                x1a, y1a = xc, yc
                x2a, y2a = min(xc + nw, s * 2), min(yc + nh, s * 2)
                x1b, y1b = 0, 0
                x2b, y2b = x2a - xc, y2a - yc
            if x2a <= x1a or y2a <= y1a:
                continue
            canvas[y1a:y2a, x1a:x2a] = img_r[y1b:y2b, x1b:x2b]
            if len(boxes):
                boxes[:, 0] += x1a - x1b
                boxes[:, 1] += y1a - y1b
                cls_list.append(cls)
                box_list.append(boxes)
        # 随机裁回 imgsz×imgsz
        canvas = canvas[yc - s // 2: yc + s // 2, xc - s // 2: xc + s // 2]
        if cls_list:
            cls = np.concatenate(cls_list)
            boxes = np.concatenate(box_list)
            boxes[:, 0] -= xc - s // 2
            boxes[:, 1] -= yc - s // 2
            # 以 xyxy 方式裁剪到画布内，再还原成 xywh 中心格式
            x1 = boxes[:, 0] - boxes[:, 2] / 2
            y1 = boxes[:, 1] - boxes[:, 3] / 2
            x2 = boxes[:, 0] + boxes[:, 2] / 2
            y2 = boxes[:, 1] + boxes[:, 3] / 2
            x1, x2 = np.clip(x1, 0, s), np.clip(x2, 0, s)
            y1, y2 = np.clip(y1, 0, s), np.clip(y2, 0, s)
            w, h = x2 - x1, y2 - y1
            keep = (w > 4) & (h > 4)
            boxes = np.stack([(x1 + x2) / 2, (y1 + y2) / 2, w, h], 1)[keep]
            cls = cls[keep]
        else:
            cls = np.zeros((0,), np.float32)
            boxes = np.zeros((0, 4), np.float32)
        return canvas, cls, boxes

    # ---------------- 增广 ----------------
    def augment(self, img, boxes):
        if self.hsv_v > 0:
            r = self.rng.uniform(-1, 1) * self.hsv_v + 1
            img = np.clip(img.astype(np.float32) * r, 0, 255).astype(np.uint8)
        if self.rng.random() < self.flip_lr and len(boxes):
            img = img[:, ::-1]
            s = img.shape[1]
            boxes[:, 0] = s - boxes[:, 0]
        return np.ascontiguousarray(img), boxes

    def __getitem__(self, index: int):
        if self.is_train and self.rng.random() < self.mosaic:
            img, cls, boxes = self.load_mosaic(index)
        else:
            img0, cls, boxes = self.load_labels(index)
            img, boxes = letterbox(img0, boxes, self.imgsz)
        if self.is_train:
            img, boxes = self.augment(img, boxes)
        img = img[:, :, ::-1].transpose(2, 0, 1)  # BGR->RGB, HWC->CHW
        img = np.ascontiguousarray(img, dtype=np.float32) / 255.0
        boxes = xywh_px2xywhn(boxes, self.imgsz, self.imgsz)
        return {
            "img": torch.from_numpy(img),
            "cls": torch.from_numpy(cls.astype(np.float32)),
            "bboxes": torch.from_numpy(boxes.astype(np.float32)),
            "im_file": str(self.files[index]),
        }


def collate_fn(batch):
    return {
        "img": torch.stack([b["img"] for b in batch], 0),
        "cls": torch.cat([b["cls"] for b in batch], 0),
        "bboxes": torch.cat([b["bboxes"] for b in batch], 0),
        "batch_idx": torch.cat([torch.full((b["cls"].shape[0],), i, dtype=torch.float32)
                                for i, b in enumerate(batch)]),
        "im_file": [b["im_file"] for b in batch],
    }


def build_loader(root, split, imgsz, nc, batch, workers, shuffle, sampler=None,
                 mosaic=1.0, seed=0):
    ds = YoloDataset(root, split, imgsz=imgsz, nc=nc, mosaic=mosaic, seed=seed)
    dl = torch.utils.data.DataLoader(
        ds, batch_size=batch, shuffle=(shuffle and sampler is None), sampler=sampler,
        num_workers=workers, collate_fn=collate_fn, pin_memory=True, drop_last=shuffle,
        persistent_workers=workers > 0,
    )
    return ds, dl
