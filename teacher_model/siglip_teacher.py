"""
冻结视觉语言教师（SigLIP / OpenCLIP）的轻量封装。

只暴露训练与评测需要的三个能力：
    encode_text(list[str])        -> (N, D) L2 归一化文本嵌入
    encode_image(tensor|path)     -> (B, D) L2 归一化图像嵌入
    class_prototypes(classes)     -> (K, D) 每类多模板嵌入的均值再归一化

设计要点
  * 教师全程 eval + no_grad，不进入优化器；默认 fp16 推理。
  * 文本/图像嵌入统一 L2 归一化，相似度即点积，蒸馏目标口径单一。
  * 文本嵌入可缓存（同一 prompt 只算一次），5 折 × 多种子实验里省很多时间。
  * 后端可选：auto → open_clip（首选）→ transformers SigLIP → mock（仅连通性自测）。
    mock 只用于验证代码通路，不能用于出论文数据，脚本会显式打印警告。
"""
from __future__ import annotations

import contextlib
import hashlib
import json
import os
from pathlib import Path

import torch
import torch.nn.functional as F

DEFAULT_MODELS = {
    # 名字 -> (backend, model_id, pretrained_tag)
    "openclip_vitb16": ("open_clip", "ViT-B-16", "laion2b_s34b_b88k"),
    "openclip_vitl14": ("open_clip", "ViT-L-14", "laion2b_s32b_b82k"),
    "siglip_base": ("transformers", "google/siglip-base-patch16-224", None),
    "siglip_so400m": ("transformers", "google/siglip-so400m-patch14-384", None),
}


class VLTeacher:
    def __init__(self, name: str = "openclip_vitb16", device: str = "cuda",
                 fp16: bool = True, cache_dir: str | Path = "runs/cache",
                 backend: str = "auto"):
        self.device = torch.device(device if torch.cuda.is_available() or device == "cpu"
                                   else "cpu")
        self.fp16 = bool(fp16) and self.device.type == "cuda"
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.name = name
        spec = DEFAULT_MODELS.get(name)
        if spec is None:
            raise ValueError(f"未知教师模型 {name}，可选：{list(DEFAULT_MODELS)}")
        self._spec_backend, self.model_id, self.pretrained = spec
        self.backend = backend if backend != "auto" else self._spec_backend
        self._build()
        self._text_cache: dict[str, torch.Tensor] = {}

    # ------------------------------------------------------------ 构建
    def _build(self):
        if self.backend == "open_clip":
            try:
                import open_clip
            except ImportError as e:
                raise ImportError("需要 open_clip_torch：pip install open_clip_torch") from e
            model, _, preprocess = open_clip.create_model_and_transforms(
                self.model_id, pretrained=self.pretrained)
            self.model = model.to(self.device).eval()
            self.preprocess = preprocess
            self.tokenizer = open_clip.get_tokenizer(self.model_id)
            self.dim = int(model.visual.output_dim)
            self.image_size = int(model.visual.image_size[0] if isinstance(
                model.visual.image_size, (tuple, list)) else model.visual.image_size)

        elif self.backend == "transformers":
            from transformers import AutoModel, AutoProcessor
            # 权重保持 fp32，混合精度交给 autocast —— 直接把模型转 half 会让
            # position embedding 等 buffer 与输入类型不匹配（实测直接报 dtype 错误）
            self.model = AutoModel.from_pretrained(self.model_id).to(self.device).eval()
            self.processor = AutoProcessor.from_pretrained(self.model_id)
            self.tokenizer = None
            self.preprocess = None
            self.dim = int(self.model.config.text_config.hidden_size
                           if hasattr(self.model.config, "text_config") else
                           self.model.config.projection_dim)
            self.image_size = 224 if "224" in self.model_id else 384

        elif self.backend == "mock":
            print("[WARN] 教师后端=mock（随机投影），只能用于验证代码通路，"
                  "任何论文数据都必须换成 open_clip / SigLIP 真实权重！")
            self.model = None
            self.preprocess = None
            self.tokenizer = None
            self.dim = 512
            self.image_size = 224
            self._mock_proj = torch.Generator(device="cpu").manual_seed(0)
            # mock 的投影矩阵固定（192 = 3×8×8，来自 adaptive_avg_pool2d(x,8)），
            # 保证同一张图每次编码结果一致，否则蒸馏目标会随机抖动
            self._mock_w = torch.randn(192, self.dim, generator=self._mock_proj)

        else:
            raise ValueError(f"未知后端 {self.backend}")

        for p in (self.model.parameters() if self.model is not None else []):
            p.requires_grad_(False)
        self.mean = torch.tensor([0.48145466, 0.4578275, 0.40821073],
                                 device=self.device).view(1, 3, 1, 1)
        self.std = torch.tensor([0.26862954, 0.26130258, 0.27577711],
                                device=self.device).view(1, 3, 1, 1)
        print(f"[INFO] VL 教师：{self.name} ({self.backend}) dim={self.dim} "
              f"image_size={self.image_size} fp16={self.fp16}")

    # ------------------------------------------------------------ 预处理
    def _prep(self, images: torch.Tensor) -> torch.Tensor:
        """输入 (B,3,H,W) 0~1；缩放到教师输入尺寸并按 CLIP 均值方差归一化。"""
        if self.preprocess is not None:
            # open_clip 的 preprocess 只接受 PIL；这里等价手写 resize+normalize
            pass
        x = images
        if x.shape[-1] != self.image_size or x.shape[-2] != self.image_size:
            x = F.interpolate(x, size=(self.image_size, self.image_size),
                              mode="bilinear", align_corners=False, antialias=True)
        return (x - self.mean) / self.std

    # ------------------------------------------------------------ 文本
    @torch.no_grad()
    def encode_text(self, texts: list[str], use_cache: bool = True) -> torch.Tensor:
        key = hashlib.md5(("||".join(texts)).encode("utf-8")).hexdigest()[:16]
        cpath = self.cache_dir / f"text_{self.name}_{key}.pt"
        if use_cache and cpath.exists():
            return torch.load(cpath, map_location="cpu").to(self.device)

        if self.backend == "mock":
            g = torch.Generator().manual_seed(abs(hash(key)) % (2 ** 31))
            emb = torch.randn(len(texts), self.dim, generator=g).to(self.device)
        elif self.backend == "open_clip":
            tok = self.tokenizer(texts).to(self.device)
            emb = self.model.encode_text(tok)
        else:  # transformers SigLIP
            inp = self.processor(text=texts, padding="max_length", truncation=True,
                                 return_tensors="pt").to(self.device)
            out = self.model.get_text_features(**inp)
            emb = out if torch.is_tensor(out) else out.pooler_output

        emb = F.normalize(emb.float(), dim=-1).to(self.device)
        if use_cache:
            torch.save(emb.cpu(), cpath)
        return emb

    # ------------------------------------------------------------ 图像
    @torch.no_grad()
    def encode_image(self, images: torch.Tensor) -> torch.Tensor:
        """images: (B,3,H,W) float 0~1（RGB）。返回 (B,D) 归一化嵌入。"""
        x = self._prep(images.to(self.device))
        ctx = torch.autocast("cuda", dtype=torch.float16) if self.fp16 \
            else contextlib.nullcontext()
        with ctx:
            if self.backend == "mock":
                flat = F.adaptive_avg_pool2d(x.float(), 8).flatten(1)
                emb = flat @ self._mock_w.to(flat.device)
            elif self.backend == "open_clip":
                emb = self.model.encode_image(x)
            else:
                emb = self.model.get_image_features(pixel_values=x)
        return F.normalize(emb.float(), dim=-1)

    # ------------------------------------------------------------ 类别原型
    def class_prototypes(self, classes: list[str], prompts: dict[str, list[str]],
                         neg_weight: float = 0.0) -> torch.Tensor:
        """
        每类：多条 prompt 嵌入取均值 → 减去 neg_weight × 负例嵌入 → 归一化。
        neg_weight>0 时启用歧义抑制（对应 prompt 的 full+neg 消融）。
        """
        protos = []
        for c in classes:
            ps = prompts[c]
            pos = [p for p in ps if not p.startswith("a clean steel surface without")]
            neg = [p for p in ps if p.startswith("a clean steel surface without")]
            e = self.encode_text(pos).mean(0)
            if neg and neg_weight > 0:
                e = e - neg_weight * self.encode_text(neg).mean(0)
            protos.append(F.normalize(e, dim=-1))
        return torch.stack(protos, 0)

    # ------------------------------------------------------------ 相似度
    def similarity(self, img_emb: torch.Tensor, txt_emb: torch.Tensor,
                   logit_scale: float = 100.0) -> torch.Tensor:
        return logit_scale * (img_emb @ txt_emb.t())


def build_teacher(cfg: dict, device: str) -> VLTeacher | None:
    tcfg = cfg.get("teacher", {})
    if not tcfg.get("enable", True):
        return None
    return VLTeacher(name=tcfg.get("name", "openclip_vitb16"), device=device,
                     fp16=bool(tcfg.get("fp16", True)),
                     cache_dir=tcfg.get("cache_dir", "runs/cache"),
                     backend=tcfg.get("backend", "auto"))


if __name__ == "__main__":
    from teacher_model.prompt_template import build_class_prompts
    from data.ov_split import NEU_VISIBLE, NEU_UNSEEN
    t = VLTeacher(name="openclip_vitb16", device="cuda" if torch.cuda.is_available() else "cpu")
    cls = NEU_VISIBLE + NEU_UNSEEN
    p = build_class_prompts(cls)
    proto = t.class_prototypes(cls, p)
    print("prototypes:", tuple(proto.shape))
    sim = proto @ proto.t()
    print("类间相似度矩阵（应看到近邻类偏高，如 patches/rolled_in_scale）：")
    for i, a in enumerate(cls):
        row = " ".join(f"{sim[i, j]:+.2f}" for j in range(len(cls)))
        print(f"  {a:<16}{row}")
    img = torch.rand(2, 3, 224, 224)
    print("image emb:", tuple(t.encode_image(img).shape))
