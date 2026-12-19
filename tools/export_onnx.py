"""
导出 ONNX 并测端到端时延（论文 Table 4 / 工程价值段落）。

    python tools/export_onnx.py --weights runs/d1d3_neu/best.pt --config configs/default.yaml

说明：论文里若写"可部署"，至少要给 ONNX 时延；若写"边缘实测"，再补 TensorRT/工控机数据。
这里只做 ONNX + onnxruntime（CPU/CUDA 均可），TensorRT 请在目标设备上用 trtexec。
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import torch
import yaml

from engine.train import build_model


class ExportWrapper(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, x):
        out = self.model(x)
        y = out[0]
        return y[0] if isinstance(y, tuple) else y


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--imgsz", type=int, default=None)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()

    cfg = yaml.safe_load(open(a.config, encoding="utf-8"))
    imgsz = a.imgsz or int(cfg["data"]["imgsz"])
    model = build_model(cfg, int(cfg["data"]["nc"]), torch.device("cpu"))
    ck = torch.load(a.weights, map_location="cpu", weights_only=False)
    model.load_state_dict(ck["model"], strict=False)
    model.eval()

    wrapper = ExportWrapper(model).eval()
    out = Path(a.out or (Path(cfg["project"]) / cfg["name"] / "model.onnx"))
    out.parent.mkdir(parents=True, exist_ok=True)
    dummy = torch.zeros(1, 3, imgsz, imgsz)
    torch.onnx.export(wrapper, dummy, str(out), opset_version=12,
                      input_names=["images"], output_names=["preds"],
                      do_constant_folding=True, dynamo=False)
    print(f"[OK] ONNX 已导出：{out}")

    try:
        import onnxruntime as ort
        providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
        sess = ort.InferenceSession(str(out), providers=providers)
        x = np.random.randn(1, 3, imgsz, imgsz).astype(np.float32)
        for _ in range(5):
            sess.run(None, {"images": x})
        t0 = time.perf_counter()
        n = 30
        for _ in range(n):
            sess.run(None, {"images": x})
        dt = (time.perf_counter() - t0) / n
        print(f"[ORT] provider={sess.get_providers()[0]}  latency={dt*1000:.2f} ms  "
              f"FPS={1/dt:.1f}（含前处理前的纯推理）")
    except Exception as e:  # noqa: BLE001
        print(f"[WARN] onnxruntime 未就绪：{e}")


if __name__ == "__main__":
    main()
