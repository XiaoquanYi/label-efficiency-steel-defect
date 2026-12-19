"""
论文 Fig.1 / Fig.2 的"现象证据"脚本：证明 NEU-DET 上确实存在纹理混叠与尺度差异。
产出直接可放进 Motivation 小节：

  stats_class_dist.png     六类数量
  stats_box_size.png       目标尺寸（等效直径）分布，支撑 D2 的尺度问题
  stats_contrast.png       拉普拉斯响应标准差（纹理强度），支撑 crazing/pitted 低对比
  stats_radial_spectrum.png 径向功率谱，支撑"crazing 与 rolled-in_scale 频谱高度重叠"
  stats_summary.json       数值摘要，写论文正文时直接引用

用法：python tools/motivation_stats.py --root datasets/NEU-DET-YOLO --split train
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

CLASSES = ["crazing", "inclusion", "patches", "pitted_surface", "rolled_in_scale", "scratches"]


def radial_profile(gray: np.ndarray, bins: int = 32):
    """返回去掉 DC 分量并归一化的径向功率谱（长度 bins-1）。

    注意：DC（k=0）的能量比其它所有频段高出两三个数量级，若不去掉再归一化，
    画出来的曲线会在第 0 个 bin 冲到 1.0、其余全部贴地——图上看不出任何差别，
    但这恰恰是最容易被误当成“没有差异”的地方。
    """
    f = np.fft.fftshift(np.fft.fft2(gray.astype(np.float32)))
    p = np.abs(f) ** 2
    h, w = gray.shape
    cy, cx = h // 2, w // 2
    yy, xx = np.indices((h, w))
    r = np.sqrt((yy - cy) ** 2 + (xx - cx) ** 2)
    r_max = min(cy, cx)
    edges = np.linspace(0, r_max, bins + 1)
    prof = np.zeros(bins)
    for i in range(bins):
        m = (r >= edges[i]) & (r < edges[i + 1])
        if m.any():
            prof[i] = p[m].mean()
    prof = prof[1:]                      # 去掉 DC
    prof = prof / (prof.sum() + 1e-9)
    return prof


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="datasets/NEU-DET-YOLO")
    ap.add_argument("--split", default="train")
    ap.add_argument("--out", default="runs/stats")
    a = ap.parse_args()

    root = Path(a.root)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    counts = np.zeros(6, int)
    sizes = {c: [] for c in range(6)}
    contrast = {c: [] for c in range(6)}
    spectra = {c: [] for c in range(6)}
    n_img = 0

    for img_path in sorted((root / "images" / a.split).iterdir()):
        if img_path.suffix.lower() not in (".jpg", ".png", ".jpeg", ".bmp"):
            continue
        img = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
        if img is None:
            continue
        h, w = img.shape
        n_img += 1
        lab = root / "labels" / a.split / f"{img_path.stem}.txt"
        rows = [l.split() for l in lab.read_text(encoding="utf-8").splitlines() if l.strip()]
        lap = cv2.Laplacian(img, cv2.CV_32F)
        classes_here = set()
        for r in rows:
            c = int(float(r[0]))
            bw, bh = float(r[3]) * w, float(r[4]) * h
            sizes[c].append(float(np.sqrt(bw * bh)))
            counts[c] += 1
            classes_here.add(c)
        prof = radial_profile(img)
        for c in classes_here:
            contrast[c].append(float(lap.std()))
            spectra[c].append(prof)

    summary = {"num_images": n_img,
               "counts": {CLASSES[i]: int(counts[i]) for i in range(6)},
               "median_size_px": {CLASSES[i]: float(np.median(sizes[i])) if sizes[i] else 0.0
                                  for i in range(6)},
               "mean_texture_energy": {CLASSES[i]: float(np.mean(contrast[i])) if contrast[i] else 0.0
                                       for i in range(6)}}
    (out / "stats_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # 1) 类别分布
    plt.figure(figsize=(7, 3.2), dpi=200)
    plt.bar(CLASSES, counts, color="#4C78A8")
    plt.xticks(rotation=25, ha="right", fontsize=8)
    plt.ylabel("Number of instances")
    plt.title("NEU-DET class distribution")
    plt.tight_layout()
    plt.savefig(out / "stats_class_dist.png")
    plt.close()

    # 2) 目标尺寸分布
    plt.figure(figsize=(7, 3.4), dpi=200)
    for c in range(6):
        if sizes[c]:
            plt.hist(sizes[c], bins=25, alpha=0.5, label=CLASSES[c], density=True)
    plt.xlabel("Equivalent defect diameter (px)")
    plt.ylabel("Density")
    plt.legend(fontsize=7)
    plt.title("Defect scale distribution (200x200 originals)")
    plt.tight_layout()
    plt.savefig(out / "stats_box_size.png")
    plt.close()

    # 3) 纹理强度（拉普拉斯标准差）
    plt.figure(figsize=(7, 3.2), dpi=200)
    data = [contrast[c] if contrast[c] else [0] for c in range(6)]
    try:
        plt.boxplot(data, tick_labels=CLASSES, showfliers=False)   # matplotlib >= 3.9
    except TypeError:
        plt.boxplot(data, labels=CLASSES, showfliers=False)
    plt.xticks(rotation=25, ha="right", fontsize=8)
    plt.ylabel("Laplacian std (texture energy)")
    plt.title("Texture energy per defect class")
    plt.tight_layout()
    plt.savefig(out / "stats_contrast.png")
    plt.close()

    # 4) 径向功率谱（去 DC、归一化，纵轴取对数）
    mean_spec = {c: np.mean(spectra[c], 0) for c in range(6) if spectra[c]}
    plt.figure(figsize=(6.8, 3.8), dpi=220)
    for c, prof in mean_spec.items():
        plt.plot(np.arange(1, len(prof) + 1), prof, label=CLASSES[c], lw=1.6)
    plt.yscale("log")
    plt.xlabel("Radial frequency bin (low -> high; DC removed)")
    plt.ylabel("Normalized power (log)")
    plt.legend(fontsize=7)
    plt.title("Radial power spectrum: where the classes actually differ")
    plt.tight_layout()
    plt.savefig(out / "stats_radial_spectrum.png")
    plt.close()

    # 5) 类间谱形相似度：先去掉所有类共同的 1/f 趋势，再看残差形状
    ids = sorted(mean_spec)
    logp = {c: np.log(mean_spec[c] + 1e-12) for c in ids}
    common = np.mean([logp[c] for c in ids], axis=0)
    resid = {c: logp[c] - common for c in ids}

    plt.figure(figsize=(6.8, 3.8), dpi=220)
    for c in ids:
        plt.plot(np.arange(1, len(resid[c]) + 1), np.exp(resid[c]), label=CLASSES[c], lw=1.6)
    plt.axhline(1.0, color="k", lw=0.8, ls="--")
    plt.yscale("log")
    plt.xlabel("Radial frequency bin (DC removed)")
    plt.ylabel("Class power / mean power (log)")
    plt.legend(fontsize=7)
    plt.title("Relative spectral deviation from the common 1/f trend")
    plt.tight_layout()
    plt.savefig(out / "stats_spectrum_ratio.png")
    plt.close()

    def cos_matrix(vecs):
        M = np.zeros((len(ids), len(ids)))
        for i, a_ in enumerate(ids):
            for j, b_ in enumerate(ids):
                u, v = vecs[a_], vecs[b_]
                M[i, j] = float(u @ v / (np.linalg.norm(u) * np.linalg.norm(v) + 1e-9))
        return M

    M_raw = cos_matrix(mean_spec)
    M = cos_matrix(resid)

    plt.figure(figsize=(5.6, 4.3), dpi=220)
    im = plt.imshow(M, vmin=min(0.6, float(M.min())), vmax=1.0, cmap="magma")
    plt.xticks(range(len(ids)), [CLASSES[c] for c in ids], rotation=35, ha="right", fontsize=7)
    plt.yticks(range(len(ids)), [CLASSES[c] for c in ids], fontsize=7)
    for i in range(len(ids)):
        for j in range(len(ids)):
            plt.text(j, i, f"{M[i, j]:.2f}", ha="center", va="center",
                     color="white" if M[i, j] < 0.85 else "black", fontsize=6.5)
    plt.colorbar(im, fraction=0.046, pad=0.04)
    plt.title("Similarity of detrended class spectra", fontsize=9)
    plt.tight_layout()
    plt.savefig(out / "stats_spectrum_similarity.png")
    plt.close()

    pairs = [(M[i, j], CLASSES[ids[i]], CLASSES[ids[j]])
             for i in range(len(ids)) for j in range(i + 1, len(ids))]
    pairs.sort(reverse=True)
    summary["spectrum_similarity_raw"] = {f"{CLASSES[ids[i]]}|{CLASSES[ids[j]]}": round(float(M_raw[i, j]), 4)
                                          for i in range(len(ids)) for j in range(i + 1, len(ids))}
    summary["spectrum_similarity_detrended"] = {f"{CLASSES[ids[i]]}|{CLASSES[ids[j]]}": round(float(M[i, j]), 4)
                                                for i in range(len(ids)) for j in range(i + 1, len(ids))}
    summary["most_confusable_pairs"] = [{"pair": [p[1], p[2]], "cosine": round(p[0], 3)} for p in pairs[:3]]
    summary["least_confusable_pairs"] = [{"pair": [p[1], p[2]], "cosine": round(p[0], 3)} for p in pairs[-3:]]
    (out / "stats_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    print(json.dumps(summary, indent=2))
    print(f"[OK] 图与统计已写入 {out}")


if __name__ == "__main__":
    main()
