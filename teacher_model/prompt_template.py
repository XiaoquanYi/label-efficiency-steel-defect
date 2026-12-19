"""
工业细粒度提示词（Industrial Prompt Calibration, IPC）。

本篇创新点 1：通用 VL 模型（CLIP/SigLIP）的预训练语料里没有 "rolled_in_scale"
这类冶金缺陷词，直接拿类名当 prompt 会得到语义漂移的文本原型。这里做三件事：

  1) 语义展开：每个缺陷给出「形态 + 成因 + 视觉属性 + 易混类排除」四段式描述，
     让文本嵌入落在冶金视觉语义区，而不是落到日常词义（如 "scratch" 抓伤皮肤）；
  2) 多模板集成：同一缺陷用若干句式生成多条 prompt，嵌入后取均值 + 归一化，
     降低单一模板的措辞敏感；
  3) 歧义抑制：显式给出易混类与"不是……"负例短语，拉开近邻类（凹坑/麻点/压入）
     的文本原型距离，缓解金属缺陷语义高度相似导致的开放词汇误匹配。

输出为纯 python 结构，训练/评测脚本直接 import，不依赖任何模型。
"""
from __future__ import annotations

# ---------------------------------------------------------------- 缺陷语义库
# 每条：name（规范名）、forms（形态描述）、causes（成因）、visual（视觉属性）、
#       confusable（易混类）、negatives（负例短语）
DEFECT_LEXICON = {
    # ---------------- NEU-DET ----------------
    "crazing": dict(
        name="crazing",
        forms=["a fine network of shallow cracks", "reticular micro-cracks on the surface",
               "a spider-web-like crack pattern"],
        causes=["thermal stress during rolling", "surface hardening and cooling shrinkage"],
        visual=["low contrast thin dark lines", "diffuse texture over a wide area",
                "no sharp boundary"],
        confusable=["scratches", "inclusion"],
        negatives=["a single long linear scratch", "a solid dark stain"],
    ),
    "inclusion": dict(
        name="inclusion",
        forms=["irregular dark non-metallic inclusions embedded in the steel",
               "small slag or oxide particles trapped in the surface"],
        causes=["residual slag", "oxide scale pressed into the surface"],
        visual=["irregular blob shapes", "dark gray to black tone", "sharp local contrast"],
        confusable=["pitted_surface", "patches"],
        negatives=["a circular pit", "a large area of peeling scale"],
    ),
    "patches": dict(
        name="patches",
        forms=["a large irregular patch of detached or peeled surface layer",
               "flat regions where the surface coating has flaked off"],
        causes=["poor descaling", "rolled-in oxide layer peeling"],
        visual=["large area", "moderate contrast", "irregular polygonal boundary"],
        confusable=["rolled_in_scale", "inclusion"],
        negatives=["thin parallel lines", "a tiny isolated spot"],
    ),
    "pitted_surface": dict(
        name="pitted surface",
        forms=["numerous small round pits scattered on the steel surface",
               "shallow crater-like depressions"],
        causes=["entrapped gas or oxide particles rolled out", "corrosion pitting"],
        visual=["small diameter", "repetitive dot pattern", "dark circular centers"],
        confusable=["inclusion", "crazing"],
        negatives=["a long continuous crack", "a large peeled patch"],
    ),
    "rolled_in_scale": dict(
        name="rolled-in scale",
        forms=["oxide scale rolled into the surface forming elongated dark streaks",
               "pressed-in mill scale along the rolling direction"],
        causes=["insufficient descaling before rolling", "high temperature oxidation"],
        visual=["elongated along rolling direction", "layered grayscale bands",
                "irregular torn edges"],
        confusable=["patches", "scratches"],
        negatives=["a thin uniform hairline", "a round pit"],
    ),
    "scratches": dict(
        name="scratches",
        forms=["one or more long thin linear scratches",
               "straight abrasive grooves on the metal surface"],
        causes=["mechanical abrasion", "contact with hard tooling or guide rollers"],
        visual=["linear and directional", "high length-to-width ratio",
                "sharp bright or dark edges"],
        confusable=["rolled_in_scale", "crazing"],
        negatives=["a reticular crack network", "a broad peeled patch"],
    ),
    # ---------------- GC10-DET ----------------
    "crease": dict(
        name="crease",
        forms=["a crease or fold line on the steel strip surface",
               "a narrow wrinkled indentation"],
        causes=["improper roll gap", "strip buckling in the rolling mill"],
        visual=["narrow line", "slight shading", "often diagonal"],
        confusable=["waist_folding", "scratches"],
        negatives=["a wide folded band", "an abrasive groove"],
    ),
    "crescent_gap": dict(
        name="crescent gap",
        forms=["a crescent-shaped gap or notch at the strip edge",
               "a curved slit near the coil edge"],
        causes=["edge trimming mismatch", "uneven tension at the coil edge"],
        visual=["curved crescent contour", "located near the edge", "clear boundary"],
        confusable=["punching_hole", "waist_folding"],
        negatives=["a circular punched hole in the middle", "a straight slit"],
    ),
    "inclusion_gc10": dict(
        name="inclusion",
        forms=["non-metallic inclusions on the strip surface",
               "dark embedded foreign particles"],
        causes=["slag entrapment", "refractory erosion"],
        visual=["irregular dark spots", "high local contrast"],
        confusable=["oil_spot", "rolled_pit"],
        negatives=["an oily translucent stain", "a round depression"],
    ),
    "oil_spot": dict(
        name="oil spot",
        forms=["an oily stain or grease patch on the steel surface",
               "a translucent dark oil imprint"],
        causes=["lubricant residue", "hydraulic oil leakage"],
        visual=["soft diffuse boundary", "translucent tone", "irregular outline"],
        confusable=["water_spot", "inclusion_gc10"],
        negatives=["a hard-edged solid particle", "a dried water ring"],
    ),
    "punching_hole": dict(
        name="punching hole",
        forms=["a punched circular hole through the strip",
               "a round perforation with clean edges"],
        causes=["punching process", "die misalignment"],
        visual=["circular", "very high contrast", "sharp boundary"],
        confusable=["crescent_gap"],
        negatives=["a crescent-shaped notch", "a shallow pit"],
    ),
    "rolled_pit": dict(
        name="rolled pit",
        forms=["an elongated pit rolled into the strip surface",
               "a shallow depressed groove with rolled edges"],
        causes=["entrapped scale rolled flat", "roll surface damage imprint"],
        visual=["elongated oval depression", "smooth shading", "moderate contrast"],
        confusable=["pitted_surface", "inclusion_gc10"],
        negatives=["a cluster of small round pits", "a dark embedded particle"],
    ),
    "silk_spot": dict(
        name="silk spot",
        forms=["a silky shiny spot caused by local over-thinning",
               "a bright silky patch on the strip"],
        causes=["uneven thickness reduction", "local lubrication starvation"],
        visual=["bright reflective area", "low contrast", "gradual boundary"],
        confusable=["oil_spot", "water_spot"],
        negatives=["a dark oil stain", "a water drying mark"],
    ),
    "waist_folding": dict(
        name="waist folding",
        forms=["a waist-shaped fold across the strip",
               "a lateral folding crease in the middle of the strip"],
        causes=["strip buckling", "excessive tension variation"],
        visual=["transverse band", "folded ridge", "clear shading change"],
        confusable=["crease"],
        negatives=["a single thin crease line", "an edge notch"],
    ),
    "water_spot": dict(
        name="water spot",
        forms=["a dried water spot or water mark on the steel surface",
               "a ring-shaped drying residue"],
        causes=["cooling water residue", "condensation"],
        visual=["ring or blotch shape", "faint contrast", "diffuse boundary"],
        confusable=["oil_spot", "silk_spot"],
        negatives=["an oily translucent patch", "a bright silky area"],
    ),
    "welding_line": dict(
        name="welding line",
        forms=["a weld seam line joining two strip sections",
               "a linear welding trace with heat-affected zone"],
        causes=["coil joining weld", "continuous rolling weld pass"],
        visual=["long straight or slightly curved line", "periodic bead texture",
                "distinct brightness from base metal"],
        confusable=["crease", "scratches"],
        negatives=["an abrasive scratch", "a fold crease"],
    ),
}

# 类名 -> lexicon 键。GC10 也有 "inclusion"，但成因/外观与 NEU 不同，需要按数据集切换。
ALIAS_BY_PROFILE = {
    "neu": {},
    "gc10": {"inclusion": "inclusion_gc10"},
}

# ---------------------------------------------------------------- 模板
# 模板越贴近工业检测语料越好；不要写 "a photo of a X" 这种通用句式堆量。
TEMPLATES = [
    "a metallographic surface image showing {desc}",
    "an industrial steel surface defect of {desc}",
    "a close-up inspection image of {desc} on rolled steel",
    "surface quality inspection photo: {desc}",
    "a grayscale microscope view of {desc}",
    "defect category {name}: {desc}",
]

# 否定式模板（歧义抑制）：作为额外负例文本，参与原型校准
NEG_TEMPLATE = "a clean steel surface without {neg}"


def _lex(name: str, profile: str = "neu") -> dict:
    key = ALIAS_BY_PROFILE.get(profile, {}).get(name, ALIAS_BY_PROFILE.get(profile, {}).get(
        name.replace("_gc10", ""), name))
    if key not in DEFECT_LEXICON:
        # 未知类（外部新缺陷）：退化为最简描述，保证脚本不崩
        return dict(name=name, forms=[name.replace("_", " ")],
                    causes=[], visual=[], confusable=[], negatives=[])
    return DEFECT_LEXICON[key]


def build_class_prompts(classes: list[str],
                        style: str = "full",
                        n_templates: int = 4,
                        profile: str = "neu") -> dict[str, list[str]]:
    """
    返回 {类名: [prompt, ...]}。

    profile: "neu" | "gc10"，用于解决两套数据里同名类（inclusion）语义不同的问题。

    style:
      "name"   —— 仅类名（对照组的弱 prompt，用于消融）
      "form"   —— 仅形态描述
      "full"   —— 形态 + 视觉属性（论文默认）
      "full+neg" —— full 再拼一条负例（最强，消融里验证歧义抑制的作用）
    """
    out: dict[str, list[str]] = {}
    for c in classes:
        lx = _lex(c, profile)
        forms = lx["forms"][:2] or [c.replace("_", " ")]
        if style == "name":
            out[c] = [f"a photo of {c.replace('_', ' ')}"]
            continue
        if style == "form":
            descs = list(forms)
        else:
            visual = lx["visual"][:2]
            causes = lx["causes"][:1]
            descs = list(forms)
            if visual:
                descs.append(f"{forms[0]}, characterized by {visual[0]}")
            if len(visual) > 1:
                descs.append(f"{forms[-1]}, characterized by {visual[1]}")
            elif causes:
                descs.append(f"{forms[0]}, caused by {causes[0]}")
        prompts = []
        for i, d in enumerate(descs[:max(n_templates, 2)]):
            t = TEMPLATES[i % len(TEMPLATES)]
            prompts.append(t.format(desc=d, name=c.replace("_", " ")))
        if style == "full+neg" and lx["negatives"]:
            prompts.append(NEG_TEMPLATE.format(neg=lx["negatives"][0]))
        out[c] = prompts
    return out


def build_negatives(classes: list[str], profile: str = "neu") -> dict[str, list[str]]:
    """每个类的易混类负例短语，供原型去相关（可选模块）。"""
    out = {}
    for c in classes:
        lx = _lex(c, profile)
        out[c] = [NEG_TEMPLATE.format(neg=n) for n in lx["negatives"]]
    return out


def dump_prompts(path, classes: list[str], style: str = "full", profile: str = "neu") -> None:
    import json
    from pathlib import Path
    p = build_class_prompts(classes, style=style, profile=profile)
    Path(path).write_text(json.dumps(p, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    from data.ov_split import NEU_VISIBLE, NEU_UNSEEN, GC10_VISIBLE, GC10_UNSEEN
    for tag, cls in [("NEU visible", NEU_VISIBLE), ("NEU unseen", NEU_UNSEEN),
                     ("GC10 visible", GC10_VISIBLE), ("GC10 unseen", GC10_UNSEEN)]:
        print(f"== {tag} ==")
        for c, ps in build_class_prompts(cls).items():
            print(f"  {c}: {len(ps)} prompts | e.g. {ps[0]}")
