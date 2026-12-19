import json
from collections import Counter
from pathlib import Path

SRC=Path(r"datasets")
OV=Path("datasets/OV")

def classes_of(lp:Path):
    s=set()
    for ln in lp.read_text(errors="ignore").splitlines():
        if ln.strip(): s.add(int(ln.split()[0]))
    return s

for ds,pre in (("NEU-DET_cv","neu"),("GC10-DET_cv","gc10")):
    print(f"\n########## {ds} ##########")
    for k in range(5):
        v=OV/f"{pre}_fold{k}"; s=SRC/ds/f"fold{k}"
        meta=json.loads((v/"ov_meta.json").read_text(encoding="utf-8"))
        cls_all=meta.get("classes") or meta.get("all_classes") or []
        nvis=len(meta["visible"]); nall=len(cls_all) if cls_all else nvis+len(meta["unseen"])
        # 源 test 图片 -> 属于可见/未见（原始 0..5 索引；<nvis 即可见，需按 meta 的映射）
        vis_idx=set(meta.get("visible_idx", range(nvis)))
        pure_v=pure_u=mix=0; mix_boxes_v=mix_boxes_u=0
        for ip in sorted((s/"images"/"test").glob("*")):
            lp=s/"labels"/"test"/(ip.stem+".txt")
            if not lp.exists(): continue
            cs=classes_of(lp)
            hv=bool(cs & vis_idx); hu=bool(cs - vis_idx)
            if hv and hu:
                mix+=1
                for ln in lp.read_text(errors="ignore").splitlines():
                    if ln.strip():
                        c=int(ln.split()[0])
                        if c in vis_idx: mix_boxes_v+=1
                        else: mix_boxes_u+=1
            elif hv: pure_v+=1
            else: pure_u+=1
        tv=len(list((v/"images"/"test_vis").glob("*")))
        tu=len(list((v/"images"/"test_unseen").glob("*")))
        print(f" fold{k}: 源test 纯可见={pure_v} 纯未见={pure_u} 混合={mix} | "
              f"现视图 test_vis={tv} test_unseen={tu} | 混合图框数 可见={mix_boxes_v} 未见={mix_boxes_u}")
        print(f"        修后(test_vis 只留纯可见) 应为 test_vis={pure_v} test_unseen={pure_u+mix} 合计={pure_v+pure_u+mix} (源{len(list((s/'images'/'test').glob('*')))})")
