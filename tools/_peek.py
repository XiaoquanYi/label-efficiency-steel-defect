import json,glob
for p in sorted(glob.glob("runs/ov_neu_f0_s*/ov_eval.json")):
    d=json.load(open(p,encoding="utf-8"))
    print("\n==",p)
    ks=d["known_classification"]; zs=d["zero_shot_student"]; zt=d["zero_shot_teacher"]
    print(" known_cls:", {k:(round(v,4) if isinstance(v,float) else v) for k,v in ks.items() if not isinstance(v,list)})
    print(" zs_student:", {k:(round(v,4) if isinstance(v,float) else v) for k,v in zs.items() if not isinstance(v,list)})
    print(" zs_teacher:", {k:(round(v,4) if isinstance(v,float) else v) for k,v in zt.items() if not isinstance(v,list)})
