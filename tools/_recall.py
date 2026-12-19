import sys; sys.path.insert(0,".")
import torch, yaml
from pathlib import Path
from torchvision.ops import nms, box_iou
from baselines.eval_ours_fewshot_det import extract
from data.dataset import build_loader
from models.freq_decoupled import FreqDecoupledDetector
from student_detector.vl_align_branch import VLAlignBranch
from teacher_model.siglip_teacher import VLTeacher

cfg=yaml.safe_load(open("configs/ov_neu.yaml",encoding="utf-8").read())
uns=cfg["data"]["unseen_names"]; vis=cfg["data"]["names"]; imgsz=640; dev=torch.device("cuda")
m=FreqDecoupledDetector(nc=len(vis),cfg=cfg["model"]["cfg"],pretrained=None,hf_width=32,use_hf=True,gate_mode="class").to(dev)
ck=torch.load("runs/ov_neu_drd_s0/best.pt",map_location="cpu",weights_only=False); m.load_state_dict(ck["model"],strict=False); m.eval()
align=VLAlignBranch(in_dim=128,out_dim=512).to(dev); align.load_state_dict(ck["align"]); align.eval()
_,ld=build_loader("datasets/OV/neu_fold0","test_unseen",imgsz,len(uns),16,4,shuffle=False,mosaic=0.0)
recs=extract(m,align,ld,dev,imgsz)
for conf in (0.001,0.005,0.01,0.02,0.05):
    tot=hit=0; per=[0,0,0]; pern=[0,0,0]
    for r in recs:
        keep=r["score"]>conf; bx=r["boxes"][keep]
        if len(bx): bx=bx[nms(bx,r["score"][keep],0.7)]
        g=r["gt_boxes"]; gc=r["gt_cls"]
        if len(g)==0: continue
        for j in range(len(g)):
            pern[int(gc[j])]+=1
            tot+=1
            if len(bx)==0: continue
            iou=box_iou(bx,g[j:j+1])[:,0]
            if float(iou.max())>=0.5:
                hit+=1; per[int(gc[j])]+=1
    print(f"conf={conf:<6} 候选框召回@IoU.5 = {hit/max(tot,1):.4f}  逐类={[round(per[i]/max(pern[i],1),3) for i in range(3)]}  n_gt={tot}")
