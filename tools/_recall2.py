import sys; sys.path.insert(0,".")
import torch, yaml
from torchvision.ops import nms, box_iou
from baselines.eval_ours_fewshot_det import extract
from data.dataset import build_loader
from models.freq_decoupled import FreqDecoupledDetector

cfg=yaml.safe_load(open("configs/agn_neu.yaml",encoding="utf-8").read())
dev=torch.device("cuda"); imgsz=640
uns=cfg["data"]["unseen_names"]
m=FreqDecoupledDetector(nc=1,cfg=cfg["model"]["cfg"],pretrained=None,
    hf_width=int(cfg["model"].get("hf_width",32)),use_hf=True,gate_mode="class").to(dev)
ck=torch.load("runs/agn_neu_f0_s0/best.pt",map_location="cpu",weights_only=False)
m.load_state_dict(ck["model"],strict=False); m.eval()
_,ld=build_loader("datasets/OV/neu_fold0","test_unseen",imgsz,len(uns),8,0,shuffle=False,mosaic=0.0)
recs=extract(m,None,ld,dev,imgsz)
for conf in (0.001,0.005,0.01,0.05):
    tot=0; hit=0; per=[0,0,0]; pn=[0,0,0]; nbox=0
    with torch.no_grad():
        for r in recs:
            k=r["score"]>conf; bx=r["boxes"][k]; sc=r["score"][k]
            if len(bx): bx=bx[nms(bx,sc,0.7)]
            nbox+=len(bx)
            g=r["gt_boxes"]; gc=r["gt_cls"]
            for j in range(len(g)):
                pn[int(gc[j])]+=1; tot+=1
                if len(bx)==0: continue
                if float(box_iou(bx,g[j:j+1])[:,0].max())>=0.5: hit+=1; per[int(gc[j])]+=1
    print(f"conf={conf:<6} recall@0.5={hit/max(tot,1):.4f} 逐类={[round(per[i]/max(pn[i],1),3) for i in range(3)]} 框/图={nbox/len(recs):.1f} n_gt={tot}")

