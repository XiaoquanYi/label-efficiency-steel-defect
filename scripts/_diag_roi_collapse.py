import sys; sys.path.insert(0,".")
import torch, yaml, torch.nn.functional as F
from torchvision.ops import roi_align
from models.freq_decoupled import FreqDecoupledDetector
from student_detector.vl_align_branch import ROIAligner
from data.dataset import build_loader

cfg=yaml.safe_load(open("configs/ov_neu_drd2.yaml",encoding="utf-8").read())
dev=torch.device("cuda")
names=cfg["data"]["names"]; uns=cfg["data"]["unseen_names"]
m=FreqDecoupledDetector(nc=len(names),cfg=cfg["model"]["cfg"],pretrained=None,hf_width=32,use_hf=True,gate_mode="class").to(dev)
ck=torch.load("runs/ov_neu_tfeat_s0/best.pt",map_location="cpu",weights_only=False)
m.load_state_dict(ck["model"],strict=False); m.eval()
ch=next(v.shape[1] for k,v in ck["roi_align"].items() if k.endswith("0.weight"))
ra=ROIAligner(in_ch=ch,out_dim=512).to(dev); ra.load_state_dict(ck["roi_align"]); ra.eval()

# 关键：这个 ckpt 的 test_unseen 视图 + 可见类裁剪，看 ROI 嵌入分布
fold="datasets/OV/neu_fold0"
_,ld=build_loader(fold,"test_unseen",640,len(uns),8,0,shuffle=False,mosaic=0.0)
embs=[]; labs=[]
with torch.no_grad():
    for b in ld:
        img=b["img"].to(dev); out=m(img)
        feat=getattr(m,'_p3',None)
        g=b["bboxes"].to(dev); bi=b["batch_idx"].to(dev)
        rois=[]
        for i in range(img.shape[0]):
            mm=bi==i
            if mm.sum()==0: continue
            bb=g[mm]; sc=torch.tensor([feat.shape[3],feat.shape[2]]*2,device=dev,dtype=bb.dtype)
            rois.append(torch.cat([torch.full((bb.shape[0],1),float(i),device=dev),bb*sc],1))
        if not rois: continue
        pooled=roi_align(feat.float(),torch.cat(rois,0),output_size=1,spatial_scale=1.0,aligned=True).flatten(1)
        embs.append(F.normalize(ra.proj(pooled),dim=-1)); labs.append(b["cls"].to(dev))
        if len(torch.cat(embs))>400: break
E=torch.cat(embs); L=torch.cat(labs)
S=E@E.t(); n=S.shape[0]; off=~torch.eye(n,dtype=torch.bool,device=dev)
print(f"[ROI 嵌入] n={n}  平均成对余弦(raw)={S[off].mean():.4f}")
for c in range(len(uns)):
    mm=L==c
    if mm.sum()>1:
        Sc=S[mm][:,mm]; off2=~torch.eye(int(mm.sum()),dtype=torch.bool,device=dev)
        print(f"  未类 {uns[c]:<14} n={int(mm.sum()):<3} 类内平均余弦={Sc[off2].mean():.4f}")
# 类中心两两余弦
cen=torch.stack([F.normalize(E[L==c].mean(0),dim=-1) if (L==c).sum()>0 else torch.zeros(512,device=dev) for c in range(len(uns))])
C=cen@cen.t()
print("[类中心两两余弦]", [[round(float(C[i,j]),3) for j in range(len(uns))] for i in range(len(uns))])



