import sys; sys.path.insert(0, ".")
import torch, yaml
from loss.vl_distill_loss import VLDistillLoss
cfg = yaml.safe_load(open("configs/ov_neu_drd.yaml", encoding="utf-8").read())
c = VLDistillLoss(cfg, nc=3, teacher_dim=512)
print("w_center", c.w_center, "w_disc", c.w_disc, "w_feat", c.w_feat)
s = torch.randn(16, 512, requires_grad=True)
t = torch.randn(16, 512)
y = torch.randint(0, 3, (16,))
L, items = c.residual_terms(s, t, y)
print("L", float(L), items)
