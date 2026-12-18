import torch
from torch import nn
class LowRank(nn.Module):
 def __init__(self,m,rank=8):
    super().__init__()
    self.base=m
    self.A=nn.Linear(m.in_features,rank,bias=False,device=m.weight.device,dtype=torch.float32)
    self.B=nn.Linear(rank,m.out_features,bias=False,device=m.weight.device,dtype=torch.float32)
    nn.init.zeros_(self.B.weight)
 def forward(self,x):
    return self.base(x)+self.B(self.A(x.float())).to(x.dtype)*2
def attach(vla,head,rank=8):
    layers=vla.language_model.model.layers
    mods=nn.ModuleDict()
    for i,l in enumerate(layers[-4:]):
        for key in ('q_proj','v_proj'):
            obj=l.self_attn
            module=LowRank(getattr(obj,key),rank=rank)
            setattr(obj,key,module)
            mods[f'l{i}_{key}']=nn.ModuleList([module.A,module.B])
    for key in ['fc1','fc2']:
        obj=head.model
        module=LowRank(getattr(obj,key),rank=rank);setattr(obj,key,module)
        mods[key]=nn.ModuleList([module.A,module.B])
    return mods
