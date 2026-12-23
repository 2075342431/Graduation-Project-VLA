import torch,numpy as np
from torch import nn
from torch.nn import functional as F
from pathlib import Path
torch.manual_seed(46)
torch.set_num_threads(2)
def vision(z):
 f=z[:,0]
 return torch.cat([z,*[F.pad(f,(0,0,i,0))[:len(z),None] for i in (1,2)]],1).float()
class Model(nn.Module):
 def __init__(self,n):
    super().__init__()
    self.intent=nn.Linear(n,4)
    self.image=nn.Sequential(nn.Linear(2176,8),nn.Tanh())
    self.policy=nn.Sequential(nn.Linear(48,80),nn.SiLU(),nn.Linear(80,64),nn.SiLU(),nn.Linear(64,6))
 def forward(self,x,z,state):
    logits=self.intent(x*24)
    im=self.image(F.normalize(z,dim=-1)).flatten(1)
    h=self.policy(torch.cat([logits.softmax(1)*4,im,state*4],1))
    return logits,h
def actions(y,c):return torch.where(c[:,0]==0,3,torch.where((c[:,0]<.23)&(y<2),4+y,y))
def data(split):
 rows=[]
 for p in sorted(Path().glob(split+'??.pt')):
    a=np.load(p.with_suffix('.npz'))
    z=vision(torch.load(p,weights_only=True))
    assert a['peak']<=.01 and len(z)==len(a['cmd'])
    rows.append((torch.full((len(z),),int(p.stem[-1])),z,torch.Tensor(a['state']),torch.Tensor(a['cmd'])))
 return [torch.cat(x) for x in zip(*rows)]
if __name__=='__main__':
 t=torch.load('texts.pt',weights_only=True)
 train,val=data('A'),data('B')
 print(len(train[0]),len(val[0]))
 net=Model(t.size(1))
 opt=torch.optim.AdamW(net.parameters(),lr=.003)
 best=1e6
 for step in range(1,1601):
    ix=torch.randint(len(train[0]),(64,))
    y,z,s,c=[a[ix] for a in train]
    logits,h=net(t[y*30+torch.randint(30,y.shape)],z,s)
    loss=F.cross_entropy(logits,y)+F.cross_entropy(h,actions(y,c))
    opt.zero_grad();loss.backward();opt.step()
    if step%100==0:
        with torch.no_grad():
            y,z,s,c=val
            logits,h=net(t[120+y],z,s)
            gt=actions(y,c)
            score=(F.cross_entropy(logits,y)+F.cross_entropy(h,gt)).item()
            print(step,score,int((h.argmax(1)!=gt).sum()),logits.argmax(1).unique())
            if score<best:
                torch.save(dict(step=step,params=net.state_dict(),n=t.size(1)),'best.pt')
                best=score
