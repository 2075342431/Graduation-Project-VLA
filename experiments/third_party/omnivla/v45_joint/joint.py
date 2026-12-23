import torch, json, numpy as np
from torch import nn
from torch.nn import functional as F

def inputs(z,lang,state,remain):
    n=len(z)
    front=z[:,0]
    hist=[F.pad(front,(0,0,0,0,0,0,i,0))[:n] for i in (1,2)]
    visual=torch.cat([z,torch.stack(hist,1)],1)
    return visual,lang.expand(n,-1),state.float(),remain.float().view(-1,1)

class Joint(nn.Module):
 def __init__(self,dim):
    super().__init__()
    self.visual=nn.Sequential(nn.Linear(2176,32),nn.LayerNorm(32),nn.SiLU())
    self.text=nn.Sequential(nn.Linear(dim,32),nn.Tanh())
    self.fuse=nn.Sequential(nn.Linear(5*6*32+32+3,192),nn.LayerNorm(192),nn.SiLU(),nn.Dropout(.12),nn.Linear(192,96),nn.SiLU())
    self.path=nn.Linear(96+1,40)
    self.steer=nn.Linear(96,1)
    self.brake=nn.Sequential(nn.Linear(4,48),nn.SiLU(),nn.Linear(48,32),nn.SiLU(),nn.Linear(32,3))
 def forward(self,x,lang,state,remain):
    x=x.float().transpose(-1,-2)
    x=F.normalize(x,dim=-1)*45
    vis=self.visual(x).flatten(1)
    txt=self.text(F.normalize(lang,dim=-1)*20)
    feat=self.fuse(torch.cat([vis,txt,state*4],1))
    q=remain.clamp(-.5,2.)
    path=self.path(torch.cat([feat,q*4],1)).reshape(-1,8,5)
    speed,stop,end=self.brake(torch.cat([q*5,(q-.15)*12,state[:,:2]],1)).unbind(1)
    return path,self.steer(feat).flatten(),speed,stop,end

def dataset(split,text):
    batches=[]
    for r in map(json.loads,open('manifest.jsonl')):
        if r['split']!=split:continue
        name=r['id']
        a=np.load('labels/'+name+'.npz')
        z=torch.load('features/'+name+'.pt',weights_only=True)
        state=torch.tensor(np.c_[a['state'],np.load('labels/'+name+'.yaw.npy')])
        x=inputs(z,text[r['instruction']],state,torch.tensor(a['remaining']))
        batches.append((*x,*(torch.tensor(a[k]).float() for k in ('target','mask','cmd','stop','complete'))))
    return [torch.cat(parts).cuda() for parts in zip(*batches)]

def loss(net,b):
    path,w,v,s,e=net(*b[:4])
    gt,mask,cmd,stop,end=b[4:]
    traj=((path-gt).abs()*mask.unsqueeze(-1)).sum()/(mask.sum()*5)
    steer=((w-cmd[:,1]).abs()*(1+4*cmd[:,1].abs())).mean()
    speed=(v-cmd[:,0]).abs().mean()
    return torch.stack([traj,steer*3,speed,F.binary_cross_entropy_with_logits(s,stop)*.2,F.binary_cross_entropy_with_logits(e,end)*.05])

if __name__=='__main__':
    torch.manual_seed(45)
    text=torch.load('text.pt',weights_only=True)
    train,val=[dataset(s,text) for s in ('train','val')]
    assert len(text)==4
    print('train/val',len(train[0]),len(val[0]),list(text))
    dim=train[1].size(1)
    net=Joint(dim).cuda()
    opt=torch.optim.AdamW(net.parameters(),lr=.001)
    sch=torch.optim.lr_scheduler.CosineAnnealingLR(opt,4000,eta_min=.00006)
    best=float('inf')
    for step in range(1,4001):
        net.train()
        idx=torch.randint(len(train[0]),(96,),device='cuda')
        parts=loss(net,[a[idx] for a in train])
        opt.zero_grad()
        parts.sum().backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(),2.)
        opt.step()
        sch.step()
        if step%100==0:
            net.eval()
            with torch.no_grad():
                l=loss(net,val)
                path,w,v,s,e=net(*val[:4])
                score=l.sum().item()
                print(step,score,l.tolist(),'stop_errors',int(((s>0)!=val[-2].bool()).sum()))
                if score<best:
                    best=score
                    torch.save(dict(model=net.state_dict(),step=step,dim=dim,score=score),'best.pt')
                    np.savez('validation.npz',path=path.cpu(),w=w.cpu(),v=v.cpu(),stop=s.sigmoid().cpu(),end=e.sigmoid().cpu(),cmd=val[6].cpu(),truth=val[7].cpu())
