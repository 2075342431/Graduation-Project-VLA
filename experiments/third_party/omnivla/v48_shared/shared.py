import torch,numpy as np,json
from torch import nn
from torch.nn import functional as F
from pathlib import Path

def history(z):
    f=z[:,0]
    return torch.cat([z,*[F.pad(f,(0,0,0,0,0,0,i,0))[:len(z),None] for i in (1,2)]],1)

class Shared(nn.Module):
    def __init__(self,n):
        super().__init__()
        self.lang=nn.Linear(n,8)
        self.vis=nn.Sequential(nn.Linear(2176,32),nn.LayerNorm(32),nn.SiLU())
        self.fuse=nn.Sequential(nn.Linear(972,192),nn.LayerNorm(192),nn.SiLU(),nn.Dropout(.1),nn.Linear(192,96),nn.SiLU())
        self.path=nn.Linear(96,40)
        self.turn=nn.Linear(96,1)
        self.speed=nn.Sequential(nn.Linear(12,64),nn.SiLU(),nn.Linear(64,48),nn.SiLU(),nn.Linear(48,2))
    def forward(self,x,text,state):
        intent=self.lang(text*24)
        emb=self.vis(F.normalize(x.float().transpose(-1,-2),dim=-1)*45).flatten(1)
        ctx=torch.cat((intent.softmax(1)*5,state*4),1)
        y=self.fuse(torch.cat((emb,ctx),1))
        v,s=self.speed(ctx).unbind(1)
        return intent,self.path(y).reshape(-1,8,5),self.turn(y).flatten(),v,s

def data(split):
    from cache import lanes
    base=Path('../v45_joint_1222')
    rows=[]
    for r in map(json.loads,open(base/'manifest.jsonl')):
        name=r['id']
        if name[0]!=split:continue
        a=np.load(base/'labels'/f'{name}.npz')
        st=np.c_[a['state'],np.load(base/'labels'/f'{name}.yaw.npy'),a['remaining'].clip(-.5,2)]
        z=torch.load(base/'features'/f'{name}.pt',weights_only=True)
        rows.append((history(z),torch.full((len(z),),4+lanes.index(r['instruction'])),torch.Tensor(st),torch.Tensor(a['cmd']),torch.Tensor(a['target']),torch.Tensor(a['mask'])))
    n=sum(len(r[0]) for r in rows)
    for file in sorted(Path().glob(split+'??.pt')):
        a=np.load(Path('../v46_lang_1222')/file.with_suffix('.npz'))
        assert str(a['status'])=='success'
        z=torch.load(file,weights_only=True)
        track=a['track']
        ix=np.arange(len(z))*30
        future=ix[:,None]+24*np.arange(1,9)
        mask=future<len(track)
        xyz=track[future.clip(max=len(track)-1)]
        x,y,h=(xyz[:,:,1:4]-track[ix,None,1:4]).transpose(2,0,1)
        co=np.cos(track[ix,3:4]);si=np.sin(track[ix,3:4])
        gt=np.stack([x*co+y*si,y*co-x*si,np.cos(h),np.sin(h),xyz[:,:,4]],2)
        rows.append((history(z),torch.full((len(z),),int(file.stem[-1])),torch.Tensor(a['state']),torch.Tensor(a['cmd']),torch.Tensor(gt),torch.Tensor(mask)))
    return [torch.cat(q).cuda() for q in zip(*rows)],n

def loss(net,b,txt):
    x,y,state,cmd,target,mask=b
    logits,path,w,v,s=net(x,txt,state)
    traj=((path-target).abs()*mask.unsqueeze(-1)).sum()/(5*mask.sum())
    return torch.stack([F.cross_entropy(logits,y),traj,3*((w-cmd[:,1]).abs()*(1+cmd[:,1].abs()*4)).mean(),(v-cmd[:,0]).abs().mean(),F.binary_cross_entropy_with_logits(s,(cmd[:,0]<.001).float())*.25])

if __name__=='__main__':
    from cache import groups,val,lanes
    torch.manual_seed(48)
    t=torch.load('language.pt',weights_only=True)
    train=torch.stack([torch.stack([t[s] for s in g*34][:34]) for g in groups]).cuda()
    valid=torch.stack([t[s] for s in val+lanes]).cuda()
    a,n=data('A'); b,m=data('B')
    print(n,len(a[1]),m,len(b[1]))
    assert (n,len(a[1]),m,len(b[1]))==(5179,5531,1250,1338)
    net=Shared(train.size(-1)).cuda()
    opt=torch.optim.AdamW(net.parameters(),lr=.0015)
    sch=torch.optim.lr_scheduler.CosineAnnealingLR(opt,4000,eta_min=.00005)
    best=1e6
    for step in range(1,4001):
        net.train()
        ix=torch.cat([torch.randint(n,(80,)),torch.randint(n,len(a[1]),(32,))]).cuda()
        txt=train[a[1][ix],torch.randint(34,(112,)).cuda()]
        cost=loss(net,[q[ix] for q in a],txt).sum()
        opt.zero_grad()
        cost.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(),2.)
        opt.step();sch.step()
        if step%100==0:
            net.eval()
            with torch.no_grad():
                la,lb=[loss(net,[q[i] for q in b],valid[b[1][i]]) for i in (slice(None,m),slice(m,None))]
                score=float((la+.4*lb).sum())
                print(step,score,la.tolist(),lb.tolist())
                if score<best:
                    best=score
                    torch.save(dict(step=step,n=train.size(-1),params=net.state_dict()),'best.pt')
