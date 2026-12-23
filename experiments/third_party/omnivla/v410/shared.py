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
    base=Path('../../v45_joint_1222')
    rows=[]
    for r in map(json.loads,open(base/'manifest.jsonl')):
        name=r['id']
        if name[0]!=split:continue
        a=np.load(base/'labels'/f'{name}.npz')
        st=np.c_[a['state'],np.load(base/'labels'/f'{name}.yaw.npy'),a['remaining'].clip(-.5,2)]
        z=torch.load(base/'features'/f'{name}.pt',weights_only=True)
        rows.append((history(z),torch.full((len(z),),4+lanes.index(r['instruction'])),torch.Tensor(st),torch.Tensor(a['cmd']),torch.Tensor(a['target']),torch.Tensor(a['mask'])))
    n=sum(len(r[0]) for r in rows)
    old=sorted(Path().glob(split+'??.pt'))
    assert split=='G' or len(old)==(32 if split=='A' else 8)
    for file in old+sorted(Path('features').glob(split+'*.pt')):
        new=file.parent.name=='features'
        a=np.load(Path('raw' if new else '../../v46_lang_1222')/(file.stem+'.npz'))
        label=json.loads(str(a['job']))['label'] if new else int(file.stem[-1])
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
        rows.append((history(z),torch.full((len(z),),label),torch.Tensor(a['state']),torch.Tensor(a['cmd']),torch.Tensor(gt),torch.Tensor(mask)))
    return [torch.cat(q).cuda() for q in zip(*rows)],n

def loss(net,b,txt):
    x,y,state,cmd,target,mask=b
    logits,path,w,v,s=net(x,txt,state)
    traj=((path-target).abs()*mask.unsqueeze(-1)).sum()/(5*mask.sum())
    heading=((path[:,:,2:4].diff(dim=1)-target[:,:,2:4].diff(dim=1)).abs().sum(-1)*mask[:,1:]).sum()/mask[:,1:].sum().clamp_min(1)
    curve=((w/v.detach().clamp_min(.25)-cmd[:,1]/cmd[:,0].clamp_min(.25)).abs()*(cmd[:,0]>.2)).mean()
    return torch.stack([F.cross_entropy(logits,y),traj,3*((w-cmd[:,1]).abs()*(1+cmd[:,1].abs()*4)).mean(),(v-cmd[:,0]).abs().mean(),F.binary_cross_entropy_with_logits(s,(cmd[:,0]<.001).float())*.25,heading*.35,curve*.18])

if __name__=='__main__':
    from cache import groups,val,lanes,probes,test
    torch.manual_seed(49)
    t=torch.load('language.pt',weights_only=True)
    train=torch.stack([torch.stack([t[g[i%len(g)]] for i in range(128)]) for g in groups]).cuda()
    valid=torch.stack([t[s] for s in val+lanes]).cuda()
    a,n=data('A'); b,m=data('B')
    print(n,len(a[1]),m,len(b[1]),list(map(len,groups)))
    assert len(a[1])+len(b[1])==6869+sum(r['n'] for r in json.load(open('manifest.json')) if r['status']=='success')
    net=Shared(train.size(-1)).cuda()
    net.load_state_dict(torch.load('../v48_shared_1222/best.pt',map_location='cpu',weights_only=True)['params'])
    opt=torch.optim.AdamW(net.parameters(),lr=.00055)
    sch=torch.optim.lr_scheduler.CosineAnnealingLR(opt,10000,eta_min=.00003)
    best=1e6
    def sets(b):
        y=b[1];w=b[3][:,1]
        return [q.nonzero().flatten() for q in (y>=4,y<4,(y>=6)&(w>.13),(y>=6)&(w<-.13),y==3)]
    pools=sets(a);checks=sets(b)
    print([len(x) for x in pools],[len(x) for x in checks])
    for step in range(1,10001):
        net.train()
        ix=torch.cat([p[torch.randint(len(p),(k,),device='cuda')] for p,k in zip(pools,[72,32,16,16,8])])
        txt=train[a[1][ix],torch.randint(128,(len(ix),),device='cuda')]
        cost=loss(net,[q[ix] for q in a],txt).sum()
        opt.zero_grad()
        cost.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(),2.)
        opt.step();sch.step()
        if step%250==0:
            net.eval()
            with torch.no_grad():
                losses=[loss(net,[q[i] for q in b],valid[b[1][i]]) for i in checks]
                score=sum(float(l.sum())*k for l,k in zip(losses,[1,.4,.15,.15,.15]))
                print(step,score,[round(float(l.sum()),6) for l in losses])
                if score<best:
                    best=score;chosen=step
                    torch.save(dict(step=step,n=train.size(-1),params=net.state_dict()),'best.pt')
                if step>=2500 and step-chosen>=2000:break
    net.load_state_dict(torch.load('best.pt',weights_only=True)['params'])
    result=[]
    for name,items in [('diagnostic',probes),('regression',list(zip(*test)))]:
        for i,g in enumerate(items):
            for s in g:
                result.append([name,s,i,int(net.lang(t[s].cuda()*24).argmax())])
    Path('language.json').write_text(json.dumps(result,ensure_ascii=False))
    print('chosen',chosen,best,[r for r in result if r[2]!=r[3]])
