"""固定 V4.8 样本分布，在独立目录中检查续训的验证收益。"""
from shared import *
from cache import groups,val,lanes
torch.manual_seed(48)
out=Path('steps_probe')
out.mkdir(exist_ok=False)
t=torch.load('language.pt',weights_only=True)
train=torch.stack([torch.stack([t[s] for s in g*34][:34]) for g in groups]).cuda()
valid=torch.stack([t[s] for s in val+lanes]).cuda()
a,n=data('A')
b,m=data('B')
c=torch.load('best.pt',map_location='cpu',weights_only=True)
net=Shared(c['n']).cuda()
net.load_state_dict(c['params'])
opt=torch.optim.AdamW(net.parameters(),lr=.00005)
for step in range(1001):
    if step%100==0:
        net.eval()
        with torch.no_grad():
            la,lb=[loss(net,[q[i] for q in b],valid[b[1][i]]) for i in (slice(None,m),slice(m,None))]
            y=b[1]
            w=net(b[0],valid[y],b[2])[2]
            mask=(y>=6)&(b[3][:,1].abs()>.2)
            err=(w-b[3][:,1]).abs()
            print(step,float((la+.4*lb).sum()),float(err[mask].mean()),int(mask.sum()),float(err[:m].mean()),flush=True)
    if step==1000:break
    net.train()
    ix=torch.cat([torch.randint(n,(80,)),torch.randint(n,len(a[1]),(32,))]).cuda()
    txt=train[a[1][ix],torch.randint(34,(112,)).cuda()]
    cost=loss(net,[q[ix] for q in a],txt).sum()
    opt.zero_grad()
    cost.backward()
    torch.nn.utils.clip_grad_norm_(net.parameters(),2.)
    opt.step()
torch.save(net.state_dict(),out/'last.pt')
