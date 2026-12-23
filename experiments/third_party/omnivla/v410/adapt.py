from shared import *
from audit import audit
from cache import Encoder,lanes
import gc
rows=[audit(f) for f in sorted(Path('raw').glob('G*.npz'))]
assert len(rows)==48
Path('manifest.json').write_text(json.dumps(rows))
enc=Encoder()
for row in rows:
 if row['status']!='success':continue
 f=Path('features')/(row['id']+'.pt')
 if not f.exists():
    images=np.load('raw/'+row['id']+'.npz')['frames'][:,:3].reshape(-1,224,224,3)
    torch.save(torch.cat([enc.image(x) for x in np.array_split(images,(len(images)+11)//12)]).view(-1,3,2,2176,3),f)
del enc
gc.collect();torch.cuda.empty_cache()
torch.manual_seed(411)
base=torch.load('../final/best.pt',map_location='cpu',weights_only=True)
net=Shared(base['n']).cuda();net.load_state_dict(base['params'])
for layer in [net.lang,net.speed]:layer.requires_grad_(False)
t=torch.stack([torch.load('language.pt',weights_only=True)[s] for s in lanes]).cuda()
z,_=data('G')
n=len(z[1]);m=sum(r['n'] for r in rows if r['status']=='success' and r['id']<'G036')
print('split',m,n-m)
assert m>500 and n-m>120
a,_=data('A');b,_=data('B')
def calc(q,i):return loss(net,[x[i] for x in q],t[q[1][i]-4]).sum()
opt=torch.optim.AdamW(net.parameters(),lr=.0002)
best=float('inf')
for step in range(1501):
 if step%50==0:
    net.eval()
    with torch.no_grad():
        x=float(calc(z,slice(m,None)));y=float(calc(b,slice(0,1250)));score=x+y
        print(step,x,y,score)
        if score<best:
            chosen=step;best=score
            torch.save(dict(step=step,n=base['n'],params=net.state_dict()),'best.pt')
        if step-chosen>=400:break
 net.train()
 cost=calc(z,torch.randint(m,(64,)))+calc(a,torch.randint(5179,(64,)))
 opt.zero_grad();cost.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),2);opt.step()
print('chosen',chosen)
