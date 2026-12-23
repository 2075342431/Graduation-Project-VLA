from load import r,root
import torch,json,inspect,textwrap,random,math,sys
import numpy as np
from PIL import Image
from adapters import attach
from data import dataset
torch.manual_seed(72)
rng=random.Random(72)
out=__import__('pathlib').Path(open('experts').read().strip())
samples=dataset(out)
(out/'split.json').write_text(json.dumps(samples))
train=[s for s in samples if not s['val']]
val=[s for s in samples if s['val']]
assert train and val and not ({s['episode'] for s in train}&{s['episode'] for s in val})
print('train',len(train),'validation',len(val))
r.satellite=r.pose_goal=False
cfg=r.InferenceConfig()
cfg.vla_path=str(root/'omnivla-original')
vla,head,projector,device,patches,tokenizer,processor=r.define_model(cfg)
for obj in (vla,head,projector):obj.eval().requires_grad_(False)
mods=attach(vla,head)
print('LoRA',sum(p.numel() for p in mods.parameters()))
blank=Image.new('RGB',(224,224))
model=r.Inference('.', 'xxxx',None,0,blank,tokenizer,processor)
source=textwrap.dedent(inspect.getsource(r.Inference.run_forward_pass))
assert source.count('torch.no_grad()')==2
exec(source.replace('torch.no_grad()', '__import__("contextlib").nullcontext()'),r.__dict__)
def forward(s):
    r.lan_prompt=s['lang'];r.image_goal=not s['lang']
    with Image.open(s['current']) as im,Image.open(s['target']) as goal:
        batch=model.data_transformer_omnivla(im.convert('RGB'),s['cmd'] if s['lang'] else 'xxxx',blank if s['lang'] else goal.convert('RGB'),np.zeros(4),r.PurePromptBuilder,tokenizer,processor)
    a,_=r.run_forward_pass(model,vla,head,None,projector,batch,tokenizer,device,True,False,False,patches,False,mode='train')
    y=torch.tensor(s['labels'],device=device)
    err=a[0].float()-y
    loss=(err.abs()*torch.tensor([1,2,.25,.5],device=device)).mean()
    return loss,(err[:,:2].norm(dim=-1)*.1).mean().item()
opt=torch.optim.AdamW(mods.parameters(),lr=4e-5)
best=float('inf')
for epoch in range(5):
    rng.shuffle(train)
    total=0
    opt.zero_grad()
    if epoch:
        for j,s in enumerate(train):
            loss,ade=forward(s)
            (loss/8).backward()
            total+=loss.item()
            if j%8==7 or j+1==len(train):
                torch.nn.utils.clip_grad_norm_(mods.parameters(),1,error_if_nonfinite=True)
                opt.step();opt.zero_grad()
            if j%100==0:print(epoch,j,loss.item(),flush=True)
    with torch.no_grad():
        scores=np.mean([(l.item(),a) for l,a in map(forward,val)],axis=0)
    row=dict(epoch=epoch,train=total/len(train) if epoch else None,val=scores[0],ade=scores[1])
    print(row,flush=True)
    if scores[1]<best:
        best=scores[1]
        torch.save(mods.state_dict(),out/'best.pt')
    if epoch:torch.save(mods.state_dict(),out/'last.pt')
    with (out/'metrics.jsonl').open('a') as f:print(json.dumps(row),file=f)
