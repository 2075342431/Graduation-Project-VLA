"""冻结原版与旧 LoRA，复用上次闭环模式 6 和解码器。"""
import csv,sys,json,time,hashlib,io
from pathlib import Path
import numpy as np
from PIL import Image
from decode import decode
from v4_train import _setup_model, _sample_dict, r
out=Path(__file__).resolve().parent
def rows(name):
    return list(csv.DictReader((out/'v1.0'/name).open(encoding='utf-8-sig')))
val={s['file']:s for s in rows('val.csv')}
jobs=[j for j in rows('goals.csv') if j['split']=='val']
ck=Path('v4_real/result_ab_holdout/best.pt')
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
assert sha(ck)=='ad30d65b7d5e8b4a467fec1df7260f5602fddfe91b8f331c61f51826a3a28c23'
torch=r.torch
torch.manual_seed(0)
w=torch.load(ck,map_location='cpu',weights_only=True)
_,mods,_,model,vla,head,projector,device,patches,tokenizer,processor=_setup_model(w['rank'])
for module in (mods,vla,head,projector):
    module.eval().requires_grad_(False)
assert all(not p.requires_grad for m in [mods,vla,head,projector] for p in m.parameters())
assert all(not torch.count_nonzero(p) for name,p in mods.state_dict().items() if '.1.weight' in name)
@torch.inference_mode()
def predict(cur,goal,instr):
    np.random.seed(0)
    batch=model.data_transformer_omnivla(cur,instr,goal,np.zeros(4,dtype=np.float32),r.PurePromptBuilder,tokenizer,processor)
    a,mode=model.run_forward_pass(vla,head,None,projector,batch,tokenizer,device,True,False,False,patches,False)
    y=a.float().cpu().numpy().reshape(8,4)
    assert int(mode.item())==6 and np.isfinite(y).all()
    return y
for group in ('base','lora'):
    if group=='lora':mods.load_state_dict(w['mods'],strict=True)
    folder=out/group
    folder.mkdir(exist_ok=True)
    start=time.time()
    for i,j in enumerate(jobs):
        path=folder/(j['file'][:-4]+'_'+j['goal']+'.json')
        if path.exists():continue
        item=_sample_dict(Path(val[j['file']]['path']))
        jpg=out/'targets'/j['jpg']
        assert sha(jpg)==j['target_sha256']
        with Image.open(jpg) as im:goal=im.convert('RGB')
        if j['goal']=='short':assert goal.tobytes()==item['target'].tobytes()
        pred=predict(item['current'],goal,item['instruction'])
        real=item['actions']
        result=dict(**j,model=group,truth=real.tolist(),pred=pred.tolist(),decoder=decode(pred),oracle=decode(real))
        tmp=path.with_suffix('.tmp')
        tmp.write_text(json.dumps(result,allow_nan=False))
        tmp.rename(path)
        if i%100==0 or i+1==len(jobs):print(group,i+1,len(jobs),round(time.time()-start,1),result['decoder'])
    assert len(list(folder.glob('*.json')))==len(jobs)
print('complete',len(jobs)*2,'peak GiB',torch.cuda.max_memory_allocated()/2**30)
