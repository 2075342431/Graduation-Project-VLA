"""只读推理。A 组判断输入路径，B 组逐样本、逐阶段断点写出默认结果。

输出目录就是本文件所在的实验目录。运行时工作目录为 data/omnivla，
从该处加载原版模型、训练适配层及冻结权重。数据只读取上一轮 v1.0。
"""
import csv, sys, json, hashlib, inspect, time
from pathlib import Path
import numpy as np
from PIL import Image, ImageOps
from v4_train import _setup_model, _sample_dict, r
from decode import decode

out = Path(__file__).resolve().parent
default_data=out/'prev/v1.0' if (out/'prev/v1.0/val.csv').is_file() else out.parent/'v4_dataset10_ikdp8fds'/'v1.0'
data = Path(sys.argv[2]).resolve() if len(sys.argv)>2 and sys.argv[1] in ('probe','val','goal','goal_lora') else default_data
phase = sys.argv[1] if len(sys.argv)>1 else 'probe'
assert phase in ('probe','val','goal','goal_lora','pair'), '用法：run.sh probe|val|goal|goal_lora [只读源 v1.0 绝对路径]；或 run.sh pair 当前图 目标图'
def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()
def rows(name):
    return list(csv.DictReader((data/(name+'.csv')).open(encoding='utf-8-sig')))
ck=Path('v4_real/result_ab_holdout/best.pt')
assert sha(ck)=='ad30d65b7d5e8b4a467fec1df7260f5602fddfe91b8f331c61f51826a3a28c23'
if phase!='pair':
    assert (out/'hashes.sha256').is_file(), '先用本环境运行 verify.py 核验权重、输入和哈希。'
    for line in (out/'hashes.sha256').read_text().splitlines():
        digest,path=line.split('  ',1)
        assert sha(Path(path))==digest, f'只读依赖指纹不符：{path}'
torch=r.torch
torch.manual_seed(0)
w=torch.load(ck,map_location='cpu',weights_only=True)
cfg,mods,_,model,vla,head,projector,device,patches,tokenizer,processor=_setup_model(w['rank'])
for m in (mods,vla,head,projector):
    m.eval().requires_grad_(False)
    assert all(not p.requires_grad for p in m.parameters())
assert all(not torch.count_nonzero(p) for name,p in mods.state_dict().items() if '.1.weight' in name)
assert patches==513
trace={}
def read_mask(m,args,kw):
    mask=kw['attention_mask'][0].bool()
    assert mask[1:513].all() and not mask[513]
    trace['current']=kw['inputs_embeds'][0,1:257]
    trace['goal']=kw['inputs_embeds'][0,257:513]
def track(name):
    def hook(m,args):
        trace[name]=args[0]
    return hook
if phase=='probe':
    vla.language_model.register_forward_pre_hook(read_mask,with_kwargs=True)
    head.model.register_forward_pre_hook(track('hidden'))
    head.model.fc2.register_forward_pre_hook(track('last'))
    print('sources',[(type(m).__name__,inspect.getfile(type(m))) for m in (vla,head,projector,processor)])
    print('attention',vla.language_model.config._attn_implementation,patches)
    print('modules',head.model)
@torch.inference_mode()
def predict(cur,goal,instr='xxxx',seed=0,pose=None):
    np.random.seed(seed)
    if pose is None:pose=np.zeros(4,dtype=np.float32)
    b=model.data_transformer_omnivla(cur,instr,goal,pose,r.PurePromptBuilder,tokenizer,processor)
    mask=r.get_current_action_mask(b['labels'][:,1:])|r.get_next_actions_mask(b['labels'][:,1:])
    assert int(mask.sum())==32
    a,mode=model.run_forward_pass(vla,head,None,projector,b,tokenizer,device,True,False,False,patches,False)
    y=a.float().cpu().numpy().reshape(8,4)
    assert int(mode.item())==6 and np.isfinite(y).all()
    return dict(pred=y.tolist(),decoder=decode(y),tokens=int(b['input_ids'].shape[1]))
def probe():
    pool=rows('train')
    chosen=[]
    for direction in 'LRS':
        used=set()
        for j in pool:
            if j['actual']==direction and j['id'] not in used:
                chosen.append(j)
                used.add(j['id'])
                if len(used)==4:break
    assert len(chosen)==12
    results=[]
    flip=ImageOps.mirror
    for j in chosen:
        item=_sample_dict(Path(j['path']))
        c,g=item['current'],item['target']
        rec=dict(file=j['file'],truth=item['actions'].tolist(),instruction=item['instruction'],size=c.size)
        for name,args in [('native',(c,g)),('legacy',(c,g,item['instruction'])),('mirror',(flip(c),flip(g))),
                          ('new_goal',(c,c)),('new_cur',(g,g)),('seed',(c,g,'xxxx',19)),
                          ('pose',(c,g,'xxxx',0,np.array([25.,9.,0.,1.])))]:
            a=predict(*args)
            if name=='native':base={k:v.float().clone() for k,v in trace.items()}
            a['relative_l2']={k:float((v.float()-base[k]).norm()/base[k].norm()) for k,v in trace.items()}
            rec[name]=a
        results.append(rec)
        print(j['file'],j['actual'],*(round(rec[n]['pred'][4][1],5) for n in ['legacy','native','mirror','new_goal','new_cur']))
    (out/'probe.json').write_text(json.dumps(results,indent=1))
    upstream=Path(r.__file__).parent
    pair=[Image.open(upstream/(k+'_img.jpg')).convert('RGB') for k in ['current','goal']]
    print('upstream',predict(*pair),predict(*map(flip,pair)))
def validate():
    jobs=rows('val')
    assert len(jobs)==514
    for group in ['base','lora']:
        if group=='lora':mods.load_state_dict(w['mods'],strict=True)
        directory=out/group
        directory.mkdir(exist_ok=True)
        start=time.time()
        for i,j in enumerate(jobs):
            path=directory/(j['file']+'.json')
            if path.exists():continue
            p=Path(j['path'])
            assert sha(p)==j['sha256'] and p.name.startswith('B')
            item=_sample_dict(p)
            c,g=item['current'],item['target']
            rec=dict(file=j['file'],skill=j['skill'],model=group,native=predict(c,g),mirror=predict(ImageOps.mirror(c),ImageOps.mirror(g)))
            if i%50==0:rec['legacy']=predict(c,g,item['instruction'])
            tmp=path.with_suffix('.tmp')
            tmp.write_text(json.dumps(rec,allow_nan=False))
            tmp.rename(path)
            if i%25==0 or i==len(jobs)-1:print(group,i+1,round(time.time()-start,1))
        assert len(list(directory.glob('*.json')))==514
def goals(group):
    if group=='lora':mods.load_state_dict(w['mods'],strict=True)
    else:mods.load_state_dict({k:torch.zeros_like(v) for k,v in mods.state_dict().items()},strict=True)
    refs={}
    for j in rows('goals'):
        if j['split']=='val':
            refs.setdefault(j['file'],{})[j['goal']]=j
    paired={k for k,g in refs.items() if len({v['target_sha256'] for v in g.values() if v['cross']=='False'})==3}
    assert len(paired)==160
    directory=out/('goals_lora' if group=='lora' else 'goals_base')
    directory.mkdir(exist_ok=True)
    for i,j in enumerate(rows('val')):
        key=j['file']
        path=directory/(key+'.json')
        if path.exists():continue
        source=Path(j['path'])
        assert sha(source)==j['sha256']
        item=_sample_dict(source)
        c=item['current']
        rec=dict(file=key,paired=key in paired,model=group)
        for kind in (['fixed','medium'] if key in paired else ['fixed']):
            job=refs[key][kind]
            jpg=data.parent/'targets'/job['jpg']
            assert sha(jpg)==job['target_sha256']
            with Image.open(jpg) as im:
                rec[kind]=predict(c,im.convert('RGB'))
            rec[kind]['cross']=job['cross']=='True'
        if key in paired:rec['same']=predict(c,c)
        tmp=path.with_suffix('.tmp')
        tmp.write_text(json.dumps(rec,allow_nan=False))
        tmp.rename(path)
        if i%50==0:print('goals',group,i+1)
    assert len(list(directory.glob('*.json')))==514
def single():
    if len(sys.argv)!=4:raise SystemExit('bash run.sh pair 当前图 目标图（请传绝对路径）')
    for p in sys.argv[2:]:
        if not Path(p).is_file():raise SystemExit(f'找不到输入图：{p}')
    images=[Image.open(p).convert('RGB') for p in sys.argv[2:]]
    print(json.dumps(predict(*images),allow_nan=False))
{'probe':probe,'val':validate,'goal':lambda:goals('base'),'goal_lora':lambda:goals('lora'),'pair':single}[phase]()
print('done',phase,torch.cuda.max_memory_allocated()/2**30)
