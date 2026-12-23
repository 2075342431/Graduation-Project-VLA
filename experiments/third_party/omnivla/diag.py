from pathlib import Path
from decode import decode
exec(Path('adapted.py').read_text().split('def infer(')[0])
import torch
out=Path(open('pairs').read().strip())
hist=Path(open('adapted_run').read().strip())
e=Path(open('experts').read().strip())
groups=[]
for k in [1,4,7,10]:
    p=e/'A'/f'A{k:03}'
    def img(p,k):return Image.open(p/f'{k}_front.jpg').convert('RGB')
    groups.append((img(p,60),[img(e/'A'/f'A{j:03}',450) for j in [1,4]]))
for t in [20.5,26.5,32.5,38.5,44.5,50.5,62.5,68.5]:
    groups.append((Image.open(hist/f'{int(t*60)}.jpg').convert('RGB'),groups[0][1]))
audit={}
def hook(m,args,kw):
    mask=kw['attention_mask'][0].tolist()
    audit.update(vision=sum(mask[1:257]),target=sum(mask[257:513]),pose=mask[513],textmask=mask[514:])
handle=vla.language_model.register_forward_pre_hook(hook,with_kwargs=True)
orig=model.data_transformer_omnivla
def inspect(*args):
    b=orig(*args)
    ids=b['input_ids'][0].tolist()
    mask=vla._process_action_masks(b['labels'])[0].tolist()
    audit.update(ids=ids,prompt=processor.tokenizer.decode([i for i,m in zip(ids,mask) if not m]),action=sum(mask),actionmask=mask)
    return b
model.data_transformer_omnivla=inspect
def run(variant):
    for i,(im,goals) in enumerate(groups):
        for cmd in ['Turn left','Turn right','Drive forward','Stop','Turn left toward the W2 orchard row entrance and drive straight toward it.','Turn right toward the W2 orchard row entrance and drive straight toward it.','imageL','imageR']:
            np.random.seed(23);torch.manual_seed(23)
            lang=not cmd.startswith('image')
            a=branch(im,cmd if lang else 'xxxx',blank if lang else goals[int(cmd=='imageR')],lang)
            rec=dict(variant=variant,i=i,cmd=cmd,**decode(a),wp=a.tolist(),audit=audit.copy())
            with (out/'diag.jsonl').open('a') as f:print(json.dumps(rec),file=f)
run('lora')
for mod in mods.values():mod[1].weight.data.zero_()
run('base')
