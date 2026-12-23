from pathlib import Path
from decode import decode
exec(Path('adapted.py').read_text().split('def infer(')[0])
import torch
from features import distance
base=Path(open('pairs').read().strip())
# Retain both variants for paired evaluation.
weights={k:v.clone() for k,v in mods.state_dict().items()}
def restore(name):
    if name in ('renew','renewcloud'):mods.load_state_dict(torch.load(Path(open('turnout').read().strip())/'chosen.pt',weights_only=True))
    elif name=='candidate':mods.load_state_dict(torch.load(Path(open('more').read().strip())/'chosen.pt',weights_only=True))
    elif name=='lora':mods.load_state_dict(weights)
    else:
        for m in mods.values():m[1].weight.data.zero_()
def predict(current,target):
    a=branch(Image.open(current).convert('RGB'),'xxxx',Image.open(target).convert('RGB'),False)
    return dict(wp=a.tolist(),**decode(a))
def paired():
    tasks=list(map(json.loads,open(base/'A/results.jsonl')))
    with (base/'paired_eval.jsonl').open('w') as out:
        for name in ['base','lora']:
            restore(name)
            for i,t in enumerate(tasks):
                if t['status']!='success':continue
                cur=base/'A'/tasks[i//5*5]['id']/'60_front.jpg'
                target=base/'A'/t['id']/f"{(t['frames']-1)*30}_front.jpg"
                data=predict(cur,target)
                print(json.dumps(dict(name=name,id=t['id'],mode=t['mode'],group=t['group'],**data)),file=out,flush=True)
if __name__=='__main__':
    sock=socket.socket(socket.AF_UNIX)
    path=str(root/'image.sock')
    if os.path.exists(path):os.unlink(path)
    sock.bind(path);os.chmod(path,0o600);sock.listen()
    print('READY',flush=True)
    while True:
        c,_=sock.accept()
        with c:
            try:
                req=json.loads(c.makefile('rb').readline())
                if 'localize' in req:ans={'dist':distance(req['localize']).tolist()}
                elif req.get('evaluate'):
                    paired();ans={'ok':True}
                else:
                    restore(req['variant'])
                    ans=predict(req['frame'],req['target'])
                c.sendall(json.dumps(ans).encode()+b'\n')
            except Exception as e:
                print(repr(e),flush=True)
