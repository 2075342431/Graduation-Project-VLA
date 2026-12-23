import time,os,json,gc
from pathlib import Path
import numpy as np,torch
from encode import Encoder
from joint import inputs,Joint
enc=Encoder()
del enc.text
gc.collect()
torch.cuda.empty_cache()
text=torch.load('text.pt',weights_only=True)
c=torch.load('best.pt',weights_only=True,map_location='cpu')
net=Joint(c['dim'])
net.load_state_dict(c['model'])
net.cuda().eval()
hist=[]
Path('ready').touch()
start=time.time()
while time.time()-start<300 and not Path('done').exists():
    if not Path('req').exists():
        time.sleep(.004)
        continue
    t=time.time()
    reset,lang,state,remain=json.loads(Path('req').read_text())
    Path('req').unlink()
    if reset:hist.clear()
    with torch.inference_mode():
        hist.append(enc.image(np.load('rgb.npy')))
        hist=hist[-3:]
        a=inputs(torch.stack(hist),text[lang],torch.tensor([state]),torch.tensor([remain]))
        path,w,v,s,e=net(*(x[-1:].cuda() for x in a))
        result=dict(path=path[0].tolist(),angular=w.item(),speed=v.item(),stop=s.sigmoid().item(),completion=e.sigmoid().item(),ms=(time.time()-t)*1000)
    Path('tmp').write_text(json.dumps(result,allow_nan=False))
    os.replace('tmp','res')
    start=time.time()
