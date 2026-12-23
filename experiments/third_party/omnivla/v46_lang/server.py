from train import *
from encode import Encoder,sentence
from phrases import test
import json,time,os
enc=Encoder()
c=torch.load('best.pt',weights_only=True)
net=Model(c['n'])
net.load_state_dict(c['params'])
net.eval()
print('best',c['step'])
Path('ready').touch()
last=time.time()
while time.time()-last<180 and not Path('done').exists():
 if not Path('req').exists():time.sleep(.005);continue
 reset,i,k,state=json.load(open('req'));Path('req').unlink()
 if reset:
    instruction=test[i][k]
    x=sentence(enc,instruction)[None]
    hist=[]
 with torch.inference_mode():
    hist.append(enc.image(np.load('obs.npy')).mean((1,3)))
    hist=hist[-3:]
    logits,h=net(x,vision(torch.stack(hist))[-1:],torch.Tensor([state]))
    label=int(h.argmax(1))
    if reset:print(i,k,instruction,int(logits.argmax(1)),label)
    v,w=[(.3,.3),(.3,-.3),(.3,0.),(0.,0.),(.13,.13),(.13,-.13)][label]
    Path('answer').write_text(json.dumps([v,w]))
    os.replace('answer','res')
 last=time.time()
