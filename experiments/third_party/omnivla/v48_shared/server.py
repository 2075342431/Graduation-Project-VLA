from encode import Encoder,sentence
from shared import *
from policy import decode
import os,time,gc
from phrases import test
from cache import lanes
from feedback import Feedback

class Driver:
    def __init__(self):
        self.enc=Encoder()
        c=torch.load('best.pt',map_location='cpu',weights_only=True)
        self.net=Shared(c['n'])
        self.net.load_state_dict(c['params'])
        self.net.eval()
        print('step',c['step'])

    def begin(self,key,lang):
        self.monitor=Feedback(key,lang)
        self.text=sentence(self.enc,lang)[None]
        self.hist=[]

    @torch.no_grad()
    def step(self,frames,state,t,risk,goal_ok=None):
        self.hist=(self.hist+[self.enc.image(frames)])[-3:]
        y,path,w,v,s=self.net(history(torch.stack(self.hist))[-1:],self.text,torch.Tensor([state]))
        p=dict(path=path[0].tolist(),speed=v.item(),angular=w.item(),stop=s.sigmoid().item(),intent=int(y.argmax()))
        cmd=decode(p)
        row=self.monitor.observe(t,*state[:2],command=cmd,prediction=p,risk=risk,goal_ok=goal_ok)
        return p,row

if __name__=='__main__':
    driver=Driver()
    Path('ready').touch()
    start=time.time()
    while time.time()-start<240 and not Path('done').exists():
        if not Path('req').exists():time.sleep(.005);continue
        key,lang,state,t,risk=json.loads(Path('req').read_text())
        Path('req').unlink()
        if t==0:driver.begin(key,lang)
        p,row=driver.step(np.load('obs.npy'),state,t,risk)
        if t==0:print(key,lang,p['intent'],p['stop'])
        Path('tmp').write_text(json.dumps(p,allow_nan=False))
        os.replace('tmp','res')
        start=time.time()
