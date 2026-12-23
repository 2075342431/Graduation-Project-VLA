"""实验入口。复用同一视觉、语言编码器，按任务选择已有预测头。"""
from pathlib import Path
import sys
import torch
from feedback import Feedback

ROOT = Path(__file__).resolve().parent.parent
LANE = ROOT / 'v45_joint_1222'
SHORT = ROOT / 'v46_lang_1222'
sys.path[:0] = [str(SHORT), str(LANE)]
from joint import Joint, inputs
from train import Model, vision
from policy import decode
from encode import Encoder, sentence


class Unified:
    def __init__(self):
        self.encoder = Encoder()
        a = torch.load(LANE/'best.pt', map_location='cpu', weights_only=True)
        b = torch.load(SHORT/'best.pt', map_location='cpu', weights_only=True)
        self.lane = Joint(a['dim'])
        self.lane.load_state_dict(a['model'])
        self.short = Model(b['n'])
        self.short.load_state_dict(b['params'])
        self.lane.eval()
        self.short.eval()

    def begin(self, task_id, skill, instruction, mode):
        if mode not in ('lane','short'):
            raise ValueError(mode)
        self.mode = mode
        self.monitor = Feedback(task_id, skill)
        self.history = []
        self.text = (sentence(self.encoder, instruction) if mode=='short'
                     else self.encoder.language(instruction))

    @torch.inference_mode()
    def step(self, frames, t, v, w, yaw_delta, displacement, *, remaining=None,
             goal_ok=None, risk=None, contact=False, deviation=None, terminal=False,
             failure=None):
        """2 Hz 影子推理，返回状态和建议指令，不发布控制消息。"""
        if self.mode=='lane' and remaining is None:
            raise ValueError('定距模式需要进度')
        z = self.encoder.image(frames)
        self.history = (self.history+[z])[-3:]
        hist = torch.stack(self.history)
        if self.mode=='lane':
            data = inputs(hist,self.text,torch.Tensor([[v,w,yaw_delta]]),torch.Tensor([remaining]))
            path,omega,speed,stop,end = self.lane(*(x[-1:] for x in data))
            p = dict(path=path[0].tolist(),angular=omega.item(),speed=speed.item(),
                     stop=stop.sigmoid().item(),completion=end.sigmoid().item())
            cmd = decode(p)
        else:
            state = torch.Tensor([[v,w,yaw_delta,displacement]])
            logits,act = self.short(self.text[None],vision(hist.mean((2,4)))[-1:],state)
            cmd = ((.3,.3),(.3,-.3),(.3,0.),(0.,0.),(.13,.13),(.13,-.13))[int(act.argmax())]
            p = dict(speed=cmd[0], angular=cmd[1], stop=act.softmax(1)[0,3].item())
        row = self.monitor.observe(t,v,w,command=cmd,prediction=p,risk=risk,
            contact=contact,deviation=deviation,goal_ok=goal_ok,terminal=terminal,failure=failure)
        row['mode'] = self.mode
        row['execution']['suggested_command'] = row['execution'].pop('command')
        return row


if __name__=='__main__':
    import json,numpy as np
    from phrases import test
    model = Unified()
    for mode in ('lane','short'):
        a = np.load(LANE/'labels/A001.npz' if mode=='lane' else SHORT/'C33.npz')
        model.begin(mode,mode,str(a['lang']) if mode=='lane' else test[3][3],mode)
        for i in range(3):
            v,w = a['state'][i,:2]
            row = model.step(a['frames'][i,:3],i*.5,v,w,0.,0.,remaining=5.,risk=False)
            json.dumps(row,allow_nan=False)
            assert (row['prediction']['trajectory'] is None)==(mode=='short')
        print(mode,row['status'],row['prediction']['stop_probability'])
