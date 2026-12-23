"""输入 2 Hz 三视角特征、语言特征、车体速度及上一条执行命令。"""
import torch
from torch import nn
from torch.nn import functional as F


class TemporalPolicy(nn.Module):
    def __init__(self, driver, recurrent=True):
        super().__init__()
        self.driver = driver.requires_grad_(False).eval()
        self.recurrent = recurrent
        self.visual = nn.Sequential(nn.Linear(576, 64), nn.LayerNorm(64), nn.SiLU())
        self.memory = nn.GRU(76, 128, batch_first=True)
        self.skill = nn.Linear(128, 8)
        self.motion = nn.Linear(128, 2)
        self.stop = nn.Linear(128, 1)

    def train(self, mode=True):
        super().train(mode)
        self.driver.eval()
        return self

    @torch.no_grad()
    def encode(self, images, language):
        # 图像 [B,T,3,2,2176,3]，语言 [B,8192]
        z = self.driver.vis(F.normalize(images.float().transpose(-1, -2), dim=-1)*45)
        return z.flatten(3), self.driver.lang(language*24)

    def forward(self, views, text, velocity, previous, state=None):
        # 上一时刻动作独立传入，永远不从当前标签构造。
        b, t = velocity.shape[:2]
        if velocity.shape != (b,t,2) or previous.shape != velocity.shape:
            raise ValueError('只接受车体 v、ω 和上一时刻动作')
        if views.shape != (b,t,3,192) or text.shape != (b,8):
            raise ValueError('视角或语言维度错误')
        if state is None:
            hidden = None
            history = views.new_zeros((b,2,192))
        else:
            hidden, history = state
        language = text[:,None,:].expand(-1,t,-1)
        context = torch.cat((self.visual(views.flatten(2)), language.softmax(-1)*5,
                             velocity*4, previous*4), dim=-1)
        if self.recurrent:
            z, hidden = self.memory(context, hidden)
        else:
            z, _ = self.memory(context.reshape(b*t,1,-1))
            z, hidden = z.reshape(b,t,-1), None
        logits = language + self.skill(z)
        motion = self.motion(z)
        front = torch.cat((history, views[:,:,0]), dim=1)
        local = torch.cat((views.flatten(2), front[:,1:-1], front[:,:-2]), -1)
        task = torch.cat((logits.softmax(-1)*5, velocity*4, motion*4), -1)
        fused = self.driver.fuse(torch.cat((local,task), -1))
        speed, brake = self.driver.speed(task).unbind(-1)
        output = dict(intent=logits, motion=motion, speed=speed,
                      angular=self.driver.turn(fused).squeeze(-1),
                      stop=brake+self.stop(z).squeeze(-1),
                      path=self.driver.path(fused).reshape(b,t,8,5))
        return output, (hidden,front[:,-2:].clone())


class MotionMemory(nn.Module):
    """学习从半秒内车体速度序列估计局部航向和净位移变化。"""
    def __init__(self):
        super().__init__()
        self.delta = nn.Sequential(nn.Linear(4,32), nn.SiLU(), nn.Linear(32,2,bias=False))

    def forward(self, samples, previous):
        # 零运动时残差为零。首帧采用全零速度窗。
        mean = samples.mean(1)
        features = torch.cat((mean, previous), dim=-1)
        return previous + self.delta(features) * mean.norm(dim=-1,keepdim=True)
