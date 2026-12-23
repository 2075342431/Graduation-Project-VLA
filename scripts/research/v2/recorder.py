"""V2.0 bridge-side capture, one episode per directory."""
import json
from pathlib import Path
import numpy as np
from PIL import Image

VIEWS = ('front','left','right','rear')

class Capture:
    def __init__(self, path, dt):
        self.root=Path(path)
        self.root.mkdir(parents=True,exist_ok=False)
        self.dt=float(dt)
        self.log=(self.root/'steps.jsonl').open('x')
        self.cloud=None

    def lidar(self, step, points):
        self.cloud=step
        np.save(self.root/f'lidar_{step}.npy',points)

    def step(self, step, v, w, applied_v, applied_w, pose, contacts):
        print(json.dumps(dict(step=step, time=step*self.dt, command=[v,w],
              applied=[applied_v,applied_w], audit_pose=pose.tolist(), contacts=contacts),
              allow_nan=False),file=self.log,flush=True)

    def frame(self, step, rgb, depth, surround):
        images={'front':rgb}
        for name,(cam,*_) in surround.views.items():
            images[name]=cam.data.output['rgb'].torch[0,:,:,:3].cpu().numpy()
        for name in VIEWS:
            Image.fromarray(images[name]).save(self.root/f'{step}_{name}.jpg',quality=94)
        np.save(self.root/f'{step}_depth.npy',depth)
        with (self.root/'frames.jsonl').open('a') as f:
            print(json.dumps(dict(step=step,lidar=self.cloud)),file=f)
