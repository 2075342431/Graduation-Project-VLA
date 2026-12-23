"""Fit the initial candidates and the paired DAgger/extra-training arms."""
import argparse
import hashlib
import json
from pathlib import Path

import h5py
import numpy as np
import torch
from torch.nn import functional as F

from model import CandidateHead, label, paths_from_geometry, scan_input, visual_summary
from vla.data.episode_dataset import _interp_pose


def read_base(root):
    pilot = Path("data/qa/refined_orchard_retrain_3xIacmjL")
    entries = json.loads((pilot/"dataset_manifest.json").read_text())["entries"]
    data = {"train": [], "val": []}
    recorded = []
    for entry in entries:
        source = Path(entry["episode"])
        cache = pilot/"features"/source.name
        with h5py.File(source) as ep, h5py.File(cache) as ft:
            n = len(ep["t"])
            if ft["feat"].shape != (n, 65, 2048) or not np.array_equal(ep["t"][:],ft["t"][:]):
                raise ValueError(f"缓存帧不匹配 {source}")
            if str(ep.attrs["instruction"]) != str(ft.attrs["instruction"]):
                raise ValueError(f"缓存指令不匹配 {source}")
            odom = ep["odom"][:]
            yaw = np.unwrap(odom[:,3])
            center = json.loads(ep.attrs["centerline"])[0][1]
            end = ep.attrs["goal_global"][0]
            for i, t in enumerate(ep["t"][:]):
                x,y,h,v = _interp_pose(odom,yaw,t)
                s = ep["scan"][i]
                features = scan_input(s,-np.pi,2*np.pi/len(s))
                data[entry["split"]].append((visual_summary(ft["feat"][i]), np.r_[features,v],
                                            *label(x,y,h,v,center,end)))
            recorded.append({"file":str(source),"slot":source.stem,"split":entry["split"],"frames":n,
                             "cached_file":str(cache),"raw_source_sha256":entry["source_sha256"]})
    (root/"cached_demo_sources.json").write_text(json.dumps(recorded, indent=2)+"\n")
    for split, rows in data.items():
        save_rows(root/f"bc_{split}.npz", rows)


def save_rows(path, rows):
    keys = ("vision","scan","geometry","mode","stop")
    np.savez_compressed(path, **{k:np.asarray(col,dtype=np.float32) for k,col in zip(keys,zip(*rows))})


def arrays(path, device):
    with np.load(path) as data:
        return tuple(torch.tensor(data[k],device=device) for k in ("vision","scan","geometry","mode","stop"))


def step(model, rows):
    image, scan, target, mode, stop = rows
    pred, ranking, logit, state = model(image,scan)
    reference = paths_from_geometry(target)
    error = (pred-reference).abs()
    loss = (error[...,0].mean() + 2.0*error[...,1].mean()
            + 2.5*F.smooth_l1_loss(state,target,beta=.06)
            + .16*F.cross_entropy(ranking,mode.long())
            + .4*F.binary_cross_entropy_with_logits(logit,stop,pos_weight=stop.new_tensor(4.0)))
    return loss, (error.norm(dim=-1).mean(), (state-target).abs().mean(0),
                  (ranking.argmax(1)==mode).float().mean(), ((logit>0)==stop.bool()).float().mean())


def fit(root, arm, steps):
    torch.manual_seed(42)
    torch.set_num_threads(5)
    model = CandidateHead()
    device = "cpu"
    base = arrays(root/"bc_train.npz",device)
    val = arrays(root/"bc_val.npz",device)
    if arm == "bc":
        model.scan_mean.copy_(base[1].mean(0))
        model.scan_scale.copy_(base[1].std(0).clamp_min(.04))
    else:
        model.load_state_dict(torch.load(root/"bc.pt",weights_only=True)["state_dict"])
    dynamic = arrays(root/"dagger.npz",device) if arm == "dagger" else None
    init = hashlib.sha256(b''.join(t.numpy().tobytes() for t in model.state_dict().values())).hexdigest()
    opt = torch.optim.AdamW(model.parameters(),lr=.0015 if arm=="bc" else .0007)
    g = torch.Generator().manual_seed(958)
    model.train()
    for _ in range(steps):
        original = torch.randint(len(base[0]),(48 if dynamic is None else 32,),generator=g)
        batch = [v[original] for v in base]
        if dynamic is not None:
            new = torch.randint(len(dynamic[0]), (16,),generator=g)
            batch=[torch.cat((a,b[new])) for a,b in zip(batch,dynamic)]
        loss,_ = step(model,batch)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    model.eval()
    with torch.inference_mode():
        _, (ade, geo, acc, stop) = step(model,val)
    report = {"arm":arm,"steps":steps,"batch_size":48,"initial_state_sha256":init,
              "demonstration_frames":len(base[0]),"dagger_frames":len(dynamic[0]) if dynamic is not None else 0,
              "dagger_draws_per_batch":16 if dynamic is not None else 0,
              "validation_frames":len(val[0]),"validation_ade_m":float(ade),
              "validation_geometry_mae":geo.tolist(),"validation_rank_accuracy":float(acc),
              "validation_stop_accuracy":float(stop)}
    with (root/f"{arm}.pt").open("xb") as f:
        torch.save({"state_dict":model.state_dict(),"training":report}, f)
    (root/f"{arm}_fit.json").write_text(json.dumps(report,indent=2)+"\n")
    print(report, flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("root",type=Path)
    p.add_argument("arm",choices=("bc","matched","dagger"))
    p.add_argument("steps",type=int)
    p.add_argument("--prepare",action="store_true")
    args=p.parse_args()
    if args.prepare:
        read_base(args.root)
    fit(args.root,args.arm,args.steps)
