"""Use cached spatial observations for same-station sensitivity and waypoint error."""
import json
import sys
from pathlib import Path

import h5py
import numpy as np
import torch
from torch.utils.data import DataLoader, default_collate

from vla.data.episode_dataset import _interp_pose
from vla.data.feature_dataset import FeatureEpisodeDataset
from vla.model_qwen import QwenGeomFusionHead


def track(path):
    pts = np.concatenate((np.zeros((1, 2)), path), axis=0)
    arc = np.r_[0, np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))]
    return float(np.interp(.7, arc, pts[:, 1]))


def batch_predict(model, inputs):
    with torch.inference_mode():
        return model(inputs["feature"], inputs["goal"], inputs["speed"],
                     lidar=inputs["lidar"], return_aux=True)


out = Path(sys.argv[1])
prior = Path("data/qa/refined_orchard_retrain_3xIacmjL")
torch.set_num_threads(3)
common = dict(feature_root=prior/"features", episodes_root=prior/"episodes",
              use_lidar=True, ideal_waypoints=True, train=False)
episodes = [prior / "episodes" / (name + "_lane02.h5") for name in ("positive","negative")]
ds = FeatureEpisodeDataset(episodes, **common)
sensors = []
for ep in episodes:
    with h5py.File(ep) as f:
        odom = f["odom"][:]
        yaw = np.unwrap(odom[:,3])
        sensors.append([_interp_pose(odom, yaw, t) for t in f["t"][:]])
meta = [(*sensors[ep][idx], cte, heading, ep, idx)
        for ep, idx, _, _, _, _, _, cte, heading in ds.samples]
first, second = ([i for i,r in enumerate(meta) if r[6]==ep and 6<=r[0]<=9.0] for ep in (0,1))
pairs = []
for a in first:
    x, y, yaw, v = meta[a][:4]
    options = []
    for b in second:
        x2,y2,yaw2,v2 = meta[b][:4]
        if abs(x2-x) <= .18 and abs(v2-v) <= .08 and (abs(y2-y)>=.08 or abs(yaw2-yaw)>=.06):
            options.append((abs(x2-x)/.18+abs(v2-v)/.08, b))
    if options:
        _, b = min(options)
        pairs.append((a,b))
        second.remove(b)
assert pairs
source = default_collate([ds[a] for a,_ in pairs])
donor = default_collate([ds[b] for _,b in pairs])
val = FeatureEpisodeDataset([episodes[-1]], **common)
result = {"pairs": [{"positive_frame":meta[a][-1], "negative_frame":meta[b][-1],
                     "positive_pose":list(map(float,meta[a][:6])), "negative_pose":list(map(float,meta[b][:6]))}
                    for a,b in pairs], "models": {}}
ckpts = {"historical":prior/"model/best.pt","equal":out/"T1_equal/last.pt","near":out/"T1_near/last.pt"}
for group, checkpoint in ckpts.items():
    c = torch.load(checkpoint, map_location="cpu", weights_only=True)
    net = QwenGeomFusionHead(feature_dim=2048, num_waypoints=10, num_tokens=65,
                            pool_grid=8, use_goal=False, lidar_dim=c["config"]["lidar_dim"]).eval()
    net.load_state_dict(c["state_dict"])
    wp, stop, _, cte, yaw, _ = batch_predict(net, source)
    old_y = np.array([track(p) for p in wp.numpy()])
    fits = [batch_predict(net, b) for b in DataLoader(val, batch_size=48)]
    truth = np.asarray([r[5] for r in val.samples])
    estimated = torch.cat([r[0] for r in fits]).numpy()
    error = np.abs(estimated - truth)
    measured_cte = [r[7] for r in val.samples]
    estimated_cte = torch.cat([r[3] for r in fits]).numpy()
    measured_yaw = [r[8] for r in val.samples]
    estimated_yaw = torch.cat([r[4] for r in fits]).numpy()
    metrics = {"epoch":c["epoch"],"held_out_val_frames":len(val),"abs_dx_m":error[:,:,0].mean(0).tolist(),
               "abs_dy_m":error[:,:,1].mean(0).tolist(),"ADE":float(np.linalg.norm(estimated-truth,axis=-1).mean()),
               "FDE":float(np.linalg.norm(estimated[:,-1]-truth[:,-1],axis=-1).mean()),
               "CTE_corr":float(np.corrcoef(measured_cte,estimated_cte)[0,1]),
               "yaw_corr":float(np.corrcoef(measured_yaw,estimated_yaw)[0,1]),"swap":{}}
    for mode, channels in (("image", ("feature",)), ("scan", ("lidar",)), ("both", ("feature","lidar"))):
        changed = {**source, **{k:donor[k] for k in channels}}
        new_wp, new_stop, _, new_cte, new_yaw, _ = batch_predict(net, changed)
        dy = np.array([track(p) for p in new_wp.numpy()]) - old_y
        metrics["swap"][mode] = {
            "median_abs_change_track_y_m":float(np.median(abs(dy))),
            "median_abs_change_cte_head_m":float((new_cte-cte).abs().median()),
            "median_abs_change_yaw_head_rad":float((new_yaw-yaw).abs().median()),
            "median_abs_change_p":float((new_stop.sigmoid()-stop.sigmoid()).abs().median()),
            "track_y_deltas_m":dy.tolist()}
    result["models"][group] = metrics
(out / "t1_geometry_modalities.json").write_text(json.dumps(result, indent=2, allow_nan=False))
print("Same-station pairs", len(pairs), {arm: [(k,round(v["median_abs_change_track_y_m"],5)) for k,v in m["swap"].items()]
                                      for arm,m in result["models"].items()})
