"""Compare the model and both reference definitions at each archived ego pose."""
import csv
import json
import math
import sys
from pathlib import Path
from types import SimpleNamespace

import h5py
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from vla.data.episode_dataset import EpisodeDataset, _centerline_waypoints
from vla_policy_qwen import QwenPolicy, waypoint_lookahead

out = Path(sys.argv[1])
archive = Path("data/qa/lawanle_interventions_uBvmYvwT")
snap = Path("data/datasets/refined_orchard_baseline/snapshots/4a9ec22173f8f2e8.json")
objects = {r["slot"]: snap.parent.parent / r["file"]
           for r in json.loads(snap.read_text())["episodes"]}
pilot = Path("data/qa/refined_orchard_retrain_3xIacmjL")
scene = Path("agri_scene_generator/generated/modern_orchard_refined_seed_42_final/tasks.json")
lanes = {r["name"]: r for r in json.loads(scene.read_text())["tasks"] if r["task_type"] == "follow_lane"}
recordings = (
    ("lane01_empty", "T1/lane01_shifted_no_op", "lane_01", "empty"),
    ("lane03_empty", "T1/lane03_shifted_no_op", "lane_03", "empty"),
    ("lane03_recheck", "T1_recheck/lane03_shifted_no_op", "lane_03", "empty"),
    ("lane03_full", "T1_expert/lane03_shifted_expert_path", "lane_03", "full"),
    ("lane03_prefix", "T1_prefix/lane03_shifted_expert_prefix4", "lane_03", "prefix"),
)
stages = ("0-0.3", "0.3-2", "2-5", "5-18", "18+")
cap = .4
track_args = SimpleNamespace(max_v=cap, max_w=.4, lookahead=.7)


def read(path):
    with path.open() as f:
        return [json.loads(line) for line in f]


def expert_reference(odom):
    station, indices = np.unique(np.maximum.accumulate(odom[:, 1]), return_index=True)
    return station, odom[indices, 2], odom[indices, 4]


def expert_wp(ref, x, y, yaw):
    station, lateral, v = ref
    start = np.clip(x, station[0], station[-1])
    speed = min(cap, max(.20, float(np.interp(min(station[-1], start + .25), station, v))))
    future = np.minimum(start + .5 * speed * np.arange(1, 11), station[-1])
    dx = future - x
    dy = np.interp(future, station, lateral) - y
    c, s = math.cos(yaw), math.sin(yaw)
    return np.column_stack((c * dx + s * dy, -s * dx + c * dy))


def geometry(wp):
    pos = np.vstack((np.zeros(2), wp))
    delta = np.diff(pos, axis=0)
    length = np.linalg.norm(delta, axis=1)
    heading = np.rad2deg(np.arctan2(delta[:, 1], delta[:, 0]))
    heading[length < .03] = np.nan
    chord = np.linalg.norm(pos[2:] - pos[:-2], axis=1)
    cross = delta[:-1, 0] * delta[1:, 1] - delta[:-1, 1] * delta[1:, 0]
    valid = (length[:-1] >= .03) & (length[1:] >= .03) & (chord >= .03)
    curvature = np.full(10, np.nan)
    curvature[:9][valid] = 2 * cross[valid] / (length[:-1] * length[1:] * chord)[valid]
    return heading, curvature


def tracker(wp, p):
    point, idx, arc = waypoint_lookahead(wp, .7)
    policy = SimpleNamespace(wps=wp, stop_prob=p, use_goal=False, _goal_dist=lambda: None, args=track_args)
    command = QwenPolicy._waypoint_cmd(policy)
    return dict(x=float(point[0]), y=float(point[1]), index=float(idx), arc=float(arc),
                v=float(command[0]), w=float(command[1]))


def value(v):
    return float(v) if np.isfinite(v) else None


data = {}
long_rows = []
paired_frames = {}
for name, relative, lane_name, mode in recordings:
    source = archive / relative
    lane = lanes[lane_name + "_follow"]
    center = lane["centerline"][0][1]
    with h5py.File(objects[f"T1/{lane_name}/center"]) as ep:
        ref = expert_reference(ep["odom"][:])
    predictions = read(source / "predictions.jsonl")
    tracking = read(source / "tracking.jsonl")
    track_time = np.array([r["odom"][0] for r in tracking])
    rows = []
    for r in predictions:
        stamp, x, y, yaw, v, w = r["odom"]
        progress = x - predictions[0]["odom"][1]
        model = np.array(r["model_waypoints_xy"])
        expert = expert_wp(ref, x, y, yaw)
        ideal = _centerline_waypoints(lane["centerline"], x, y, yaw, 10, .5, v).astype(np.float64)
        logged = np.array(r["tracked_waypoints_xy"])
        if mode == "full":
            np.testing.assert_allclose(expert, logged, rtol=1e-6, atol=1e-7)
        elif mode == "prefix":
            np.testing.assert_allclose(expert[:4], logged[:4], rtol=1e-6, atol=1e-7)
        cs, sn = math.cos(yaw), math.sin(yaw)
        np.testing.assert_allclose(y + sn * ideal[:, 0] + cs * ideal[:, 1],
                                   center, atol=3e-7, rtol=0)
        p = r["stop_probability"]
        m, e, t = (tracker(wp, p) for wp in (model, expert, logged))
        i = np.searchsorted(track_time, stamp, side="left")
        i = int(np.clip(i, 0, len(tracking)-1))
        if i and abs(track_time[i-1] - stamp) < abs(track_time[i] - stamp):
            i -= 1
        observed = tracking[i] if abs(track_time[i] - stamp) <= .11 else None
        diff = model - expert
        mh, mc = geometry(model)
        eh, ec = geometry(expert)
        hd = (mh - eh + 180) % 360 - 180
        phase = stages[int(np.searchsorted([.3, 2., 5., 18.], progress, side="right"))]
        f = dict(t=stamp-predictions[0]["odom"][0], progress=progress, cte=y-center,
                 yaw_deg=math.degrees(yaw), state_v=v, state_w=w, p=p, phase=phase,
                 model_target=m, expert_target=e, tracked_target=t,
                 closest_logged_tracker=observed, model=model.tolist(), expert=expert.tolist(), ideal=ideal.tolist())
        rows.append(f)
        long_rows.extend(dict(run=name, phase=phase, frame=len(rows)-1, sim_t=f["t"],
                              progress_m=progress, cte_m=f["cte"], yaw_deg=f["yaw_deg"], actual_v=v,
                              stop_prob=p, k=k+1, time_s=.5*(k+1), model_x=model[k,0], model_y=model[k,1],
                              expert_x=expert[k,0], expert_y=expert[k,1], ideal_x=ideal[k,0], ideal_y=ideal[k,1],
                              dx=diff[k,0], dy=diff[k,1], heading_model_deg=value(mh[k]),
                              heading_expert_deg=value(eh[k]), heading_delta_deg=value(hd[k]),
                              curvature_model=value(mc[k]), curvature_expert=value(ec[k]),
                              curvature_delta=value(mc[k]-ec[k]), selected_index=t["index"],
                              selected_arc=t["arc"], selected_y=t["y"], observed_cmd_v=observed["raw_command"][0] if observed else None,
                              observed_cmd_w=observed["raw_command"][1] if observed else None) for k in range(10))
    paired_frames[name] = rows


def median(rows, key):
    vals = [r[key] for r in rows if r[key] is not None]
    return float(np.median(vals)) if vals else None


def median_absolute(rows, key):
    vals = [abs(r[key]) for r in rows if r[key] is not None]
    return float(np.median(vals)) if vals else None


grouped = {}
for r in long_rows:
    grouped.setdefault((r["run"], r["phase"], r["k"]), []).append(r)
for run, frames in paired_frames.items():
    phases = {}
    for phase in stages:
        selected = [r for r in frames if r["phase"] == phase]
        if not selected:
            continue
        per_point = []
        for k in range(1, 11):
            points = grouped[run, phase, k]
            per_point.append({"k": k, **{f"{metric}_median": median(points, metric)
                for metric in ("dx", "dy", "heading_delta_deg", "curvature_delta")},
                **{f"{metric}_abs_median": median_absolute(points, metric)
                for metric in ("dx", "dy", "heading_delta_deg", "curvature_delta")},
                "valid_heading": sum(v["heading_delta_deg"] is not None for v in points),
                "valid_curvature": sum(v["curvature_delta"] is not None for v in points)})
        n = len(selected)
        direction_test = [r for r in selected if abs(r["expert_target"]["y"]) >= .03]
        discord = [r for r in direction_test if r["model_target"]["y"] * r["expert_target"]["y"] < 0]
        phases[phase] = {
            "n": n, "per_point": per_point, "opposite_track_y": len(discord), "direction_test_n": len(direction_test),
            "selected_index_median": float(np.median([r["tracked_target"]["index"] for r in selected])),
            "actual_v_median": median(selected, "state_v"),
            "median_v_model": float(np.median([r["model_target"]["v"] for r in selected])),
            "median_v_expert": float(np.median([r["expert_target"]["v"] for r in selected])),
            "median_y_model": float(np.median([r["model_target"]["y"] for r in selected])),
            "median_y_expert": float(np.median([r["expert_target"]["y"] for r in selected])),
        }
    early_active = next((r for r in frames if abs(r["expert_target"]["y"]) >= .03
                         and r["model_target"]["y"] * r["expert_target"]["y"] < 0), None)
    data[run] = {"phases": phases, "n": len(frames),
                 "initial": {k: v for k, v in frames[0].items() if k != "closest_logged_tracker"},
                 "first_opposite_track": None if early_active is None else
                     {k: early_active[k] for k in ("t","progress","cte","yaw_deg","model_target","expert_target")}}
fit = json.loads((out / "T1_equal/summary.json").read_text()) if (out/"T1_equal/summary.json").exists() else None
train_files = fit["train"] if fit else json.loads((pilot / "model/summary.json").read_text())["train"]
ds = EpisodeDataset(train_files, {}, augment=False, ideal_waypoints=True)
labels = np.asarray([[r[7], r[8], r[3], *r[5][:4,1]] for r in ds.samples], dtype=np.float64)
coverage = {
    "episodes": train_files, "frames": len(labels), "complete_geometry": int(np.isfinite(labels[:,:2]).all(axis=1).sum()),
    "quantiles": {k: np.nanquantile(labels[:,i], [0,.05,.5,.95,1]).tolist()
                  for i,k in enumerate(("cte_m","yaw_rad","speed","y1","y2","y3","y4"))},
    "regression_stage_overlap": {},
}
for run in ("lane01_empty","lane03_empty","lane03_recheck"):
    phases = {}
    for phase in stages:
        fs = [r for r in paired_frames[run] if r["phase"]==phase]
        if not fs:
            continue
        def neighbor(row):
            return bool(np.any((abs(labels[:,0]-row["cte"]) <= .10)
                               & (abs(labels[:,1]-math.radians(row["yaw_deg"])) <= math.radians(3))
                               & (abs(labels[:,2]-row["state_v"]) <= .10)))
        phases[phase] = {"n":len(fs),"n_with_train_neighbor":sum(neighbor(r) for r in fs)}
    coverage["regression_stage_overlap"][run] = phases

with (out/"t1_waypoint_errors.csv").open("w") as f:
    writer=csv.DictWriter(f, fieldnames=long_rows[0].keys())
    writer.writeheader()
    writer.writerows(long_rows)
with (out/"t1_paired_frames.jsonl").open("w") as f:
    for k,v in paired_frames.items():
        for row in v:
            f.write(json.dumps(dict(run=k, **row), allow_nan=False)+"\n")
(out/"t1_geometry.json").write_text(json.dumps({"archive":str(archive), "coverage":coverage,"runs":data},
                                              indent=2, allow_nan=False)+"\n")

fig, axes = plt.subplots(2, 2, figsize=(11, 7.5), layout="constrained")
for ax, (metric, title) in zip(axes.flat, (("dx","Longitudinal error (m)"),
       ("dy","Lateral error (m)"),("heading_delta_deg","Chord heading error (deg)"),
       ("curvature_delta","Three-point curvature error (1/m)"))):
    for stage in stages[:3]:
        points = data["lane03_empty"]["phases"][stage]["per_point"]
        ax.plot(range(1,11), [r[f"{metric}_median"] for r in points], "o-", label=f"{stage} m")
    ax.axhline(0, color="0.4", lw=.8)
    ax.axvspan(.7, 4.3, color="#cadfcc", alpha=.3)
    ax.set(xlabel="Waypoint number", ylabel=title, xticks=np.arange(1,11))
    ax.legend()
fig.suptitle("T1 lane 03 no-op: model minus expert at the same observed vehicle pose")
fig.savefig(out/"t1_waypoint_errors.png", dpi=150)
print("T1 paired frames", {k:len(v) for k,v in paired_frames.items()}, "coverage frames", len(labels))
