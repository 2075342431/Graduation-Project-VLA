"""Summarize complete trials from fixed protocols and verify matched training."""
import json
import math
import sys
from pathlib import Path

import h5py
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

out = Path(sys.argv[1])
previous = Path("data/qa/lawanle_interventions_uBvmYvwT")

def read_json(path):
    return json.loads(path.read_text())

def read_lines(path):
    with path.open() as f:
        return [json.loads(line) for line in f]

def distribution(index, arc):
    idx = np.asarray(index)
    return {"samples": len(idx), "index_p05_p50_p95": np.quantile(idx, [.05,.5,.95]).tolist(),
            "time_p05_p50_p95_s": np.quantile(.5*idx, [.05,.5,.95]).tolist(),
            "arc_p05_p50_p95_m": np.quantile(arc, [.05,.5,.95]).tolist(),
            "fraction_after_wp4": float((idx > 4).mean())}

t1 = []
paths_t1 = {}
for scene in ("modern_orchard_refined_seed_42_final", "apple_orchard_seed_43"):
    parent = out/f"T1_{scene}"
    if not (parent/"summary.json").exists():
        continue
    for row in read_json(parent/"summary.json"):
        case = parent/row["run"]
        track = read_lines(case/"tracking.jsonl")
        trace = np.loadtxt(case/"odometry.csv", delimiter=",", skiprows=1)
        task = read_json(case/"task.json")
        goal = task["goal"]
        dist = np.linalg.norm(trace[:,1:3] - goal[:2],axis=1)
        entered = np.flatnonzero(dist <= .3)
        yaw = (trace[:,3] - goal[2] + np.pi) % (2*np.pi) - np.pi
        last_settle = 0.
        last_stamp = trace[-1,0]
        for r, d, h in zip(trace[::-1], dist[::-1], yaw[::-1]):
            if d > .3 or abs(h) > np.deg2rad(15) or abs(r[4]) >= .05 or last_stamp-r[0] > .25:
                break
            last_settle = trace[-1,0]-r[0]
            last_stamp = r[0]
        row.update({"approach_by_project_0p30": bool(len(entered)),
                    "held_project_terminal_s": float(last_settle),
                    "project_goal_heading_error_deg": float(abs(np.rad2deg(yaw[-1]))),
                    "project_success": bool(last_settle>=1. and row["termination"]=="model_stop"
                                            and row["physx_obstacle_contact"] is False),
                    "project_advanced_past_goal": bool(len(entered) and (dist[entered[0]:] > .30).any()),
                    "selection": distribution([r["lookahead_index"] for r in track], [r["effective_arc_m"] for r in track]),
                    "recording": str(case), "layout": scene})
        paths_t1[row["run"]] = (task, trace)
        t1.append(row)

t3 = []
paths_t3 = {}
old_report = read_json(previous/"summary.json")
for layout in ("orchard_s000", "orchard_s075"):
    parent = out/layout
    if not (parent/"protocol.json").exists():
        continue
    protocol = read_json(parent/"protocol.json")
    for arm, name, other_name, split in protocol["plans"]:
        path = parent/f"{name}_{arm}.h5"
        telemetry = path.with_suffix(".physics.json")
        if not path.is_file() or not telemetry.is_file():
            continue
        physics = read_json(telemetry)
        with h5py.File(path) as f:
            summary = json.loads(f.attrs["summary"])
            ticks = [json.loads(line) for line in f["ticks"].asstr()[:]]
            paired_frames = len(f["rgb"]) == len(f["scan"]) == len(ticks)
            assert paired_frames
        task, other = protocol["tasks"][name], protocol["tasks"][other_name]
        goal, wrong = task["goal"][:2], other["goal"][:2]
        stop_radius = task["stop_zone"]["radius"]
        poses = np.array([r["pose_xy_yaw"] for r in ticks])
        distances = np.linalg.norm(poses[:,:2]-goal,axis=1)
        wrong_distances = np.linalg.norm(poses[:,:2]-wrong,axis=1)
        t = np.array([r["sim_s"] for r in ticks])
        motion = np.array([r["vx_vy_w"] for r in ticks])
        still = (np.linalg.norm(motion[:,:2],axis=1)<.05)&(abs(motion[:,2])<.08)
        entered = np.flatnonzero(distances<stop_radius)
        lock = next((i for i,r in enumerate(ticks) if r.get("stop_reason")=="model_stop"), None)
        terminal = next((i for i,r in enumerate(ticks) if r.get("stop_reason") is not None), None)
        actual = [r for r in ticks if r.get("lookahead_index") is not None and r.get("stop_reason") is None]
        def final_suffix(good):
            if not good[-1]:
                return 0.
            start = len(t)-1
            while start>0 and good[start-1] and t[start]-t[start-1] <= .25:
                start -= 1
            return float(t[-1]-t[start])
        in_zone_dwell = final_suffix(still & (distances<stop_radius))
        wrong_dwell = final_suffix(still & (wrong_distances<other["stop_zone"]["radius"]))
        obstacle_contacts = physics["after"]-physics["before"]
        result = {"arm":arm, "task":name, "layout":layout, "split":split, "trace":str(path),
            "frame_count":len(ticks), "started_pose":poses[0].tolist(),
            "termination":summary["stop_reason"], "goal_entered":bool(len(entered)),
            "enter_time_s":float(t[entered[0]]) if len(entered) else None,
            "lock_time_s":float(t[lock]) if lock is not None else None,
            "lock_distance_m":float(distances[lock]) if lock is not None else None,
            "early_lock":bool(lock is not None and (not len(entered) or lock<entered[0])),
            "left_zone_after_entry":bool(len(entered) and (distances[entered[0]:]>=stop_radius).any()),
            "in_zone_still_final_s":in_zone_dwell, "in_wrong_zone_still_final_s":wrong_dwell,
            "wrong_goal_stop":bool(lock is not None and wrong_dwell>=1.),
            "settled_1s":bool(in_zone_dwell>=1.), "settled_2s":bool(in_zone_dwell>=2.),
            "passed_historical_judge":bool(lock is not None and summary["settled_correct_1s"]),
            "success":bool(lock is not None and not obstacle_contacts and in_zone_dwell>=1.),
            "terminal_tail_s":float(t[-1]-t[terminal]) if terminal is not None else None,
            "final_distance_m":float(distances[-1]), "min_distance_m":float(distances.min()),
            "max_p_outside_before_entry":max([r["stop_probability"] for i,r in enumerate(ticks)
              if (not len(entered) or i<entered[0]) and r.get("stop_probability") is not None],default=None),
            "tree_contacts":obstacle_contacts, "safety_stop":summary["stop_reason"]=="safety_scan",
            "selection":distribution([r["lookahead_index"] for r in actual], [r["lookahead_arc_m"] for r in actual]),
            "min_lidar_m":min((r["front_min_m"] for r in ticks if r.get("front_min_m") is not None),default=None)}
        if split=="recheck" and arm in ("Aplus","Bmatched"):
            old = next(r for r in old_report["T3"] if r["group"]==arm+"_independent")
            result["historical_recheck"] = {k:old[k] for k in ("reason","final_distance_m","settled_1s","success","brake")}
        t3.append(result)
        paths_t3[(name,arm)] = (poses, task, other)

training = {}
a = read_json(out/"T1_equal/summary.json")
b = read_json(out/"T1_near/summary.json")
assert a["training"] == b["training"]
assert (a["train"], a["val"]) == (b["train"], b["val"])
def without_horizon(group):
    return {k:v for k,v in group.items() if k!="waypoint_horizon_weights"}
assert without_horizon(a["config"]) == without_horizon(b["config"])
training["T1"] = {"matched":a["training"], "train":a["train"],"val":a["val"],
                  "horizon_equal":a["config"]["waypoint_horizon_weights"],
                  "horizon_near":b["config"]["waypoint_horizon_weights"]}
fit_names = ("Aplus","Bmatched","T3_near","Cmatched","Dmatched")
fit_files = {arm:(previous if arm in fit_names[:2] else out)/f"fit_{arm}.json" for arm in fit_names}
models = {arm:read_json(f)["results"]["language"] for arm,f in fit_files.items()}
training["T3"] = []
for seed in range(3):
    rows = {arm:values[seed]["training"] for arm,values in models.items()}
    keys = ("optimizer_steps", "batch_sizes","initial_weights_sha256","learning_rate","schedule",
            "stop_loss_weight","positive_bce_weight","tail_handling")
    reference = {k:rows["Bmatched"][k] for k in keys}
    assert all({k:r[k] for k in keys}==reference for r in rows.values())
    assert rows["Bmatched"]["sampling"]==rows["T3_near"]["sampling"]
    training["T3"].append({"seed":seed,"shared":reference,
                           "sampling":{k:v["sampling"] for k,v in rows.items()}})
(out/"results.json").write_text(json.dumps({"T1":t1,"T3":t3,"training":training},indent=2,allow_nan=False)+"\n")

if t1:
    fig, axes = plt.subplots(1,3,figsize=(13,5),layout="constrained",sharey=False)
    for ax,case in zip(axes,dict.fromkeys(r["case"] for r in t1)):
        for row in t1:
            if row["case"]!=case:
                continue
            task, pos = paths_t1[row["run"]]
            x0,y0=task["centerline"][0]
            ax.plot(pos[:,1]-x0,pos[:,2]-y0,label=row["arm"])
            ax.scatter(pos[-1,1]-x0,pos[-1,2]-y0,marker="x")
        ax.axhline(0,c="0.4",ls=":")
        ax.axvline(task["goal"][0]-x0,c="0.55",ls="--")
        ax.set(xlabel="Distance along row (m)",ylabel="Cross-track position (m)",title=case)
        ax.legend()
    fig.savefig(out/"t1_closed_loop.png",dpi=150)
if t3:
    fig, axes=plt.subplots(2,2,figsize=(13,8),layout="constrained")
    for ax,task_name in zip(axes.flat,("fresh_right","pair03_left","layout_left","layout_right")):
        for row in t3:
            if row["task"]!=task_name:
                continue
            pos, task, other = paths_t3[(task_name,row["arm"])]
            line, = ax.plot(*pos[:,:2].T,label=row["arm"])
            ax.scatter(*pos[-1,:2],marker="x",color=line.get_color())
        if not any(row["task"]==task_name for row in t3): continue
        ax.add_patch(plt.Circle(task["goal"][:2],.4,fill=False,ls="--",ec="#386349"))
        ax.add_patch(plt.Circle(other["goal"][:2],.4,fill=False,ls=":",ec="0.55"))
        ax.set(xlabel="World X (m)",ylabel="World Y (m)",title=task_name,aspect="equal")
        ax.legend(fontsize="small")
    fig.savefig(out/"t3_closed_loop.png",dpi=150)
print(f"Matrix summarized with {len(t1)} T1 and {len(t3)} T3 episodes")
