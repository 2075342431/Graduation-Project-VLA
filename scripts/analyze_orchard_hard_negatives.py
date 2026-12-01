"""Build the four-group fixed-controller comparison from orchard rollout logs."""

import argparse
import json
import math
from pathlib import Path

import h5py
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt


TRIALS = ("pair03_left", "pair03_right", "new_left", "new_right", "fresh_left", "fresh_right")


def speed(row):
    vx, vy, _ = row["vx_vy_w"]
    return abs(vx) if vy is None else math.hypot(vx, vy)


def read_trace(folder, task):
    stem = folder / f"{task}_eval"
    h5 = stem.with_suffix(".h5")
    if h5.exists():
        with h5py.File(h5) as file:
            summary = json.loads(file.attrs["summary"])
            ticks = [json.loads(row) for row in file["ticks"].asstr()[:]]
        return h5, summary, ticks
    summary = json.loads((folder / f"smoke_{task}.json").read_text())
    source = Path(summary["trace"])
    rows = [json.loads(row) for row in source.read_text().splitlines()]
    for row in rows:
        v, w = row["actual_v_w"]
        row["vx_vy_w"] = [v, None, w]
    return source, summary, rows


def summarize(group, task, other, source, summary, rows, archived):
    goal, wrong = task["goal"][:2], other["goal"][:2]
    radius, wrong_radius = task["stop_zone"]["radius"], other["stop_zone"]["radius"]
    distances = [math.dist(r["pose_xy_yaw"][:2], goal) for r in rows]
    entered = next((i for i, d in enumerate(distances) if d < radius), None)
    lock = next((i for i, r in enumerate(rows) if r.get("stop_reason") == "model_stop"), None)
    last = rows[-1]
    tail = [r for r in rows if r["sim_s"] >= last["sim_s"]-1]
    settled = (last["sim_s"]-tail[0]["sim_s"] >= .85
               and all(speed(r) < .05 and abs(r["vx_vy_w"][2]) < .08 for r in tail))
    settled_correct = settled and all(math.dist(r["pose_xy_yaw"][:2], goal) < radius for r in tail)
    settled_wrong = settled and all(math.dist(r["pose_xy_yaw"][:2], wrong) < wrong_radius for r in tail)
    predicted = [(i, r["stop_probability"]) for i, r in enumerate(rows) if r.get("stop_probability") is not None]
    p_inside = [p for i, p in predicted if distances[i] < radius]
    streak = best = 0
    for i, p in predicted:
        streak = streak+1 if distances[i] < radius and p >= .5 else 0
        best = max(best, streak)
    return {
        "group": group, "task": task["name"], "trace": str(source), "archived": archived,
        "split": "regression" if task["name"].startswith("pair") else "independent",
        "reason": summary["stop_reason"], "success": lock is not None and settled_correct,
        "premature": lock is not None and (entered is None or lock < entered),
        "overshot": entered is not None and max(distances[entered:]) >= radius,
        "wrong_stop": lock is not None and settled_wrong,
        "ever_in_correct_zone": entered is not None,
        "entered_sim_s": rows[entered]["sim_s"] if entered is not None else None,
        "first_lock_pose": rows[lock]["pose_xy_yaw"] if lock is not None else None,
        "first_lock_sim_s": rows[lock]["sim_s"] if lock is not None else None,
        "first_lock_distance_m": distances[lock] if lock is not None else None,
        "first_lock_actual_vx_m_s": rows[lock]["vx_vy_w"][0] if lock is not None else None,
        "peak_stop_in_zone": max(p_inside, default=None),
        "longest_stop_streak_in_zone": best,
        "peak_stop_before_entry": max((p for i, p in predicted if entered is None or i < entered), default=None),
        "closest_distance_m": min(distances), "final_pose": last["pose_xy_yaw"],
        "final_distance_m": distances[-1], "final_wrong_distance_m": math.dist(last["pose_xy_yaw"][:2], wrong),
        "settled_1s": settled,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--previous", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    tasks = {t["name"]: t for t in json.loads((args.root / "eval_tasks.json").read_text())["tasks"]}
    figure, axes = plt.subplots(2, 3, figsize=(14, 8), layout="constrained")
    results = []
    for index, name in enumerate(TRIALS):
        axis = axes[index % 2, index // 2]
        task = tasks[name]
        other = tasks[name.rsplit("_", 1)[0] + ("_right" if name.endswith("_left") else "_left")]
        axis.add_patch(plt.Circle(task["goal"][:2], task["stop_zone"]["radius"],
                                  fill=False, ls=":", ec="0.3"))
        axis.add_patch(plt.Circle(other["goal"][:2], other["stop_zone"]["radius"],
                                  fill=False, ls=":", ec="0.65"))
        for group in ("A", "B", "C", "D"):
            archived = group in "AB" and index < 4
            if not archived:
                folder = args.root / (f"eval_{group}_fresh" if group in "AB" else f"eval_{group}")
            elif group == "A":
                folder = args.baseline if index < 2 else args.previous / "eval_baseline_new"
            else:
                folder = args.previous / "eval_aggregated"
            source, summary, rows = read_trace(folder, name)
            result = summarize(group, task, other, source, summary, rows, archived)
            results.append(result)
            xy = np.array([r["pose_xy_yaw"][:2] for r in rows])
            line, = axis.plot(*xy.T, label=group)
            axis.scatter(*xy[-1], c=line.get_color(), marker="x")
        axis.set(xlabel="world x (m)", ylabel="world y (m)", title=name)
        axis.set_aspect("equal")
        axis.legend(loc="best")
    metrics = {}
    for group in ("A", "B", "C", "D"):
        metrics[group] = {}
        for split in ("regression", "independent"):
            selected = [r for r in results if r["group"] == group and r["split"] == split]
            metrics[group][split] = {"n": len(selected)}
            for metric in ("success", "premature", "overshot", "wrong_stop", "ever_in_correct_zone"):
                metrics[group][split][metric] = sum(r[metric] for r in selected)
    with args.out.open("x") as output:
        json.dump({"metrics": metrics, "trials": results}, output, indent=2, allow_nan=False)
    figure.savefig(args.out.with_suffix(".png"), dpi=160)
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
