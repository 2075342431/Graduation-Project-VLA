"""Summarize fixed-controller rollout traces from the orchard dynamic pilot."""

import argparse
import json
import math
from pathlib import Path

import h5py
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def longest_run(values):
    run = best = 0
    for value in values:
        run = run+1 if value else 0
        best = max(best, run)
    return best


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    figure, axes = plt.subplots(2, 2, figsize=(12, 8), layout="constrained")
    results = []
    for folder in ("eval_baseline_new", "eval_aggregated"):
        paths = sorted((args.root / folder).glob("*.h5"))
        if len(paths) != (2 if folder == "eval_baseline_new" else 4):
            raise RuntimeError(f"{folder} 评估数据不全")
        for path in paths:
            with h5py.File(path) as archive:
                summary = json.loads(archive.attrs["summary"])
                task = json.loads(archive.attrs["task_config"])
                ticks = [json.loads(s) for s in archive["ticks"].asstr()[:]]
            assert len(ticks) == summary["frames"]
            goal = task["goal"][:2]
            radius = task["stop_zone"]["radius"]
            trajectory = np.asarray([r["pose_xy_yaw"][:2] for r in ticks])
            distances = np.linalg.norm(trajectory-goal, axis=1)
            predicts = [(i, r) for i, r in enumerate(ticks) if r["stop_probability"] is not None]
            in_zone = [r for i, r in predicts if distances[i] < radius]
            model_stop = next((r for r in ticks if r["stop_reason"] == "model_stop"), None)
            first_enter = next((r["sim_s"] for i, r in enumerate(ticks) if distances[i] < radius), None)
            results.append({
                "set": folder, "trace": str(path), "task": task["name"],
                "success": summary["stop_reason"] == "model_stop" and summary["settled_correct_1s"],
                "stop_reason": summary["stop_reason"], "final_distance_m": summary["final_distance_m"],
                "final_wrong_distance_m": summary["final_wrong_distance_m"],
                "closest_distance_m": float(distances.min()), "first_enter_sim_s": first_enter,
                "inside_prediction_frames": len(in_zone),
                "inside_peak_stop": max((r["stop_probability"] for r in in_zone), default=None),
                "inside_longest_run": longest_run(distances[i] < radius and r["stop_probability"] >= .5
                                                 for i, r in predicts),
                "lock_distance_m": math.dist(model_stop["pose_xy_yaw"][:2], goal) if model_stop else None,
                "lock_sim_s": model_stop["sim_s"] if model_stop else None,
                "lock_vx_m_s": model_stop["vx_vy_w"][0] if model_stop else None,
            })
            column = int(task["name"].startswith("new_"))
            color = "tab:blue" if task["name"].endswith("left") else "tab:orange"
            style = "--" if folder == "eval_baseline_new" else "-"
            name = task["name"] + (" base" if style == "--" else " agg")
            axes[0, column].plot(*trajectory.T, color=color, linestyle=style, label=name)
            axes[0, column].scatter(*trajectory[-1], color=color, marker="x")
            axes[0, column].add_patch(plt.Circle(goal, radius, fill=False, ls=":", ec=color, alpha=.5))
            axes[1, column].plot([r["sim_s"] for _, r in predicts],
                                [r["stop_probability"] for _, r in predicts], color=color, ls=style)
            axes[1, column].scatter([r["sim_s"] for r in in_zone],
                                   [r["stop_probability"] for r in in_zone], s=10, c=color)
    for column, title in enumerate(("Original starts (regression)", "One new start, two instructions")):
        axes[0, column].set(xlabel="world x (m)", ylabel="world y (m)", title=title)
        axes[0, column].set_aspect("equal")
        axes[0, column].legend(fontsize=8)
        axes[1, column].set(xlabel="simulation time (s)", ylabel="Stop probability", ylim=(-.03, 1.03))
        axes[1, column].axhline(.5, ls=":", c=".35")
    with args.out.open("x") as output:
        json.dump(results, output, indent=2, ensure_ascii=False, allow_nan=False)
    figure.savefig(args.out.with_suffix(".png"), dpi=170)
    for row in results:
        print(row)


if __name__ == "__main__":
    main()
