"""Plot VLA trajectories: XY path, lateral deviation, speed and nearest obstacle.

Inputs (choose one):
  --csv data/vla_runs/run_*.csv          recorded by record_vla_run.sh
  --eval-json data/eval_vla/eval_*.json  recorded by eval_vla.sh
  --bridge-log logs/field_s000_livestream.log   bridge status lines (1 Hz)

Optional:
  --tasks configs/tasks/generated/field_train.json --layout field_s000
  overlays the task centerline / spawn / goal / stop zone and computes the
  signed lateral deviation to that centerline.
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import math
import re
from pathlib import Path

import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

BRIDGE_RE = re.compile(
    r"\[\s*([0-9.]+)s\]\s+pos=\(([-0-9.]+),([-0-9.]+)\)\s+yaw=\s*([-0-9.]+)"
    r"\s+cmd=\(([-0-9.]+),([-0-9.]+)\).*?scan_min=([-0-9.a-z]+)")


def load_tasks(path, layout="", name=""):
    if not path:
        return []
    cfg = json.loads(Path(path).read_text())
    tasks = cfg.get("tasks", [])
    if layout:
        tasks = [t for t in tasks if t.get("layout_id") == layout]
    if name:
        tasks = [t for t in tasks if t.get("name") == name]
    return tasks


def task_points(task):
    pts = np.asarray(task.get("centerline") or [], dtype=float)
    if pts.ndim != 2 or len(pts) < 2:
        pts = np.asarray(task.get("spawn", [])[:2] + task.get("goal", [])[:2],
                         dtype=float).reshape(-1, 2)
        if len(pts) != 2:
            return None
    return pts


def pick_task(tasks, start, task_name=""):
    if task_name:
        for t in tasks:
            if t.get("name") == task_name:
                return t
    best, best_d = None, float("inf")
    for t in tasks:
        spawn = t.get("spawn") or [t.get("goal", [0, 0])[0], t.get("goal", [0, 0])[1]]
        d = math.hypot(spawn[0] - start[0], spawn[1] - start[1])
        if d < best_d:
            best, best_d = t, d
    return best


def read_csv(path):
    rows = []
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            if not r.get("sim_t"):
                continue
            rows.append({
                "t": float(r["sim_t"]), "x": float(r["x"]), "y": float(r["y"]),
                "yaw": float(r["yaw"]), "v": float(r["v"]), "w": float(r["w"]),
                "cmd_v": float(r["cmd_v"]), "cmd_w": float(r["cmd_w"]),
                "scan_min": float(r["scan_min"]), "seg": int(r["segment"]),
                "instruction": r.get("instruction", ""),
            })
    segs = {}
    for r in rows:
        segs.setdefault(r["seg"], []).append(r)
    return list(segs.values())


def read_bridge_log(path):
    rows = []
    for line in open(path, errors="replace"):
        m = BRIDGE_RE.search(line)
        if not m:
            continue
        scan = float("inf") if m.group(7).startswith(("inf", "nan")) else float(m.group(7))
        rows.append({"t": float(m.group(1)), "x": float(m.group(2)), "y": float(m.group(3)),
                     "yaw": float(m.group(4)), "v": float("nan"), "w": float("nan"),
                     "cmd_v": float(m.group(5)), "cmd_w": float(m.group(6)),
                     "scan_min": scan, "instruction": ""})
    segs, cur = [], []
    for r in rows:
        if cur and (r["t"] < cur[-1]["t"] - 1e-3
                    or math.hypot(r["x"] - cur[-1]["x"], r["y"] - cur[-1]["y"]) > 1.5):
            if len(cur) >= 5:
                segs.append(cur)
            cur = []
        cur.append(r)
    if len(cur) >= 5:
        segs.append(cur)
    return segs


def read_eval(path):
    data = json.loads(Path(path).read_text())
    segs = []
    for r in data.get("results", []):
        traj = r.get("traj") or []
        if len(traj) < 2:
            continue
        rows = []
        for p in traj:
            t, x, y, yaw, v, w = p[:6]
            rows.append({"t": t, "x": x, "y": y, "yaw": yaw, "v": v, "w": w,
                         "cmd_v": float("nan"), "cmd_w": float("nan"),
                         "scan_min": float("nan"), "instruction": r.get("instruction", "")})
        task = dict(r)
        task["name"] = r.get("task", "")
        segs.append({"rows": rows, "task": task})
    return segs


def trim_segment(rows, split_gap=15.0):
    """Keep only moving stretches; long idle gaps become separate segments."""
    def moving(i):
        r = rows[i]
        if abs(r["cmd_v"]) > 0.02:
            return True
        if np.isfinite(r["v"]) and abs(r["v"]) > 0.02:
            return True
        if i > 0:
            dt = r["t"] - rows[i - 1]["t"]
            d = math.hypot(r["x"] - rows[i - 1]["x"], r["y"] - rows[i - 1]["y"])
            return dt > 1e-6 and d / dt > 0.02
        return False

    idx = [i for i in range(len(rows)) if moving(i)]
    if len(idx) < 2:
        return []
    groups, cur = [], [idx[0]]
    for i in idx[1:]:
        if rows[i]["t"] - rows[cur[-1]]["t"] > split_gap:
            groups.append(cur)
            cur = []
        cur.append(i)
    groups.append(cur)
    out = []
    for g in groups:
        seg = rows[g[0]:g[-1] + 1]
        if len(seg) >= 5:
            out.append(seg)
    return out


def lateral_deviation(center, pts):
    cum = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(center, axis=0), axis=1))])
    out_s, out_d = [], []
    for p in pts:
        best = (float("inf"), 0.0, 0.0)
        for i in range(len(center) - 1):
            a, b = center[i], center[i + 1]
            v = b - a
            l2 = float(v @ v)
            u = 0.0 if l2 <= 1e-12 else float(np.clip((p - a) @ v / l2, 0.0, 1.0))
            q = a + u * v
            d = float(np.linalg.norm(p - q))
            cross = float(v[0] * (p[1] - a[1]) - v[1] * (p[0] - a[0]))
            signed = d if cross >= 0 else -d
            if d < best[0]:
                best = (d, cum[i] + u * (cum[i + 1] - cum[i]), signed)
        out_s.append(best[1])
        out_d.append(best[2])
    return np.asarray(out_s), np.asarray(out_d)


def plot_segment(rows, task, out_path, tag):
    t = np.array([r["t"] for r in rows])
    x = np.array([r["x"] for r in rows])
    y = np.array([r["y"] for r in rows])
    v = np.array([r["v"] for r in rows])
    cmd_v = np.array([r["cmd_v"] for r in rows])
    scan = np.array([r["scan_min"] for r in rows])
    t0 = t[0]
    rel_t = t - t0
    path_len = float(np.sum(np.linalg.norm(np.diff(np.c_[x, y], axis=0), axis=1)))

    if not np.isfinite(v).any():
        dt = np.diff(t)
        dist = np.linalg.norm(np.diff(np.c_[x, y], axis=0), axis=1)
        v_est = np.divide(dist, dt, out=np.zeros_like(dist), where=dt > 1e-6)
        v_est = np.r_[v_est, v_est[-1] if len(v_est) else 0.0]
        kernel = np.ones(3) / 3.0
        v = np.convolve(v_est, kernel, mode="same")
        speed_label = "speed from odom [m/s]"
    else:
        speed_label = "odom v [m/s]"

    fig = plt.figure(figsize=(14, 8.5))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.15, 1.0])
    ax_xy = fig.add_subplot(gs[0, :])
    ax_dev = fig.add_subplot(gs[1, 0])
    ax_v = fig.add_subplot(gs[1, 1])

    center = task_points(task) if task else None
    dev = None
    if center is not None:
        ax_xy.plot(center[:, 0], center[:, 1], "k--", lw=1.2, label="centerline")
        s, dev = lateral_deviation(center, np.c_[x, y])
        order = np.argsort(s)
        ax_dev.plot(s[order], dev[order], color="tab:red", lw=1.5)
        ax_dev.axhline(0.0, color="k", lw=0.8)
        ax_dev.fill_between(s[order], 0, dev[order], color="tab:red", alpha=0.15)
        ax_dev.set_xlabel("arc length along centerline [m]")
        ax_dev.set_ylabel("signed lateral deviation [m]")
        ax_dev.set_title(f"lateral RMSE {np.sqrt(np.mean(dev ** 2)):.3f} m, "
                         f"max {np.max(np.abs(dev)):.3f} m")
        lim = max(0.05, 1.2 * float(np.max(np.abs(dev))))
        ax_dev.set_ylim(-lim, lim)
        ax_dev.grid(alpha=0.3)

        spawn = task.get("spawn") or []
        goal = task.get("goal") or []
        if len(spawn) >= 2:
            ax_xy.plot(spawn[0], spawn[1], "go", ms=8, label="spawn")
        if len(goal) >= 2:
            ax_xy.plot(goal[0], goal[1], "r*", ms=12, label="goal")
        zone = task.get("stop_zone") or {}
        if len(goal) >= 2 and zone.get("radius"):
            ax_xy.add_patch(plt.Circle((goal[0], goal[1]), float(zone["radius"]),
                                       fill=False, color="r", ls=":", lw=1.2,
                                       label="stop zone"))
    else:
        ax_dev.plot(rel_t, v, color="tab:green", lw=1.5)
        ax_dev.set_xlabel("sim time [s]")
        ax_dev.set_ylabel("speed [m/s]")
        ax_dev.set_title("no centerline/task given")
        ax_dev.grid(alpha=0.3)

    sc = ax_xy.scatter(x, y, c=rel_t, cmap="viridis", s=10, zorder=3)
    ax_xy.plot(x, y, color="gray", lw=0.8, alpha=0.6)
    ax_xy.plot(x[0], y[0], "o", color="lime", ms=8, label="run start")
    ax_xy.plot(x[-1], y[-1], "X", color="magenta", ms=10, label="run end")
    fig.colorbar(sc, ax=ax_xy, label="sim time [s]", shrink=0.8)
    ax_xy.set_xlabel("x [m]")
    ax_xy.set_ylabel("y [m]")
    ax_xy.set_aspect("equal", adjustable="datalim")
    ax_xy.grid(alpha=0.3)
    ax_xy.legend(loc="best", fontsize=8)

    ax_v.plot(rel_t, v, color="tab:green", label=speed_label)
    if np.isfinite(cmd_v).any():
        ax_v.plot(rel_t, cmd_v, color="tab:blue", ls="--", alpha=0.8, label="cmd v")
    ax_v.set_xlabel("sim time [s]")
    ax_v.set_ylabel("speed [m/s]")
    ax_v.grid(alpha=0.3)
    ax_v.legend(fontsize=8)
    ax_v2 = ax_v.twinx()
    ax_v2.plot(rel_t, scan, color="tab:orange", lw=1.0, alpha=0.8, label="scan min")
    ax_v2.set_ylabel("nearest obstacle [m]")
    ax_v2.axhline(0.35, color="tab:orange", ls=":", lw=1.0)

    name = task.get("name") if task else tag
    title = f"{name} | {rel_t[-1]:.1f} sim s | path {path_len:.2f} m"
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(out_path, dpi=140)
    plt.close(fig)

    stats = {
        "task": name, "duration_sim": float(rel_t[-1]), "path_len": path_len,
        "mean_speed": float(np.nanmean(np.abs(v))) if np.isfinite(v).any() else None,
        "lateral_rmse": float(np.sqrt(np.mean(dev ** 2))) if dev is not None else None,
        "lateral_max": float(np.max(np.abs(dev))) if dev is not None else None,
        "goal": task.get("goal") if task else None,
    }
    if task and task.get("goal") and len(task["goal"]) >= 2:
        stats["final_goal_dist"] = float(math.hypot(x[-1] - task["goal"][0],
                                                    y[-1] - task["goal"][1]))
    return stats


def main():
    ap = argparse.ArgumentParser()
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--csv")
    src.add_argument("--eval-json")
    src.add_argument("--bridge-log")
    ap.add_argument("--tasks", default="")
    ap.add_argument("--layout", default="")
    ap.add_argument("--task", default="", help="按任务名强制匹配")
    ap.add_argument("--out", default="data/vla_plots")
    ap.add_argument("--max-segments", type=int, default=6)
    ap.add_argument("--min-rows", type=int, default=5)
    ap.add_argument("--split-gap", type=float, default=15.0,
                    help="静止超过该仿真秒数就切成两段")
    args = ap.parse_args()

    tasks = load_tasks(args.tasks, args.layout, args.task)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    stamp = dt.datetime.now().strftime("%Y%m%d_%H%M%S")

    if args.csv:
        segs = read_csv(args.csv)
        source = Path(args.csv).stem
        items = []
        for i, rows in enumerate(segs):
            for j, part in enumerate(trim_segment(rows, args.split_gap)):
                task = pick_task(tasks, (part[0]["x"], part[0]["y"]))
                items.append((part, task, f"{source}_seg{i}_{j}"))
    elif args.bridge_log:
        segs = read_bridge_log(args.bridge_log)
        source = Path(args.bridge_log).stem
        items = []
        for i, rows in enumerate(segs):
            for j, part in enumerate(trim_segment(rows, args.split_gap)):
                task = pick_task(tasks, (part[0]["x"], part[0]["y"]))
                items.append((part, task, f"{source}_seg{i}_{j}"))
    else:
        segs = read_eval(args.eval_json)
        source = Path(args.eval_json).stem
        items = []
        for i, item in enumerate(segs):
            task = item.get("task") or pick_task(tasks, (item["rows"][0]["x"],
                                                         item["rows"][0]["y"]))
            items.append((item["rows"], task, f"{source}_{task.get('name', i) if task else i}"))

    items.sort(key=lambda it: it[0][-1]["t"] - it[0][0]["t"], reverse=True)
    items = items[:args.max_segments]
    if not items:
        raise SystemExit("no usable trajectory segments")

    for rows, task, tag in items:
        safe = "".join(c if c.isalnum() or c in "-_." else "_" for c in str(tag))
        path = out / f"plot_{stamp}_{safe}.png"
        stats = plot_segment(rows, task, path, tag)
        msg = (f"{path} | sim {stats['duration_sim']:.1f}s path {stats['path_len']:.2f}m")
        if stats["mean_speed"] is not None:
            msg += f" v_mean {stats['mean_speed']:.3f}m/s"
        if stats["lateral_rmse"] is not None:
            msg += (f" | dev RMSE {stats['lateral_rmse']:.3f}m "
                    f"max {stats['lateral_max']:.3f}m")
        if stats.get("final_goal_dist") is not None:
            msg += f" | final goal dist {stats['final_goal_dist']:.2f}m"
        print(msg, flush=True)


if __name__ == "__main__":
    main()
