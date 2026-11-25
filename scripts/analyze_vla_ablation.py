"""Summarize VLA ablation JSONs (rule-only batch and instruction counterfactual).

Usage:
  /isaac-sim/python.sh scripts/analyze_vla_ablation.py data/eval_vla/rule_base ...
  ... --control <a json> --compare <b json> ...
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np


def load(path):
    return json.loads(Path(path).read_text())["results"]


def load_one(path):
    return load(path)[0]


def wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


def summarize(r):
    tr = np.asarray(r.get("traj", []), dtype=np.float64)
    if tr.size == 0:
        return {}
    t, x, y, yaw, v, w = tr.T
    seg = np.hypot(np.diff(x), np.diff(y))
    return {
        "travel": float(seg.sum()),
        "mean_v": float(np.mean(np.abs(v))),
        "mean_abs_w": float(np.mean(np.abs(w))),
        "yaw_change": float(wrap(yaw[-1] - yaw[0])),
        "dur": float(t[-1] - t[0]),
    }


def traj_divergence(a, b, until=40.0):
    """b 相对 a 的同仿真时刻位置偏差（按时间最近邻插值）。"""
    ta = np.asarray([row[0] for row in a.get("traj", [])], dtype=np.float64)
    pa = np.asarray([[row[1], row[2]] for row in a.get("traj", [])], dtype=np.float64)
    tb = np.asarray([row[0] for row in b.get("traj", [])], dtype=np.float64)
    pb = np.asarray([[row[1], row[2]] for row in b.get("traj", [])], dtype=np.float64)
    if ta.size < 2 or tb.size < 2:
        return float("nan"), float("nan")
    ta = ta - ta[0]
    tb = tb - tb[0]
    t0 = max(ta[0], tb[0])
    t1 = min(ta[-1], tb[-1], t0 + until)
    if t1 <= t0:
        return float("nan"), float("nan")
    ts = np.arange(t0, t1, 0.5)
    ax = np.interp(ts, ta, pa[:, 0])
    ay = np.interp(ts, ta, pa[:, 1])
    bx = np.interp(ts, tb, pb[:, 0])
    by = np.interp(ts, tb, pb[:, 1])
    d = np.hypot(ax - bx, ay - by)
    return float(np.sqrt(np.mean(d ** 2))), float(d.max())


def lateral_divergence(a, b, x0=3.0, x1=17.0):
    """同一纵向位置处的横向偏差 RMS/max（消除速度造成的沿轨错位）。"""
    pa = np.asarray([[row[1], row[2]] for row in a.get("traj", [])], dtype=np.float64)
    pb = np.asarray([[row[1], row[2]] for row in b.get("traj", [])], dtype=np.float64)
    if pa.shape[0] < 2 or pb.shape[0] < 2:
        return float("nan"), float("nan")
    lo = max(x0, pa[:, 0].min(), pb[:, 0].min())
    hi = min(x1, pa[:, 0].max(), pb[:, 0].max())
    if hi <= lo:
        return float("nan"), float("nan")
    xs = np.arange(lo, hi, 0.2)
    ya = np.interp(xs, pa[:, 0], pa[:, 1])
    yb = np.interp(xs, pb[:, 0], pb[:, 1])
    d = np.abs(ya - yb)
    return float(np.sqrt(np.mean(d ** 2))), float(d.max())


def fmt_row(name, r, s, div=None, lat=None):
    ok = "ok" if r.get("success") else "FAIL"
    line = (f"{name:16s} {ok:4s} dist={r.get('final_dist', float('nan')):5.2f} "
            f"dur={s.get('dur', float('nan')):5.1f}s travel={s.get('travel', 0):5.1f}m "
            f"v={s.get('mean_v', 0):4.2f} |w|={s.get('mean_abs_w', 0):4.2f} "
            f"dyaw={s.get('yaw_change', 0):+.2f} "
            f"cte={r.get('cte_final', float('nan')):+.3f} "
            f"min_scan={r.get('min_scan', float('nan')):4.2f}")
    if div is not None and not math.isnan(div[0]):
        line += f" divRMS={div[0]:.2f} divMax={div[1]:.2f}"
    if lat is not None and not math.isnan(lat[0]):
        line += f" latRMS={lat[0]:.2f} latMax={lat[1]:.2f}"
    return line


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("json", nargs="+")
    ap.add_argument("--control", default="", help="反事实对照 JSON 路径")
    args = ap.parse_args()

    control = load_one(args.control) if args.control else None
    for p in args.json:
        results = load(p)
        for r in results:
            s = summarize(r)
            div = traj_divergence(control, r) if control is not None else None
            lat = lateral_divergence(control, r) if control is not None else None
            name = Path(p).parent.name
            if len(results) > 1:
                name = f"{name}:{r.get('task', '?')}"
            print(fmt_row(name, r, s, div, lat))


if __name__ == "__main__":
    main()
