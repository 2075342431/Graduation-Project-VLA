"""HDF5 episode -> supervised waypoint samples for the first VLA-lite model."""

from __future__ import annotations

import json
import math
from pathlib import Path

import cv2
import h5py
import numpy as np
import torch
from torch.utils.data import Dataset

from vla.task_protocol import REFINED_V2, continuing_labels

IMG_H, IMG_W = 128, 224
HORIZON = 10
DT = 0.5
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

GOAL_SCALE = 5.0


def _decode_jpeg(buf):
    img = cv2.imdecode(np.asarray(buf, dtype=np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise RuntimeError("failed to decode rgb_jpeg")
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def _interp_pose(odom, yaw_unwrapped, t):
    """odom: [M,6] (t,x,y,yaw,v,w), yaw_unwrapped: [M]. Linear interp."""
    ts = odom[:, 0]
    if t <= ts[0]:
        i = 0
        return odom[0, 1], odom[0, 2], yaw_unwrapped[0], odom[0, 4]
    if t >= ts[-1]:
        i = len(ts) - 1
        return odom[-1, 1], odom[-1, 2], yaw_unwrapped[-1], odom[-1, 4]
    j = int(np.searchsorted(ts, t))
    i = j - 1
    a = (t - ts[i]) / max(ts[j] - ts[i], 1e-9)
    x = odom[i, 1] + a * (odom[j, 1] - odom[i, 1])
    y = odom[i, 2] + a * (odom[j, 2] - odom[i, 2])
    yaw = yaw_unwrapped[i] + a * (yaw_unwrapped[j] - yaw_unwrapped[i])
    v = odom[i, 4] + a * (odom[j, 4] - odom[i, 4])
    return x, y, yaw, v


def _to_ego(x, y, yaw, xg, yg):
    dx, dy = xg - x, yg - y
    c, s = math.cos(yaw), math.sin(yaw)
    return c * dx + s * dy, -s * dx + c * dy


def _path_errors(centerline, x, y, yaw):
    """最近路径段的有符号横向误差（左正）与航向误差，与 eval 同定义。"""
    pts = [(float(px), float(py)) for px, py in centerline]
    best = (float("inf"), 0.0, 0.0)
    for (x0, y0), (x1, y1) in zip(pts[:-1], pts[1:]):
        dx, dy = x1 - x0, y1 - y0
        d2 = dx * dx + dy * dy
        if d2 < 1e-9:
            continue
        a = max(0.0, min(1.0, ((x - x0) * dx + (y - y0) * dy) / d2))
        px, py = x0 + a * dx, y0 + a * dy
        dist = math.hypot(x - px, y - py)
        if dist < best[0]:
            seg_yaw = math.atan2(dy, dx)
            cte = -(x - px) * math.sin(seg_yaw) + (y - py) * math.cos(seg_yaw)
            heading = (yaw - seg_yaw + math.pi) % (2.0 * math.pi) - math.pi
            best = (dist, cte, heading)
    return best


def _sample_centerline(centerline, s_query):
    """Points on the polyline at the given arc lengths (clamped at the ends)."""
    pts = np.asarray(centerline, dtype=np.float64)
    seg = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    s = np.concatenate([[0.0], np.cumsum(seg)])
    out = np.empty((len(s_query), 2), dtype=np.float64)
    for k, q in enumerate(s_query):
        if q <= 0.0:
            out[k] = pts[0]
        elif q >= s[-1]:
            out[k] = pts[-1]
        else:
            j = int(np.searchsorted(s, q)) - 1
            a = (q - s[j]) / max(s[j + 1] - s[j], 1e-9)
            out[k] = pts[j] + a * (pts[j + 1] - pts[j])
    return out


def _project_arclength(centerline, x, y):
    pts = np.asarray(centerline, dtype=np.float64)
    seg = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    s = np.concatenate([[0.0], np.cumsum(seg)])
    best = (float("inf"), 0.0)
    for j in range(len(seg)):
        x0, y0 = pts[j]
        dx, dy = pts[j + 1] - pts[j]
        d2 = dx * dx + dy * dy
        if d2 < 1e-9:
            continue
        a = max(0.0, min(1.0, ((x - x0) * dx + (y - y0) * dy) / d2))
        px, py = x0 + a * dx, y0 + a * dy
        dist = math.hypot(x - px, y - py)
        if dist < best[0]:
            best = (dist, s[j] + a * seg[j])
    return best


def _centerline_waypoints(centerline, x, y, yaw, horizon, dt, speed,
                          min_speed=0.2, return_valid=False):
    """Ideal look-ahead path along the centerline from the current pose.

    The recorded expert corrects slowly, so its future odom gives tiny lateral
    targets; path-referenced waypoints give the recovery the controller needs.
    """
    _, s0 = _project_arclength(centerline, x, y)
    step = max(float(speed), min_speed) * dt
    query = s0 + step * np.arange(1, horizon + 1)
    pts = _sample_centerline(centerline, query)
    out = np.empty((horizon, 2), dtype=np.float32)
    for k, (px, py) in enumerate(pts):
        out[k] = _to_ego(x, y, yaw, px, py)
    if return_valid:
        length = np.linalg.norm(np.diff(centerline, axis=0), axis=1).sum()
        return out, query <= length
    return out


def _labels_from_centerline(f, n, cte_all, heading_all):
    """旧 episode 没有 cte/heading_err：用中心线 + 仿真位姿补出来。"""
    raw = f.attrs.get("centerline", "")
    if (cte_all is not None and heading_all is not None) or not raw:
        return cte_all, heading_all
    if "odom_at_img" not in f:
        return cte_all, heading_all
    cl = json.loads(raw)
    if len(cl) < 2:
        return cte_all, heading_all
    odo = np.asarray(f["odom_at_img"], dtype=np.float64)
    cte = np.full(n, np.nan, dtype=np.float32)
    head = np.full(n, np.nan, dtype=np.float32)
    for k in range(min(n, len(odo))):
        if abs(odo[k, 0]) > 1e-9 or abs(odo[k, 1]) > 1e-9:
            _, cte[k], head[k] = _path_errors(cl, odo[k, 0], odo[k, 1], odo[k, 2])
    return cte, head


class EpisodeDataset(Dataset):
    """Loads all episodes into a light frame index; JPEGs are decoded on demand."""

    def __init__(self, paths, instruction_to_idx, train=True, horizon=HORIZON, dt=DT,
                 max_frames=0, augment=True, ideal_waypoints=False):
        self.paths = [str(p) for p in paths]
        self.instruction_to_idx = instruction_to_idx
        self.train = train
        self.horizon = horizon
        self.dt = dt
        self.augment = bool(train and augment)
        self.ideal_waypoints = bool(ideal_waypoints)
        self.episodes = []
        self.samples = []
        self.supervision_masks = []
        self._files = {}

        for ep_i, path in enumerate(self.paths):
            with h5py.File(path, "r") as f:
                t = np.asarray(f["t"], dtype=np.float64)
                odom = np.asarray(f["odom"], dtype=np.float64)
                cmd = np.asarray(f["cmd_at_img"], dtype=np.float32)
                goal_ego = np.asarray(f["goal_ego"], dtype=np.float32)
                cte_all = (np.asarray(f["cte"], dtype=np.float32)
                           if "cte" in f else None)
                heading_all = (np.asarray(f["heading_err"], dtype=np.float32)
                               if "heading_err" in f else None)
                instruction = str(f.attrs.get("instruction", ""))
                goal_global = np.asarray(f.attrs.get("goal_global", [np.nan, np.nan]),
                                         dtype=np.float64)
                success = int(f.attrs.get("success", 0))
                protocol = str(f.attrs.get("task_protocol", "legacy"))
                continuing = protocol == REFINED_V2 and f.attrs.get("baseline_task") == "T2"
                cutoff = float(f.attrs.get("supervision_end_sim", float("nan")))
                if continuing and not (len(t) and len(odom) and t[0] < cutoff <= odom[-1, 0]):
                    raise ValueError(f"invalid T2 supervision cutoff: {path}")
                stop_zone = json.loads(f.attrs["stop_zone"]) if (
                    "scene_id" in f.attrs and "stop_zone" in f.attrs) else None
                centerline = None
                raw_cl = f.attrs.get("centerline", "")
                if self.ideal_waypoints and raw_cl:
                    cl = json.loads(raw_cl)
                    if len(cl) >= 2:
                        centerline = [[float(px), float(py)] for px, py in cl]
                if cte_all is None or heading_all is None:
                    cte_all, heading_all = _labels_from_centerline(
                        f, len(t), cte_all, heading_all)

            if len(odom) < 2 or len(t) < 2:
                continue
            yaw_unwrapped = np.unwrap(odom[:, 3])
            sim_end = float(odom[-1, 0])
            self.episodes.append({
                "path": path,
                "instruction": instruction,
                "success": success,
                "task_protocol": protocol,
            })
            ep_idx = len(self.episodes) - 1

            for i in range(len(t)):
                x, y, yaw, v = _interp_pose(odom, yaw_unwrapped, t[i])

                if np.isfinite(goal_global).all():
                    gx, gy = goal_global
                else:
                    c, s = math.cos(yaw), math.sin(yaw)
                    gx = x + c * goal_ego[i, 0] - s * goal_ego[i, 1]
                    gy = y + s * goal_ego[i, 0] + c * goal_ego[i, 1]
                g_dx, g_dy = _to_ego(x, y, yaw, gx, gy)
                dist_goal = math.hypot(g_dx, g_dy)

                wps = np.zeros((self.horizon, 2), dtype=np.float32)
                wp_mask = np.ones(self.horizon, dtype=bool)
                future_times = t[i] + self.dt * np.arange(1, self.horizon + 1)
                if centerline is not None:
                    if continuing:
                        wps, wp_mask = _centerline_waypoints(centerline, x, y, yaw, self.horizon,
                                                            self.dt, float(v), return_valid=True)
                    else:
                        wps = _centerline_waypoints(centerline, x, y, yaw, self.horizon, self.dt, float(v))
                else:
                    for k in range(1, self.horizon + 1):
                        xk, yk, _, _ = _interp_pose(odom, yaw_unwrapped, t[i] + self.dt * k)
                        wps[k - 1] = _to_ego(x, y, yaw, xk, yk)

                stop = 1.0 if dist_goal < 0.35 else 0.0
                if t[i] + 2.0 > sim_end and dist_goal < 0.5:
                    stop = 1.0
                if stop_zone is not None:
                    stop = float(dist_goal <= stop_zone["radius"] and abs(v) <= stop_zone["stop_speed_mps"])

                stop_mask = True
                if continuing:
                    stop = 0.0
                    stop_mask, wp_mask = continuing_labels(t[i], future_times, cutoff, wp_mask)
                    wps[~wp_mask] = 0.0

                # Drop idle frames where the expert has not started moving yet;
                # keeping them teaches the policy to freeze while far from the goal.
                if (abs(float(cmd[i, 0])) < 1e-4 and abs(float(cmd[i, 1])) < 1e-4
                        and dist_goal > 1.0 and abs(float(v)) < 0.05):
                    continue

                cte = (np.float32(cte_all[i]) if cte_all is not None and i < len(cte_all)
                       else np.float32("nan"))
                heading = (np.float32(heading_all[i])
                           if heading_all is not None and i < len(heading_all)
                           else np.float32("nan"))
                self.supervision_masks.append((stop_mask, wp_mask))
                self.samples.append((
                    ep_idx, i,
                    np.array([g_dx / GOAL_SCALE, g_dy / GOAL_SCALE, dist_goal / GOAL_SCALE],
                             dtype=np.float32),
                    np.float32(v),
                    np.asarray(cmd[i], dtype=np.float32),
                    wps,
                    np.float32(stop),
                    cte,
                    heading,
                ))
                if max_frames and len(self.samples) >= max_frames:
                    break
            if max_frames and len(self.samples) >= max_frames:
                break

        if not self.samples:
            raise RuntimeError(f"no usable frames in {len(self.paths)} episodes")

    @property
    def instructions(self):
        return [ep["instruction"] for ep in self.episodes]

    def _read_jpeg(self, path, idx):
        f = self._files.get(path)
        if f is None:
            f = h5py.File(path, "r")
            self._files[path] = f
        return np.asarray(f["rgb_jpeg"][idx], dtype=np.uint8)

    def __len__(self):
        return len(self.samples)

    def label_masks(self, idx):
        stop, wp = self.supervision_masks[idx]
        return {"stop_mask": torch.tensor(stop, dtype=torch.bool), "waypoint_mask": torch.from_numpy(wp)}

    def __getitem__(self, idx):
        ep_idx, i, goal, speed, cmd, wps, stop, cte, heading = self.samples[idx]
        ep = self.episodes[ep_idx]
        rgb = _decode_jpeg(self._read_jpeg(ep["path"], i))
        rgb = cv2.resize(rgb, (IMG_W, IMG_H), interpolation=cv2.INTER_AREA)

        x = rgb.astype(np.float32) / 255.0
        if self.augment:
            gain = np.random.uniform(0.85, 1.15)
            bias = np.random.uniform(-0.06, 0.06)
            x = np.clip(x * gain + bias, 0.0, 1.0)
        x = (x - IMAGENET_MEAN) / IMAGENET_STD
        image = torch.from_numpy(np.ascontiguousarray(x.transpose(2, 0, 1)))

        return {
            "image": image,
            "text_idx": torch.tensor(self.instruction_to_idx.get(ep["instruction"], 0),
                                     dtype=torch.long),
            "goal": torch.from_numpy(goal),
            "speed": torch.tensor([speed], dtype=torch.float32),
            "cmd": torch.from_numpy(cmd),
            "waypoints": torch.from_numpy(wps),
            "stop": torch.tensor(stop, dtype=torch.float32),
            **self.label_masks(idx),
            "cte": torch.tensor(cte, dtype=torch.float32),
            "heading": torch.tensor(heading, dtype=torch.float32),
        }


def list_episodes(data_dir):
    root = Path(data_dir)
    return sorted(str(p) for p in root.rglob("*.h5"))


def filter_success(paths):
    out = []
    for p in paths:
        with h5py.File(p, "r") as f:
            if int(f.attrs.get("success", 0)):
                out.append(p)
    return out


def episode_instructions(paths):
    out = set()
    for p in paths:
        with h5py.File(p, "r") as f:
            out.add(str(f.attrs.get("instruction", "")))
    return sorted(out)


def split_paths(paths, val_frac=0.2, seed=0):
    """Split complete episodes without breaking layout/trajectory boundaries.

    New episodes carry ``split`` and ``layout_id`` attrs written by the
    collector. When present, all frames / trajectories of one layout stay on
    the same side. Old episodes without metadata fall back to the historical
    random episode split.
    """
    paths = list(paths)
    meta = {}
    for p in paths:
        with h5py.File(p, "r") as f:
            meta[p] = (
                str(f.attrs.get("split", "")),
                str(f.attrs.get("layout_id", "")),
            )
    splits = {m[0] for m in meta.values() if m[0]}
    if "train" in splits and "val" in splits:
        train = [p for p in paths if meta[p][0] == "train"]
        val = [p for p in paths if meta[p][0] == "val"]
        if train and val:
            return train, val

    layouts = {m[1] for m in meta.values() if m[1]}
    if layouts:
        rng = np.random.default_rng(seed)
        layout_ids = sorted(layouts)
        rng.shuffle(layout_ids)
        n_val = int(round(len(layout_ids) * val_frac))
        if len(layout_ids) >= 2:
            n_val = max(1, min(n_val, len(layout_ids) - 1))
        else:
            n_val = 0
        val_layouts = set(layout_ids[:n_val])
        val = [p for p in paths if meta[p][1] in val_layouts]
        train = [p for p in paths if meta[p][1] not in val_layouts]
        if train and val:
            return train, val

    rng = np.random.default_rng(seed)
    idx = np.arange(len(paths))
    rng.shuffle(idx)
    n_val = int(round(len(paths) * val_frac))
    if len(paths) >= 2:
        n_val = max(1, n_val)
        n_val = min(n_val, len(paths) - 1)
    else:
        n_val = 0
    val = [paths[i] for i in idx[:n_val]]
    train = [paths[i] for i in idx[n_val:]]
    return train, val
