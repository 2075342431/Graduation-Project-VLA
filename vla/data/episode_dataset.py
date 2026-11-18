"""HDF5 episode -> supervised waypoint samples for the first VLA-lite model."""

from __future__ import annotations

import math
from pathlib import Path

import cv2
import h5py
import numpy as np
import torch
from torch.utils.data import Dataset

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


class EpisodeDataset(Dataset):
    """Loads all episodes into a light frame index; JPEGs are decoded on demand."""

    def __init__(self, paths, instruction_to_idx, train=True, horizon=HORIZON, dt=DT,
                 max_frames=0, augment=True):
        self.paths = [str(p) for p in paths]
        self.instruction_to_idx = instruction_to_idx
        self.train = train
        self.horizon = horizon
        self.dt = dt
        self.augment = bool(train and augment)
        self.episodes = []
        self.samples = []
        self._files = {}

        for ep_i, path in enumerate(self.paths):
            with h5py.File(path, "r") as f:
                t = np.asarray(f["t"], dtype=np.float64)
                odom = np.asarray(f["odom"], dtype=np.float64)
                cmd = np.asarray(f["cmd_at_img"], dtype=np.float32)
                goal_ego = np.asarray(f["goal_ego"], dtype=np.float32)
                instruction = str(f.attrs.get("instruction", ""))
                goal_global = np.asarray(f.attrs.get("goal_global", [np.nan, np.nan]),
                                         dtype=np.float64)
                success = int(f.attrs.get("success", 0))

            if len(odom) < 2 or len(t) < 2:
                continue
            yaw_unwrapped = np.unwrap(odom[:, 3])
            sim_end = float(odom[-1, 0])
            self.episodes.append({
                "path": path,
                "instruction": instruction,
                "success": success,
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
                for k in range(1, self.horizon + 1):
                    xk, yk, _, _ = _interp_pose(odom, yaw_unwrapped, t[i] + self.dt * k)
                    wps[k - 1] = _to_ego(x, y, yaw, xk, yk)

                stop = 1.0 if dist_goal < 0.35 else 0.0
                if t[i] + 2.0 > sim_end and dist_goal < 0.5:
                    stop = 1.0

                # Drop idle frames where the expert has not started moving yet;
                # keeping them teaches the policy to freeze while far from the goal.
                if (abs(float(cmd[i, 0])) < 1e-4 and abs(float(cmd[i, 1])) < 1e-4
                        and dist_goal > 1.0 and abs(float(v)) < 0.05):
                    continue

                self.samples.append((
                    ep_idx, i,
                    np.array([g_dx / GOAL_SCALE, g_dy / GOAL_SCALE, dist_goal / GOAL_SCALE],
                             dtype=np.float32),
                    np.float32(v),
                    np.asarray(cmd[i], dtype=np.float32),
                    wps,
                    np.float32(stop),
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

    def __getitem__(self, idx):
        ep_idx, i, goal, speed, cmd, wps, stop = self.samples[idx]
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
