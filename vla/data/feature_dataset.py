"""Episode dataset backed by cached Qwen3-VL features instead of JPEGs."""

from __future__ import annotations

from pathlib import Path

import h5py
import numpy as np
import torch

from vla.data.episode_dataset import EpisodeDataset
from vla.data.lidar_features import LIDAR_DIM, episode_scan_features


class FeatureEpisodeDataset(EpisodeDataset):
    """Same frame index and labels as EpisodeDataset, reading `feat` caches.

    `feature_root` must mirror the extraction `--data` root, e.g.
    `data/episodes/...` -> `data/vlm_features/qwen3vl2b/...`.
    With ``use_lidar=True`` each sample also carries ego-frame range bins.
    """

    def __init__(self, paths, feature_root, episodes_root="data/episodes",
                 train=True, horizon=10, dt=0.5, max_frames=0, augment=False,
                 use_lidar=False, ideal_waypoints=False):
        self.feature_roots = [Path(p) for p in str(feature_root).split(",") if p.strip()]
        self.episodes_roots = [Path(p) for p in str(episodes_root).split(",") if p.strip()]
        if len(self.feature_roots) not in (1, len(self.episodes_roots)):
            raise ValueError(
                "--features 需与 --data 根目录一一对应（或只给一个公共特征根）")
        self.use_lidar = bool(use_lidar)
        self.lidar_dim = LIDAR_DIM if self.use_lidar else 0
        self._feature_files = {}
        self._scan_files = {}
        super().__init__(paths, {}, train=train, horizon=horizon, dt=dt,
                         max_frames=max_frames, augment=augment,
                         ideal_waypoints=ideal_waypoints)
        self.feature_dim, self.num_tokens = self._validate_features()

    def _feature_path(self, episode_path):
        p = Path(episode_path).resolve()
        for i, er in enumerate(self.episodes_roots):
            try:
                rel = p.relative_to(er.resolve())
            except ValueError:
                continue
            fr = self.feature_roots[i] if len(self.feature_roots) > 1 else self.feature_roots[0]
            return fr / rel
        raise FileNotFoundError(
            f"{episode_path} 不在 --data 根 {self.episodes_roots} 下")

    def _validate_features(self):
        shapes = set()
        for ep in self.episodes:
            src = Path(ep["path"])
            dst = self._feature_path(src)
            if not dst.exists():
                raise FileNotFoundError(
                    f"missing feature cache {dst}; run scripts/extract_vlm_features.sh")
            with h5py.File(src, "r") as f:
                n_src = len(f["t"])
                has_scan = "scan" in f
            if self.use_lidar and not has_scan:
                raise RuntimeError(f"{src} has no scan dataset; recollect episodes")
            with h5py.File(dst, "r") as f:
                if "feat" not in f:
                    raise RuntimeError(f"{dst} has no feat dataset")
                shape = f["feat"].shape[1:]
                n_feat = f["feat"].shape[0]
                shapes.add(tuple(int(v) for v in shape))
            if n_src != n_feat:
                raise RuntimeError(f"frame mismatch {src}: t={n_src}, feat={n_feat}")
        if len(shapes) != 1:
            raise RuntimeError(f"inconsistent feature shapes: {sorted(shapes)}")
        shape = shapes.pop()
        if len(shape) == 1:
            return shape[0], 1
        return shape[-1], shape[0]

    def _read_feature(self, episode_path, idx):
        key = str(episode_path)
        f = self._feature_files.get(key)
        if f is None:
            f = h5py.File(self._feature_path(episode_path), "r")
            self._feature_files[key] = f
        return np.asarray(f["feat"][idx], dtype=np.float32)

    def _read_scan(self, episode_path, idx):
        key = str(episode_path)
        f = self._scan_files.get(key)
        if f is None:
            f = h5py.File(episode_path, "r")
            self._scan_files[key] = f
        return episode_scan_features(f["scan"][idx])

    def __getitem__(self, idx):
        ep_idx, i, goal, speed, cmd, wps, stop, cte, heading = self.samples[idx]
        ep = self.episodes[ep_idx]
        out = {
            "feature": torch.from_numpy(self._read_feature(ep["path"], i)),
            "goal": torch.from_numpy(goal),
            "speed": torch.tensor([speed], dtype=torch.float32),
            "cmd": torch.from_numpy(cmd),
            "waypoints": torch.from_numpy(wps),
            "stop": torch.tensor(stop, dtype=torch.float32),
            "cte": torch.tensor(cte, dtype=torch.float32),
            "heading": torch.tensor(heading, dtype=torch.float32),
        }
        if self.use_lidar:
            out["lidar"] = torch.from_numpy(self._read_scan(ep["path"], i))
        return out
