"""Episode dataset backed by cached Qwen3-VL features instead of JPEGs."""

from __future__ import annotations

from pathlib import Path

import h5py
import numpy as np
import torch

from vla.data.episode_dataset import EpisodeDataset


class FeatureEpisodeDataset(EpisodeDataset):
    """Same frame index and labels as EpisodeDataset, reading `feat` caches.

    `feature_root` must mirror the extraction `--data` root, e.g.
    `data/episodes/...` -> `data/vlm_features/qwen3vl2b/...`.
    """

    def __init__(self, paths, feature_root, episodes_root="data/episodes",
                 train=True, horizon=10, dt=0.5, max_frames=0, augment=False):
        self.feature_root = Path(feature_root)
        self.episodes_root = Path(episodes_root)
        self._feature_files = {}
        super().__init__(paths, {}, train=train, horizon=horizon, dt=dt,
                         max_frames=max_frames, augment=augment)
        self.feature_dim = self._validate_features()

    def _feature_path(self, episode_path):
        rel = Path(episode_path).resolve().relative_to(self.episodes_root.resolve())
        return self.feature_root / rel

    def _validate_features(self):
        dims = set()
        for ep in self.episodes:
            src = Path(ep["path"])
            dst = self._feature_path(src)
            if not dst.exists():
                raise FileNotFoundError(
                    f"missing feature cache {dst}; run scripts/extract_vlm_features.sh")
            with h5py.File(src, "r") as f:
                n_src = len(f["t"])
            with h5py.File(dst, "r") as f:
                if "feat" not in f:
                    raise RuntimeError(f"{dst} has no feat dataset")
                n_feat, dim = f["feat"].shape
                dims.add(int(dim))
            if n_src != n_feat:
                raise RuntimeError(f"frame mismatch {src}: t={n_src}, feat={n_feat}")
        if len(dims) != 1:
            raise RuntimeError(f"inconsistent feature dims: {sorted(dims)}")
        return dims.pop()

    def _read_feature(self, episode_path, idx):
        key = str(episode_path)
        f = self._feature_files.get(key)
        if f is None:
            f = h5py.File(self._feature_path(episode_path), "r")
            self._feature_files[key] = f
        return np.asarray(f["feat"][idx], dtype=np.float32)

    def __getitem__(self, idx):
        ep_idx, i, goal, speed, cmd, wps, stop = self.samples[idx]
        ep = self.episodes[ep_idx]
        return {
            "feature": torch.from_numpy(self._read_feature(ep["path"], i)),
            "goal": torch.from_numpy(goal),
            "speed": torch.tensor([speed], dtype=torch.float32),
            "cmd": torch.from_numpy(cmd),
            "waypoints": torch.from_numpy(wps),
            "stop": torch.tensor(stop, dtype=torch.float32),
        }
