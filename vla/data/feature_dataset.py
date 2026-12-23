"""Episode dataset backed by cached Qwen3-VL features instead of JPEGs."""

from __future__ import annotations

import json
from pathlib import Path

import h5py
import numpy as np
import torch

from vla.data.artifacts import ARTIFACT_VERSION, cache_metadata, verify_cache, verify_fields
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
                 use_lidar=False, ideal_waypoints=False, encoder=None, legacy_artifacts=False):
        self.feature_roots = [Path(p) for p in str(feature_root).split(",") if p.strip()]
        self.episodes_roots = [Path(p) for p in str(episodes_root).split(",") if p.strip()]
        if len(self.feature_roots) not in (1, len(self.episodes_roots)):
            raise ValueError(
                "--features 需与 --data 根目录一一对应（或只给一个公共特征根）")
        self.encoder = encoder
        self.legacy_artifacts = legacy_artifacts
        self.artifacts = []
        self.use_lidar = bool(use_lidar)
        self.lidar_dim = LIDAR_DIM if self.use_lidar else 0
        self._feature_files = {}
        self._scan_files = {}
        super().__init__(paths, {}, train=train, horizon=horizon, dt=dt,
                         max_frames=max_frames, augment=augment,
                         ideal_waypoints=ideal_waypoints)
        self.feature_dim, self.num_tokens = self._validate_features()

    def _feature_location(self, episode_path):
        p = Path(episode_path).resolve()
        for i, er in enumerate(self.episodes_roots):
            try:
                rel = p.relative_to(er.resolve())
            except ValueError:
                continue
            fr = self.feature_roots[i] if len(self.feature_roots) > 1 else self.feature_roots[0]
            return fr, rel
        raise FileNotFoundError(
            f"{episode_path} 不在 --data 根 {self.episodes_roots} 下")

    def _validate_features(self):
        shapes = set()
        for ep in self.episodes:
            src = Path(ep["path"])
            root, rel = self._feature_location(src)
            dst = root / rel
            if not dst.exists():
                raise FileNotFoundError(
                    f"missing feature cache {dst}; run scripts/extract_vlm_features.sh")
            with h5py.File(src, "r") as episode, h5py.File(dst, "r") as cache:
                if self.use_lidar and "scan" not in episode:
                    raise RuntimeError(f"{src} has no scan dataset; recollect episodes")
                if self.encoder is None:
                    # Keep standalone historical diagnostic scripts compatible.
                    shape = cache["feat"].shape
                    if len(episode["t"]) != shape[0]:
                        raise ValueError(f"{dst}: 帧数不一致")
                    dim, tokens = shape[-1], 1 if len(shape) == 2 else shape[1]
                else:
                    identity = cache_metadata(episode, src, self.encoder)
                    modern = "artifact_version" in cache.attrs
                    compatible = self.legacy_artifacts and not modern
                    dim, tokens = verify_cache(cache, episode, identity, dst, compatible)
                    if modern:
                        name = rel.as_posix()
                        manifest = json.loads((root / "manifest.json").read_text())
                        verify_fields(manifest, {"artifact_version": ARTIFACT_VERSION}, root)
                        identity["feature_sha256"] = str(cache.attrs["feature_sha256"])
                        verify_fields(manifest["files"][name], dict(identity, feature_dim=dim, num_tokens=tokens),
                                      f"{root / 'manifest.json'}:{name}")
                    self.artifacts.append(dict(identity, cache_verified=modern))
                shapes.add((dim, tokens))
        if len(shapes) != 1:
            raise RuntimeError(f"inconsistent feature shapes: {sorted(shapes)}")
        return shapes.pop()

    def _read_feature(self, episode_path, idx):
        key = str(episode_path)
        f = self._feature_files.get(key)
        if f is None:
            root, rel = self._feature_location(episode_path)
            f = h5py.File(root / rel, "r")
            self._feature_files[key] = f
        feature = np.asarray(f["feat"][idx], dtype=np.float32)
        if self.encoder is not None and self.num_tokens == 1:
            return feature.reshape(self.feature_dim)
        return feature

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
            **self.label_masks(idx),
            "cte": torch.tensor(cte, dtype=torch.float32),
            "heading": torch.tensor(heading, dtype=torch.float32),
        }
        if self.use_lidar:
            out["lidar"] = torch.from_numpy(self._read_scan(ep["path"], i))
        return out
