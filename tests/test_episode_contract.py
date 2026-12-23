import tempfile
import unittest
from pathlib import Path

import h5py
import numpy as np

from vla.data.episode_contract import (
    EPISODE_SCHEMA_VERSION,
    EpisodeContractError,
    apply_episode_schema,
    build_episode_identity,
    goal_ego_to_world,
    interpolate_pose,
    load_episode,
    stop_label,
    validate_episode,
    validate_feature_cache,
    world_to_ego,
)


def make_episode(path: Path, *, frames: int = 5, legacy: bool = False):
    t = np.arange(frames, dtype=np.float64) * 0.2
    odom = np.zeros((frames, 6), dtype=np.float64)
    odom[:, 0] = t
    odom[:, 1] = t * 0.2
    odom[:, 4] = 0.2
    cmd = np.zeros((frames, 3), dtype=np.float64)
    cmd[:, 0] = t
    cmd[:, 1] = 0.2
    rgb = np.zeros((frames, 2), dtype=np.uint8)
    with h5py.File(path, "w") as f:
        if not legacy:
            apply_episode_schema(f)
        for key, value in {
            "instruction": "follow row 1",
            "instruction_zh": "巡检一号行",
            "task_name": "follow_row_1",
            "task_type": "follow",
            "target": "row_1",
            "scene": "orchard",
            "scene_family": "orchard",
            "layout_id": "layout_a",
            "layout_json": "{}",
            "layout_seed": 0,
            "lighting_id": "day",
            "split": "train",
            "trajectory_id": "traj_a",
            "instruction_template_id": "tpl_1",
            "success": 1,
            "status": "succeeded",
            "fps": 5.0,
            "sim_start": float(t[0]),
            "sim_end": float(t[-1]),
            "duration_sim": float(t[-1] - t[0]),
        }.items():
            if not legacy or key in ("instruction", "success", "fps"):
                f.attrs[key] = value
        vlen = h5py.vlen_dtype(np.dtype("uint8"))
        ds = f.create_dataset("rgb_jpeg", (frames,), dtype=vlen)
        for i in range(frames):
            ds[i] = rgb[i]
        if not legacy:
            f.create_dataset("camera_valid", data=np.ones(frames, dtype=np.uint8))
        f.create_dataset("t", data=t)
        f.create_dataset("goal_ego", data=np.tile([2.0, 0.5, 2.06], (frames, 1)))
        f.create_dataset("odom_at_img", data=odom[:, :4])
        f.create_dataset("cmd_at_img", data=cmd[:, 1:])
        f.create_dataset("odom", data=odom)
        f.create_dataset("cmd", data=cmd)


def make_cache(source: Path, cache: Path, *, legacy: bool = False,
               override: dict | None = None):
    with h5py.File(source, "r") as src:
        t = np.asarray(src["t"], dtype=np.float64)
        frames = len(t)
        attrs = dict(src.attrs)
    values = {
        "instruction": attrs["instruction"],
        "max_edge": 448,
        "pooling": "last_token",
        "feature_dim": 8,
        "model": "dummy",
        "revision": "r1",
    }
    if override:
        values.update(override)
    with h5py.File(cache, "w") as f:
        if not legacy:
            values["source_identity"] = build_episode_identity(source)
        f.create_dataset("feat", data=np.zeros((frames, values["feature_dim"]), dtype=np.float16))
        f.create_dataset("t", data=t)
        f.create_dataset("frame_idx", data=np.arange(frames, dtype=np.int32))
        for key, value in values.items():
            f.attrs[key] = value


class EpisodeContractTests(unittest.TestCase):
    def test_invalid_side_camera_placeholder_is_ignored_by_mask(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "placeholder.h5"
            make_episode(path)
            with h5py.File(path, "a") as f:
                vlen = h5py.vlen_dtype(np.dtype("uint8"))
                ds = f.create_dataset("camera_rear_jpeg", (5,), dtype=vlen)
                for i in range(5):
                    ds[i] = np.array([0], dtype=np.uint8)
                f.create_dataset("camera_rear_valid", data=np.zeros(5, dtype=np.uint8))
            data = load_episode(path, include_images=True)
            self.assertFalse(data.camera_validity["rear"].any())
            self.assertEqual(len(data.camera_jpegs["rear"]), 5)

    def test_current_without_schema_is_accepted_with_warnings(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "legacy.h5"
            make_episode(path, legacy=True)
            verdict = validate_episode(path)
            self.assertTrue(verdict.legacy)
            self.assertTrue(verdict.warnings)
            self.assertEqual(verdict.frames, 5)

    def test_new_schema_round_trip_and_camera_mask(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "new.h5"
            make_episode(path)
            data = load_episode(path)
            self.assertEqual(data.validation.schema_version, EPISODE_SCHEMA_VERSION)
            self.assertFalse(data.validation.legacy)
            self.assertEqual(data.goal_ego.shape, (5, 3))
            self.assertTrue(data.camera_validity["front"].all())
            self.assertFalse(data.camera_validity["left"].any())

    def test_missing_dataset_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "missing.h5"
            make_episode(path)
            with h5py.File(path, "a") as f:
                del f["goal_ego"]
            with self.assertRaises(EpisodeContractError):
                validate_episode(path)

    def test_missing_required_attr_on_new_schema_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "attr.h5"
            make_episode(path)
            with h5py.File(path, "a") as f:
                del f.attrs["instruction"]
            with self.assertRaises(EpisodeContractError):
                validate_episode(path)

    def test_legacy_episode_without_fps_remains_readable(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "legacy_no_fps.h5"
            make_episode(path, legacy=True)
            with h5py.File(path, "a") as f:
                del f.attrs["fps"]
            verdict = validate_episode(path)
            self.assertTrue(verdict.legacy)
            self.assertIn("legacy episode missing fps", verdict.warnings)

    def test_frame_length_mismatch_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "mismatch.h5"
            make_episode(path)
            with h5py.File(path, "a") as f:
                del f["cmd_at_img"]
                f.create_dataset("cmd_at_img", data=np.zeros((2, 2)))
            with self.assertRaises(EpisodeContractError):
                validate_episode(path)

    def test_non_monotonic_timestamp_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "time.h5"
            make_episode(path)
            with h5py.File(path, "a") as f:
                f["t"][2] = f["t"][0]
            with self.assertRaises(EpisodeContractError):
                validate_episode(path)

    def test_non_finite_odometry_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "odom.h5"
            make_episode(path)
            with h5py.File(path, "a") as f:
                f["odom"][1, 1] = np.nan
            with self.assertRaises(EpisodeContractError):
                validate_episode(path)

    def test_camera_jpeg_and_validity_mask_must_pair(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "camera.h5"
            make_episode(path)
            vlen = h5py.vlen_dtype(np.dtype("uint8"))
            with h5py.File(path, "a") as f:
                ds = f.create_dataset("camera_left_jpeg", (5,), dtype=vlen)
                for i in range(5):
                    ds[i] = np.array([1], dtype=np.uint8)
            with self.assertRaises(EpisodeContractError):
                validate_episode(path)
            with h5py.File(path, "a") as f:
                f.create_dataset("camera_left_valid", data=np.array([1, 0, 1, 0, 1]))
            verdict = validate_episode(path)
            self.assertEqual(verdict.camera_validity["left"].tolist(), [True, False, True, False, True])
            self.assertFalse(verdict.camera_validity["rear"].any())

    def test_pose_and_goal_helpers_round_trip(self):
        x, y, yaw = 1.0, 2.0, 0.7
        gx, gy = world_to_ego(x, y, yaw, 3.0, 4.5)
        wx, wy = goal_ego_to_world(x, y, yaw, gx, gy)
        self.assertAlmostEqual(wx, 3.0, places=6)
        self.assertAlmostEqual(wy, 4.5, places=6)
        odom = np.array([[0.0, 0.0, 0.0, 0.0, 0.1, 0.0],
                         [1.0, 1.0, 0.0, 0.0, 0.3, 0.0]])
        pose = interpolate_pose(odom, odom[:, 3], 0.5)
        self.assertAlmostEqual(pose[0], 0.5)
        self.assertAlmostEqual(pose[3], 0.2)

    def test_stop_label_contract(self):
        self.assertEqual(stop_label(0.0, 100.0, 0.34), 1.0)
        self.assertEqual(stop_label(0.0, 100.0, 0.40), 0.0)
        self.assertEqual(stop_label(98.5, 100.0, 0.49), 1.0)

    def test_feature_cache_validation_and_mismatch(self):
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "episode.h5"
            cache = Path(tmp) / "episode_feat.h5"
            make_episode(src)
            make_cache(src, cache)
            verdict = validate_feature_cache(src, cache, {
                "model": "dummy", "revision": "r1", "max_edge": 448, "pooling": "last_token"})
            self.assertEqual(verdict.frames, 5)
            make_cache(src, cache, override={"revision": "other"})
            with self.assertRaises(EpisodeContractError):
                validate_feature_cache(src, cache, {"model": "dummy", "revision": "r1"})

    def test_feature_cache_source_identity_catches_pose_edit(self):
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "episode.h5"
            cache = Path(tmp) / "episode_feat.h5"
            make_episode(src)
            make_cache(src, cache)
            with h5py.File(src, "a") as f:
                f["goal_ego"][0, 0] = 99.0
            with self.assertRaises(EpisodeContractError):
                validate_feature_cache(src, cache)

    def test_feature_cache_source_identity_catches_image_edit(self):
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "episode.h5"
            cache = Path(tmp) / "episode_feat.h5"
            make_episode(src)
            make_cache(src, cache)
            with h5py.File(src, "a") as f:
                f["rgb_jpeg"][0] = np.array([1, 2, 3], dtype=np.uint8)
            with self.assertRaises(EpisodeContractError):
                validate_feature_cache(src, cache)

    def test_legacy_feature_cache_is_rejected_for_training_by_default(self):
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "episode.h5"
            cache = Path(tmp) / "episode_feat.h5"
            make_episode(src, legacy=True)
            make_cache(src, cache, legacy=True)
            with self.assertRaises(EpisodeContractError):
                validate_feature_cache(src, cache)
            verdict = validate_feature_cache(src, cache, allow_legacy_cache=True)
            self.assertTrue(verdict.warnings)

    def test_feature_cache_rejects_wrong_feature_dim_from_config(self):
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "episode.h5"
            cache = Path(tmp) / "episode_feat.h5"
            make_episode(src)
            make_cache(src, cache)
            with self.assertRaises(EpisodeContractError):
                validate_feature_cache(src, cache, {"feature_dim": 16})


if __name__ == "__main__":
    unittest.main()
