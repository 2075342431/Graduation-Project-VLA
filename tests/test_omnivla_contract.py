import json
import tempfile
import unittest
from pathlib import Path

import h5py
import numpy as np

from vla.data.episode_contract import (
    apply_episode_schema,
    build_episode_identity,
    load_episode,
)
from vla.data.omnivla_contract import (
    OMNIVLA_ACTION_DIM,
    OMNIVLA_HORIZON,
    OmniVlaSample,
    OmnivlaContractError,
    build_omnivla_samples,
    export_omnivla_sample_npz,
    load_omnivla_sample_npz,
    validate_omnivla_sample,
    validate_sample_batch,
)


def make_episode(path: Path, *, legacy: bool = False, frames: int = 48) -> None:
    dt = 0.2
    t = np.arange(frames, dtype=np.float64) * dt
    odom = np.zeros((frames, 6), dtype=np.float64)
    odom[:, 0] = t
    odom[:, 1] = t * 0.2
    odom[:, 2] = 0.1 * t
    odom[:, 3] = 0.05 * t
    odom[:, 4] = 0.2
    odom[:, 5] = 0.05
    cmd = np.zeros((frames, 3), dtype=np.float64)
    cmd[:, 0] = t
    cmd[:, 1] = 0.2

    with h5py.File(path, "w") as f:
        if not legacy:
            apply_episode_schema(f)
        for key, value in {
            "instruction": "follow the row to the barn",
            "instruction_zh": "沿果行前往谷仓",
            "task_name": "row_to_barn",
            "task_type": "follow",
            "target": "barn",
            "scene": "orchard_v8_a",
            "scene_family": "orchard",
            "layout_id": "layout_a",
            "layout_json": "{}",
            "layout_seed": 1,
            "lighting_id": "day",
            "split": "train",
            "trajectory_id": "traj_1",
            "instruction_template_id": "tpl_1",
            "success": 1,
            "status": "succeeded",
            "fps": 5.0,
            "sim_start": float(t[0]),
            "sim_end": float(t[-1]),
            "duration_sim": float(t[-1] - t[0]),
        }.items():
            if not legacy or key in {"instruction", "instruction_zh", "success", "fps"}:
                f.attrs[key] = value
        f.create_dataset("t", data=t)
        f.create_dataset("goal_ego", data=np.tile([2.0, 0.0, 2.0], (frames, 1)))
        f.create_dataset("odom_at_img", data=odom[:, :4])
        f.create_dataset("cmd_at_img", data=cmd[:, 1:])
        f.create_dataset("odom", data=odom)
        f.create_dataset("cmd", data=cmd)
        vlen = h5py.vlen_dtype(np.dtype("uint8"))
        for name, payload, mask_name, mask in (
            ("rgb_jpeg", b"front", "camera_valid", np.ones(frames, dtype=np.uint8)),
            ("camera_left_jpeg", b"left", "camera_left_valid", np.array([1, 0] * (frames // 2), dtype=np.uint8)),
            ("camera_right_jpeg", b"right", "camera_right_valid", np.ones(frames, dtype=np.uint8)),
            ("camera_rear_jpeg", b"rear", "camera_rear_valid", np.zeros(frames, dtype=np.uint8)),
        ):
            ds = f.create_dataset(name, (frames,), dtype=vlen)
            for i in range(frames):
                ds[i] = np.frombuffer(payload + bytes([i]), dtype=np.uint8)
            f.create_dataset(mask_name, data=mask)


class OmnivlaContractTests(unittest.TestCase):
    def test_build_maps_trajectory_to_8x4_and_records_camera_mask(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "episode.h5"
            make_episode(path)
            samples = build_omnivla_samples(path, frame_indices=[0])
            self.assertEqual(len(samples), 1)
            sample = samples[0]
            self.assertEqual(sample.actions.shape, (OMNIVLA_HORIZON, OMNIVLA_ACTION_DIM))
            self.assertEqual(sample.goal_pose.shape, (OMNIVLA_ACTION_DIM,))
            self.assertEqual(sample.frame_index, 0)
            self.assertEqual(sample.target_frame_index, 20)
            self.assertEqual(validate_omnivla_sample(sample)["actions_shape"], [8, 4])
            self.assertTrue(sample.camera_validity["front"])
            # Left mask is valid at even frames and invalid at odd frames.
            self.assertEqual(sample.camera_validity, {"front": True, "left": True, "right": True, "rear": False})
            self.assertEqual(sample.target_camera_validity["left"], True)
            self.assertTrue(np.allclose(sample.actions[:, 2] ** 2 + sample.actions[:, 3] ** 2, 1.0, atol=1.5e-3))

    def test_goal_pose_and_action_use_forward_left_ego_frame(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "episode.h5"
            make_episode(path, frames=48)
            # Use an explicit future target so the ego-frame assertion is exact.
            sample = build_omnivla_samples(path, frame_indices=[0], target_frame_index=20)[0]
            first_action = sample.actions[0]
            self.assertGreater(first_action[0], 0.0)
            self.assertGreater(first_action[1], -0.5)
            self.assertGreater(float(sample.goal_pose[0]), float(first_action[0]))
            self.assertTrue(0.0 <= math_atan2(first_action[3], first_action[2]) < 0.2)

    def test_out_of_range_target_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "episode.h5"
            make_episode(path)
            with self.assertRaises(OmnivlaContractError):
                build_omnivla_samples(path, frame_indices=[0], target_frame_index=999)

    def test_legacy_episode_is_rejected_by_default(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "legacy.h5"
            make_episode(path, legacy=True)
            with self.assertRaises(OmnivlaContractError):
                build_omnivla_samples(path, frame_indices=[0], target_frame_index=20)
            samples = build_omnivla_samples(
                path, frame_indices=[0], target_frame_index=20, allow_legacy=True)
            self.assertEqual(len(samples), 1)

    def test_invalid_odom_and_target_frames_are_skipped(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "episode.h5"
            make_episode(path, frames=48)
            with h5py.File(path, "a") as f:
                mask = np.ones(48, dtype=np.uint8)
                mask[0] = 0
                f.create_dataset("odom_valid", data=mask)
                f["camera_valid"][8] = 0
            samples = build_omnivla_samples(path, frame_indices=[0, 7, 8], target_frame_index=47, allow_empty=True)
            self.assertEqual([s.frame_index for s in samples], [7])

    def test_rejects_non_unit_cosine_sine_and_non_finite_actions(self):
        sample = build_omnivla_samples_for_test()
        bad = np.array(sample.actions, copy=True)
        bad[0, 2:] = [0.0, 0.0]
        with self.assertRaises(OmnivlaContractError):
            OmniVlaSample(
                episode_path=sample.episode_path,
                frame_index=sample.frame_index,
                target_frame_index=sample.target_frame_index,
                instruction=sample.instruction,
                goal_pose=sample.goal_pose,
                actions=bad,
                camera_validity=sample.camera_validity,
                target_camera_validity=sample.target_camera_validity,
            )
        bad = np.array(sample.actions, copy=True)
        bad[0, 0] = np.nan
        with self.assertRaises(OmnivlaContractError):
            OmniVlaSample(
                episode_path=sample.episode_path,
                frame_index=sample.frame_index,
                target_frame_index=sample.target_frame_index,
                instruction=sample.instruction,
                goal_pose=sample.goal_pose,
                actions=bad,
                camera_validity=sample.camera_validity,
                target_camera_validity=sample.target_camera_validity,
            )

    def test_npz_round_trip_keeps_all_four_camera_masks_and_bytes(self):
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "episode.h5"
            bundle = Path(tmp) / "sample.npz"
            make_episode(source)
            sample = build_omnivla_samples(source, frame_indices=[0])[0]
            export_omnivla_sample_npz(sample, bundle)
            loaded, images = load_omnivla_sample_npz(bundle)
            self.assertEqual(loaded.frame_index, sample.frame_index)
            self.assertTrue(np.allclose(loaded.actions, sample.actions))
            self.assertTrue(np.allclose(loaded.goal_pose, sample.goal_pose))
            self.assertEqual(loaded.camera_validity, sample.camera_validity)
            self.assertEqual(set(images), {"current_front", "current_left", "current_right", "target_front", "target_left", "target_right"})
            self.assertNotIn("current_rear", images)
            self.assertNotIn("target_rear", images)

    def test_invalid_camera_placeholder_is_not_exported(self):
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "episode.h5"
            bundle = Path(tmp) / "sample.npz"
            make_episode(source)
            with h5py.File(source, "a") as f:
                f["camera_rear_jpeg"][0] = np.array([0], dtype=np.uint8)
                f["camera_rear_valid"][0] = 0
            sample = build_omnivla_samples(source, frame_indices=[0])[0]
            export_omnivla_sample_npz(sample, bundle)
            loaded, images = load_omnivla_sample_npz(bundle)
            self.assertFalse(loaded.camera_validity["rear"])
            self.assertNotIn("current_rear", images)

    def test_batch_validator_detects_episode_split_leakage(self):
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "episode.h5"
            make_episode(source)
            train_sample = build_omnivla_samples(source, frame_indices=[0])[0]
            val_sample = OmniVlaSample(
                episode_path=train_sample.episode_path,
                frame_index=train_sample.frame_index,
                target_frame_index=train_sample.target_frame_index,
                instruction=train_sample.instruction,
                goal_pose=train_sample.goal_pose,
                actions=train_sample.actions,
                camera_validity=train_sample.camera_validity,
                target_camera_validity=train_sample.target_camera_validity,
                metadata={**train_sample.metadata, "split": "val"},
            )
            with self.assertRaises(OmnivlaContractError):
                validate_sample_batch([train_sample, val_sample])
            summary = validate_sample_batch([train_sample, train_sample])
            self.assertEqual(summary["count"], 2)

    def test_episode_loader_exposes_optional_camera_jpegs(self):
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "episode.h5"
            make_episode(source)
            episode = load_episode(source, include_images=True)
            self.assertIn("front", episode.camera_jpegs)
            self.assertIn("left", episode.camera_jpegs)
            self.assertIn("right", episode.camera_jpegs)
            self.assertIn("rear", episode.camera_jpegs)
            self.assertEqual(episode.camera_jpegs["front"][0], b"front\x00")
            self.assertTrue(all(isinstance(value, bytes) for value in episode.camera_jpegs["left"]))

    def test_sample_identity_is_stable_for_same_source(self):
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "episode.h5"
            make_episode(source)
            sample_a = build_omnivla_samples(source, frame_indices=[0])[0]
            sample_b = build_omnivla_samples(source, frame_indices=[0])[0]
            self.assertEqual(sample_a.metadata["source_schema_version"], "v4.episode.v1")
            self.assertEqual(sample_a.metadata["target_time"], sample_b.metadata["target_time"])
            self.assertEqual(build_episode_identity(source), build_episode_identity(source))


def math_atan2(y: float, x: float) -> float:
    return float(np.arctan2(y, x))


def build_omnivla_samples_for_test() -> OmniVlaSample:
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "episode.h5"
        make_episode(path)
        return build_omnivla_samples(path, frame_indices=[0])[0]


if __name__ == "__main__":
    unittest.main()
