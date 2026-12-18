import tempfile
import unittest
from pathlib import Path

import h5py
import numpy as np

from scripts.migrate_episode_v4 import migrate
from vla.data.episode_contract import apply_episode_schema, validate_episode
from vla.data.omnivla_contract import (
    OmnivlaContractError,
    build_omnivla_samples,
    validate_split_disjointness,
)
from vla.data.omnivla_dataset import (
    DatasetSplitError,
    deterministic_episode_split,
    load_episode_manifest,
)
from tests.test_omnivla_contract import make_episode as make_v4_episode


def make_legacy(path: Path, frames: int = 48, *, trajectory: str = "traj_a") -> None:
    dt = 0.2
    t = np.arange(frames, dtype=np.float64) * dt
    odom = np.zeros((frames, 6), dtype=np.float64)
    odom[:, 0] = t
    odom[:, 1] = t * 0.2
    odom[:, 4] = 0.2
    cmd = np.zeros((frames, 3), dtype=np.float64)
    cmd[:, 0] = t
    with h5py.File(path, "w") as f:
        f.attrs["instruction"] = "巡检果行"
        f.attrs["instruction_zh"] = "巡检果行"
        f.attrs["task_name"] = "legacy_row"
        f.attrs["trajectory_id"] = trajectory
        f.attrs["layout_id"] = "layout_a"
        f.attrs["success"] = 1
        f.attrs["sim_start"] = float(t[0])
        f.attrs["sim_end"] = float(t[-1])
        f.attrs["duration_sim"] = float(t[-1] - t[0])
        f.create_dataset("t", data=t)
        f.create_dataset("goal_ego", data=np.tile([2.0, 0.0, 2.0], (frames, 1)))
        f.create_dataset("odom_at_img", data=odom[:, :4])
        f.create_dataset("cmd_at_img", data=cmd[:, 1:])
        f.create_dataset("odom", data=odom)
        f.create_dataset("cmd", data=cmd)
        vlen = h5py.vlen_dtype(np.dtype("uint8"))
        rgb = f.create_dataset("rgb_jpeg", (frames,), dtype=vlen)
        for i in range(frames):
            rgb[i] = np.array([i % 255], dtype=np.uint8)


class OmnivlaDatasetTests(unittest.TestCase):
    def test_migration_is_side_effect_free_and_adds_trace_identity(self):
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "legacy.h5"
            output = Path(tmp) / "migrated.h5"
            make_legacy(source)
            source_bytes = source.read_bytes()
            result = migrate(source, output)
            self.assertEqual(source.read_bytes(), source_bytes)
            verdict = validate_episode(output)
            self.assertEqual(verdict.schema_version, "v4.episode.v1")
            self.assertIn("migration_source_identity", verdict.attrs)
            self.assertEqual(result["source_identity"], verdict.attrs["migration_source_identity"])
            samples = build_omnivla_samples(output, frame_indices=[0], allow_empty=True)
            self.assertTrue(samples)

    def test_deterministic_split_keeps_one_trajectory_together(self):
        with tempfile.TemporaryDirectory() as tmp:
            paths = []
            for index, trajectory in enumerate(("traj_a", "traj_b", "traj_c")):
                path = Path(tmp) / f"e{index}.h5"
                make_legacy(path, trajectory=trajectory)
                migrate(path, Path(tmp) / f"m{index}.h5")
                paths.append(Path(tmp) / f"m{index}.h5")
            entries = load_episode_manifest(paths)
            split = deterministic_episode_split(entries, validation_count=1)
            self.assertEqual(len(split["val"]), 1)
            self.assertEqual(len(split["train"]), 2)
            self.assertTrue({e.trajectory_id for e in split["train"]}.isdisjoint(
                {e.trajectory_id for e in split["val"]}))

    def test_joint_split_check_rejects_cross_split_leakage(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "e.h5"
            make_v4_episode(path)
            sample = build_omnivla_samples(path, frame_indices=[0])[0]
            train = [type(sample)(
                episode_path=sample.episode_path,
                frame_index=sample.frame_index,
                target_frame_index=sample.target_frame_index,
                instruction=sample.instruction,
                goal_pose=sample.goal_pose,
                actions=sample.actions,
                camera_validity=sample.camera_validity,
                target_camera_validity=sample.target_camera_validity,
                metadata={**sample.metadata, "split": "train"},
            )]
            val = [type(sample)(
                episode_path=sample.episode_path,
                frame_index=sample.frame_index,
                target_frame_index=sample.target_frame_index,
                instruction=sample.instruction,
                goal_pose=sample.goal_pose,
                actions=sample.actions,
                camera_validity=sample.camera_validity,
                target_camera_validity=sample.target_camera_validity,
                metadata={**sample.metadata, "split": "val"},
            )]
            with self.assertRaises(OmnivlaContractError):
                validate_split_disjointness(train, val)


if __name__ == "__main__":
    unittest.main()
