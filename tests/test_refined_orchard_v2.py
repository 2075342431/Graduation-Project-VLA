"""Synthetic checks of the production orchard protocol and artifact entry points."""

import math
import tempfile
import unittest
import warnings
from pathlib import Path

import h5py
import numpy as np
import torch

from scripts.episode_start import StartObservations, offset_spawn
from vla.data.artifacts import (ARTIFACT_VERSION, cache_metadata, feature_sha256, manifest_sha256,
                                state_sha256, verify_cache, verify_checkpoint)
from vla.data.episode_dataset import EpisodeDataset
from vla.task_protocol import BranchProgress, ParkingHold, REFINED_V2


class TaskTests(unittest.TestCase):
    def test_first_success_and_tail_hold_are_distinct(self):
        hold = ParkingHold((0, 0), 0, .5, math.radians(15), .05, .08, 2)
        for i in range(10):
            hold.update((i / 4, 0, 0, 0, 0, 0))
        self.assertEqual(hold.first_success, 2)
        self.assertEqual(hold.duration, 2.25)
        hold.update((2.5, .06, 0, 0, 0, 0))  # displacement speed exceeds .05
        self.assertEqual(hold.first_success, 2)
        self.assertEqual(hold.duration, 0)

    def test_hold_discontinuity_and_heading(self):
        hold = ParkingHold((0, 0), 0, .5, .2, .05, .08, .5)
        for row in [(0, 0, 0, 0, 0, 0), (.25, 0, 0, 0, 0, 0), (.7, 0, 0, 0, 0, 0),
                    (.95, 0, 0, .3, 0, 0), (1.2, 0, 0, 0, 0, 0)]:
            hold.update(row)
        self.assertIsNone(hold.first_success)
        self.assertEqual(hold.duration, 0)

    def test_branch_requires_geometry_and_direction(self):
        branch = BranchProgress((0, 0), .6, math.pi)
        for row in [(0, -3, 0, math.pi, .4, 0), (1, 1, 0, 0, .4, 0),
                    (2, -3, .7, math.pi, .4, 0), (3, -3, 0, 0, .4, 0)]:
            branch.update(row)
        self.assertEqual(branch.progress, 0)
        branch.update((4, -2.1, 0, -math.pi, .4, 0))
        self.assertEqual(branch.progress, 2.1)

    def test_t2_masks_cutoff_in_both_waypoint_modes(self):
        with tempfile.TemporaryDirectory() as root:
            episode = Path(root) / "episode.h5"
            with h5py.File(episode, "w") as f:
                times = np.arange(0., 4.25, .25)
                f["t"] = [1.0, 2.5, 3.0, 4.0]
                f["odom"] = np.stack([times, times * .5, times * 0, times * 0,
                                      times * 0 + .5, times * 0], axis=1)
                f["cmd_at_img"] = np.tile([.5, 0], (4, 1))
                f["goal_ego"] = np.zeros((4, 3))
                f.attrs.update(goal_global=[2, 0], task_protocol=REFINED_V2, baseline_task="T2",
                               supervision_end_sim=3.0, centerline="[[0, 0], [1.1, 0]]")
            ds = EpisodeDataset([episode], {}, horizon=5, dt=.5)
            for index, expected in enumerate(((True, [1, 1, 1, 0, 0]), (True, [0]*5),
                                              (False, [0]*5), (False, [0]*5))):
                stop, mask = ds.supervision_masks[index]
                self.assertEqual((stop, mask.tolist()), expected)
                self.assertEqual(ds.samples[index][6], 0)
                self.assertTrue((ds.samples[index][5][~mask] == 0).all())
            ideal = EpisodeDataset([episode], {}, horizon=5, dt=.5, ideal_waypoints=True)
            self.assertEqual(ideal.supervision_masks[0][1].tolist(), [1, 1, 0, 0, 0])
            with h5py.File(episode, "a") as f:
                del f.attrs["task_protocol"]
            legacy = EpisodeDataset([episode], {}, horizon=5, dt=.5)
            self.assertEqual(legacy.samples[-1][6], 1)
            self.assertTrue(legacy.supervision_masks[-1][1].all())


class ResetTests(unittest.TestCase):
    def test_fresh_pose_stability_and_sensor_pair(self):
        obs = StartObservations()
        obs.ack = 10.
        target = offset_spawn((3, 4, 0), .28, .1)
        self.assertFalse(obs.update((9.99, *target, 0, 0), target))
        self.assertFalse(obs.update((10.1, target[0], target[1], math.pi / 2, 0, 0), target))
        self.assertFalse(obs.update((10.2, *target, 0, 0), target))
        self.assertFalse(obs.update((10.4, *target, 0, 0), target))
        obs.rgb, obs.scan = 10.6, 10.15
        self.assertFalse(obs.update((10.6, *target, 0, 0), target))
        obs.scan = 10.59
        self.assertTrue(obs.update((10.6, *target, 0, 0), target))
        self.assertFalse(obs.update((10.7, *target, .08, 0), target))
        self.assertFalse(obs.update((11.1, *target, 0, 0), target))


class ArtifactTests(unittest.TestCase):
    def test_cache_data_and_order_even_in_legacy_mode(self):
        with tempfile.TemporaryDirectory() as root:
            ep_path, cache_path = (Path(root) / name for name in ("ep.h5", "cache.h5"))
            with h5py.File(ep_path, "w") as ep:
                ep["t"] = [1.0, 2.0]
                ep.attrs["instruction"] = "left"
            with h5py.File(ep_path, "r") as ep:
                expected = cache_metadata(ep, ep_path, {"model": "fake", "revision": ""})
            with h5py.File(cache_path, "w") as cache:
                cache["feat"] = np.zeros((2, 1, 4))
                cache["t"] = [1.0, 2.0]
                cache["frame_idx"] = [0, 1]
                cache.attrs.update(expected, feature_dim=4, num_tokens=1,
                                   feature_sha256=feature_sha256(cache["feat"]))
                with h5py.File(ep_path, "r") as ep:
                    self.assertEqual(verify_cache(cache, ep, expected, cache_path), (4, 1))
                    cache["feat"][0, 0, 0] = 1
                    with self.assertRaisesRegex(ValueError, "feature_sha256"):
                        verify_cache(cache, ep, expected, cache_path)
                    cache["feat"][0, 0, 0] = 0
                    cache["frame_idx"][:] = [1, 0]
                    with self.assertRaisesRegex(ValueError, "frame_idx"):
                        verify_cache(cache, ep, expected, cache_path, legacy=True)
                    cache["frame_idx"][:] = [0, 1]
                    with self.assertRaisesRegex(ValueError, "instruction"):
                        verify_cache(cache, ep, dict(expected, instruction="right"), cache_path, legacy=True)
                    del cache.attrs["episode_sha256"]
                    with self.assertRaisesRegex(ValueError, "episode_sha256"):
                        verify_cache(cache, ep, expected, cache_path)
                    with warnings.catch_warnings(record=True) as caught:
                        verify_cache(cache, ep, expected, cache_path, legacy=True)
                    self.assertTrue(caught)

    def test_checkpoint_binds_manifest_and_weights(self):
        config = {"arch": "mlp", "backbone": {"model": "fake"}, "num_tokens": 1,
                  "num_waypoints": 10, "use_goal": False, "lidar_dim": 0, "label_protocols": ["legacy"]}
        state = {"head": torch.tensor([1., 2.])}
        manifest = dict(config, artifact_version=ARTIFACT_VERSION, legacy_artifacts=False)
        provenance = {"manifest": manifest, "manifest_sha256": manifest_sha256(manifest),
                      "state_sha256": state_sha256(state)}
        checkpoint = dict(config=config, state_dict=state, provenance=provenance)
        verify_checkpoint(checkpoint, False)
        state["head"][0] = 8.
        with self.assertRaisesRegex(ValueError, "state_sha256"):
            verify_checkpoint(checkpoint, True)
        with self.assertRaisesRegex(ValueError, "历史 checkpoint"):
            verify_checkpoint({"config": config}, False)


if __name__ == "__main__":
    unittest.main()
