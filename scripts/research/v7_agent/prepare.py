"""Combine the established parking recipe with the guarded survey map and 3D obstacle layer."""

import argparse
import json
from pathlib import Path

import h5py
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[3]
DEFAULT_SURVEY = ROOT / "data/qa/v7_a_guarded_3d_explore_sfap5tf1"
DEFAULT_PARKING = ROOT / "data/qa/v7_a_nav2_park_lexeuhva/conservative/nav2_v7_orchard.yaml"
FIXTURE = ROOT / "configs/tasks/research/v7_a_supply_park_v1.json"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--survey", type=Path, default=DEFAULT_SURVEY)
    parser.add_argument("--parking-params", type=Path, default=DEFAULT_PARKING)
    args = parser.parse_args()
    survey = args.survey.resolve()
    archive = survey / "exploration/memory.h5"
    survey_map = survey / "exploration/slam_observed_map.yaml"
    params = yaml.safe_load(args.parking_params.read_text())
    guarded = yaml.safe_load((survey / "params/nav2_v7_exploration.yaml").read_text())
    params["local_costmap"] = guarded["local_costmap"]

    with h5py.File(archive) as observations:
        world = observations["sim_odom_pose_xy_yaw_audit"][:]
        mapped = observations["base_pose_map_xy_yaw"][:]
        scene_id = observations.attrs["scene_id"]

    def register(pose):
        nearby = np.argsort(np.linalg.norm(world[:, :2] - pose[:2], axis=1))[:10]
        delta = mapped[nearby] - world[nearby]
        delta[:, 2] = (delta[:, 2] + np.pi) % (2 * np.pi) - np.pi
        return (np.asarray(pose) + np.median(delta, axis=0)).tolist()

    task, = json.loads(FIXTURE.read_text())["tasks"]
    setup = {
        "scene_id": scene_id,
        "map": str(survey_map),
        "reference_archive": str(archive),
        "spawn_map": register(task["spawn"]),
        "goal_map": register(task["goal"]),
    }
    x, y, yaw = setup["spawn_map"]
    amcl = params["amcl"]["ros__parameters"]
    amcl.update(set_initial_pose=True, initial_pose={"x": x, "y": y, "z": 0.0, "yaw": yaw})
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "nav2_agent.yaml").write_text(yaml.safe_dump(params, sort_keys=False))
    (args.out / "navigation.json").write_text(json.dumps(setup, indent=2) + "\n")
    print(json.dumps(setup))


if __name__ == "__main__":
    main()
