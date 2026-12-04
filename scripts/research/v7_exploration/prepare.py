"""为 V7 空图探索生成 SLAM Toolbox 与 Nav2 参数。"""

import argparse
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import yaml

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "v7_nav2"))
from prepare import write_params


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--lidar-3d", action="store_true")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory() as temporary:
        params_dir = Path(temporary)
        write_params(params_dir)
        nav2 = yaml.safe_load((params_dir / "nav2_v7_orchard.yaml").read_text(encoding="utf-8"))
    slam = yaml.safe_load((ROOT / "configs/nav2/mapper_params_online_async.yaml").read_text(encoding="utf-8"))
    slam["slam_toolbox"]["ros__parameters"].update(
        resolution=0.10, map_update_interval=1.25, max_laser_range=12.0,
        minimum_travel_distance=0.28, minimum_travel_heading=0.40,
        minimum_time_interval=0.30, enable_interactive_mode=False,
        occupancy_threshold=0.20, min_pass_through=0,
    )
    (args.out / "slam_v7_exploration.yaml").write_text(yaml.safe_dump(slam, sort_keys=False), encoding="utf-8")
    nav2.pop("amcl")
    global_map = nav2["global_costmap"]["global_costmap"]["ros__parameters"]
    global_map["static_layer"].update(map_topic="/bounded_map")
    global_map["inflation_layer"].update(inflation_radius=0.62)
    local_map = nav2["local_costmap"]["local_costmap"]["ros__parameters"]
    voxel = local_map["voxel_layer"]
    voxel["publish_voxel_map"] = False
    if args.lidar_3d:
        voxel.update(observation_sources="scan cloud", z_resolution=0.065, max_obstacle_height=0.95)
        voxel["cloud"] = {
            "topic": "/lidar/points", "data_type": "PointCloud2", "marking": True, "clearing": False,
            "min_obstacle_height": 0.15, "max_obstacle_height": 0.95,
            "obstacle_min_range": 0.15, "obstacle_max_range": 4.0,
        }
    control = nav2["controller_server"]["ros__parameters"]
    control["general_goal_checker"].update(xy_goal_tolerance=0.27, yaw_goal_tolerance=0.70)
    control["FollowPath"].update(desired_linear_vel=0.55, lookahead_dist=0.88, rotate_to_heading_angular_vel=0.48)
    nav2["velocity_smoother"]["ros__parameters"].update(max_velocity=[0.57, 0.0, 0.62])
    (args.out / "nav2_v7_exploration.yaml").write_text(yaml.safe_dump(nav2, sort_keys=False), encoding="utf-8")


if __name__ == "__main__":
    main()
