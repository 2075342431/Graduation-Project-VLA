"""从 V7 工程测绘回合生成 Nav2 地图和对应启动参数。"""

import argparse
import hashlib
import json
import math
from pathlib import Path

import cv2
import h5py
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[3]
FIXTURE = ROOT / "configs/tasks/research/v7_a_supply_park_v1.json"
RESOLUTION = 0.05
ORIGIN = (-12.0, -15.0)
UPPER = (17.0, 22.0)
LIDAR_RANGE = 16.0
ROBOT_RADIUS = 0.45


def load_survey(path, fixture, scene):
    with h5py.File(path) as survey:
        for key in ("scene_id", "base_layout_id"):
            if survey.attrs.get(key) != scene[key] or fixture[key] != scene[key]:
                raise ValueError(f"测绘回合、任务与场景的 {key} 不匹配")
        poses, scans = survey["odom_at_img"][:], survey["scan"][:]
        if poses.shape != (len(scans), 4) or scans.shape[1:] != (360,):
            raise ValueError("需要与 RGB 帧对齐的 Ranger 360 线雷达和仿真里程计")
        valid = np.isfinite(poses).all(axis=1) & np.any(scans > 0, axis=1)
        valid &= np.any(np.isfinite(scans), axis=1) & np.any(poses[:, :2] != 0, axis=1)
        if not valid.any():
            raise ValueError("测绘回合没有有效雷达和位姿")
        return poses[valid], scans[valid]


def rasterize(poses, scans):
    width, height = np.rint((np.array(UPPER) - ORIGIN) / RESOLUTION).astype(int)
    misses = np.zeros((height, width), dtype=np.uint16)
    hits = np.zeros_like(misses)
    angles = -math.pi + np.arange(scans.shape[1]) * (math.tau / scans.shape[1])

    def cell(xy):
        return np.floor((xy - ORIGIN) / RESOLUTION).astype(np.int32)

    for (x, y, yaw, _), scan in zip(poses, scans, strict=True):
        origin = cell(np.array([x, y]))  # V7 Ranger 的雷达 XY 偏移为 0
        direction = np.column_stack((np.cos(angles + yaw), np.sin(angles + yaw)))
        mask = (scan >= 0.15) & ~np.isnan(scan)
        distance = scan[mask]
        endpoints = cell(np.array([x, y]) + np.minimum(distance, LIDAR_RANGE)[:, None] * direction[mask])
        hit_raster = np.zeros((height, width), dtype=np.uint8)
        free_raster = np.zeros_like(hit_raster)
        for (column, row), hit in zip(endpoints, distance < LIDAR_RANGE, strict=True):
            cv2.line(free_raster, tuple(origin), (column, row), 1)
            if hit and 0 <= column < width and 0 <= row < height:
                hit_raster[row, column] = 1
        misses += free_raster & (1 - hit_raster)
        hits += hit_raster
    return hits, misses


def orchard_road(layout, shape):
    height, width = shape
    x = ORIGIN[0] + (np.arange(width) + 0.5) * RESOLUTION
    y = ORIGIN[1] + (np.arange(height) + 0.5) * RESOLUTION
    entry = layout["entry_x"]
    south = layout["south"]
    north = south + layout["work_length"] + layout["headland"]
    half_headland = layout["headland"] / 2
    half_lane = layout["clearance"] / 2
    half_main = layout["main_width"] / 2
    row_count = layout["aisles"] // 2
    columns = [entry + i * layout["pitch"] + (math.copysign(half_main - half_lane, i) if i else 0)
               for i in range(-row_count, row_count + 1)]

    def rect(left, bottom, right, top):
        return ((x >= left) & (x <= right))[None, :] & ((y >= bottom) & (y <= top))[:, None]

    road = rect(entry - half_main, south - 9, entry + half_main, south)
    for center in columns:
        half = half_main if center == entry else half_lane
        road |= rect(center - half, south - half_headland, center + half, north + half_headland)
    for headland in (south, north):
        road |= rect(columns[0] - half_lane, headland - half_headland,
                     columns[-1] + half_lane, headland + half_headland)
    return road


def build_map(out, poses, scans, layout, fixture):
    hits, misses = rasterize(poses, scans)
    road = orchard_road(layout, hits.shape)
    occupied = (hits >= 2) & ((3 * hits.astype(np.int32)) > misses)
    free = road & (misses >= 2) & ~occupied
    radius_cells = math.ceil(ROBOT_RADIUS / RESOLUTION)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius_cells + 1,) * 2)
    _, connected = cv2.connectedComponents(cv2.erode(free.astype(np.uint8), kernel))

    def component(pose):
        column, row = np.floor((np.array(pose[:2]) - ORIGIN) / RESOLUTION).astype(int)
        return connected[row, column]

    if not component(fixture["spawn"]) or component(fixture["spawn"]) != component(fixture["goal"]):
        raise ValueError("已测绘自由区在 Ranger 半径净空下未连通起点与终点")

    grid = np.full(hits.shape, 127, dtype=np.uint8)
    grid[free] = 254
    grid[occupied] = 0
    cv2.imwrite(str(out / "v7_orchard_a.pgm"), np.flipud(grid))
    (out / "v7_orchard_a.yaml").write_text(yaml.safe_dump({
        "image": "v7_orchard_a.pgm", "mode": "trinary", "resolution": RESOLUTION,
        "origin": [*ORIGIN, 0.0], "negate": 0, "occupied_thresh": 0.65, "free_thresh": 0.25,
    }, sort_keys=False), encoding="utf-8")
    return {"width": grid.shape[1], "height": grid.shape[0], "occupied_cells": int(occupied.sum()),
            "free_cells": int(free.sum()), "unknown_cells": int((grid == 127).sum()),
            "survey_frames_used": len(poses), "footprint_radius_m": ROBOT_RADIUS,
            "range_limit_m": LIDAR_RANGE, "spawn_goal_clearance_connected": True}


def write_params(out):
    params = yaml.safe_load((ROOT / "configs/nav2/nav2_orchard.yaml").read_text(encoding="utf-8"))
    amcl = params["amcl"]["ros__parameters"]
    amcl.update(set_initial_pose=False, laser_max_range=LIDAR_RANGE)
    planner = params["planner_server"]["ros__parameters"]["GridBased"]
    planner.update(tolerance=0.15, allow_unknown=False)
    global_map = params["global_costmap"]["global_costmap"]["ros__parameters"]
    global_map.update(track_unknown_space=True, plugins=["static_layer", "inflation_layer"],
                      robot_radius=ROBOT_RADIUS)
    global_map["inflation_layer"].update(inflate_around_unknown=True, inflation_radius=0.70)
    local_map = params["local_costmap"]["local_costmap"]["ros__parameters"]
    local_map.update(robot_radius=ROBOT_RADIUS)
    control = params["controller_server"]["ros__parameters"]
    control["general_goal_checker"].update(stateful=False, xy_goal_tolerance=0.19,
                                            yaw_goal_tolerance=0.17)
    for server in ("controller_server", "behavior_server", "velocity_smoother", "collision_monitor"):
        params[server]["ros__parameters"]["enable_stamped_cmd_vel"] = False
    params["velocity_smoother"]["ros__parameters"].update(
        max_velocity=[0.42, 0.0, 0.55], min_velocity=[-0.16, 0.0, -0.55],
    )
    control["FollowPath"] = {
        "plugin": "nav2_regulated_pure_pursuit_controller::RegulatedPurePursuitController",
        "desired_linear_vel": 0.40, "lookahead_dist": 0.80,
        "use_velocity_scaled_lookahead_dist": False,
        "use_rotate_to_heading": True, "rotate_to_heading_min_angle": 0.60,
        "rotate_to_heading_angular_vel": 0.40, "max_angular_accel": 1.2,
        "min_approach_linear_velocity": 0.07, "approach_velocity_scaling_dist": 0.9,
        "use_collision_detection": True, "max_allowed_time_to_collision_up_to_carrot": 1.2,
        "use_cost_regulated_linear_velocity_scaling": True,
        "cost_scaling_dist": 0.55, "inflation_cost_scaling_factor": 3.0,
        "regulated_linear_scaling_min_radius": 1.1,
        "regulated_linear_scaling_min_speed": 0.18,
        "allow_reversing": False, "transform_tolerance": 0.25,
    }
    del amcl["initial_pose"]
    (out / "nav2_v7_orchard.yaml").write_text(yaml.safe_dump(params, sort_keys=False), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--survey", required=True, type=Path, help="V7 工程测绘 HDF5")
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    config = json.loads(FIXTURE.read_text(encoding="utf-8"))
    fixture, = config["tasks"]
    scene_dir = ROOT / config["scene_dir"]
    scene = json.loads((scene_dir / "metadata.json").read_text(encoding="utf-8"))
    layout_path = scene_dir.parent / "source" / "layouts.json"
    if hashlib.sha256(layout_path.read_bytes()).hexdigest() != scene["source_sha256"]["layouts.json"]:
        raise ValueError("V7 源布局与当前适配场景的哈希不一致")
    layout = json.loads(layout_path.read_text(encoding="utf-8"))["A"]
    args.out.mkdir(parents=True, exist_ok=True)
    poses, scans = load_survey(args.survey, fixture, scene)
    report = build_map(args.out, poses, scans, layout, fixture)
    write_params(args.out)
    with args.survey.open("rb") as survey_file:
        report.update(scene_id=scene["scene_id"], survey=str(args.survey.resolve()),
                      survey_sha256=hashlib.file_digest(survey_file, "sha256").hexdigest())
    (args.out / "map_metrics.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
