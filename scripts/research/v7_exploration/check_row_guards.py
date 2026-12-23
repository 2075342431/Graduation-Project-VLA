"""在隔离 ROS 域验证种植带阻挡、地头放行，并采样用于规划复核。"""

import argparse
from collections import deque
import json
import math
from pathlib import Path
import sys
import time

import cv2
import numpy as np
import rclpy
import yaml
from action_msgs.msg import GoalStatus
from geometry_msgs.msg import PoseStamped, Twist
from nav2_msgs.action import ComputePathToPose
from nav_msgs.msg import Odometry
from rclpy.action import ActionClient
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Image, LaserScan
from std_msgs.msg import String

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "scripts"))
from collect_episodes import image_to_bgr, jpeg_encode, stamp_s, yaw_from_quat
from episode_start import EpisodeStart

SCENE = ROOT / "assets/agri_vln_v7/orchard_a_row_guarded"
CROSSING_Y = 7.68
HEADLAND_Y = 20.0
WEST_LANE_X = 5.15
EAST_LANE_X = 9.25
MAP_ORIGIN = np.array([3.25, -10.5])
MAP_RESOLUTION = 0.05
MAP_SIZE = (156, 674)


class RowCheck(Node):
    def __init__(self, scene, out):
        super().__init__("v7_row_check")
        self.scene = scene
        self.out = out
        self.odom = self.physics = self.scan = self.image = None
        self.trace = None
        self.sources = deque(maxlen=12)
        self.publisher = self.create_publisher(Twist, "/cmd_vel", 10)
        self.create_subscription(Odometry, "/odom", self.on_odom, 30)
        self.create_subscription(String, "/agri/physics", self.on_physics, 15)
        self.create_subscription(LaserScan, "/scan", self.on_scan, qos_profile_sensor_data)
        self.create_subscription(Image, "/camera/color/image_raw", self.on_image, qos_profile_sensor_data)
        self.start = EpisodeStart(self)

    def on_odom(self, message):
        pose = message.pose.pose
        self.odom = (stamp_s(message), pose.position.x, pose.position.y, yaw_from_quat(pose.orientation),
                     message.twist.twist.linear.x, message.twist.twist.angular.z)
        if self.trace is not None:
            self.trace.append(self.odom)

    def on_physics(self, message):
        report = json.loads(message.data)
        if report["scene_id"] == self.scene["scene_id"]:
            self.physics = (report["stamp"], report["obstacle_contacts"])

    def on_scan(self, message):
        self.scan = message
        self.sources.append(message)

    def on_image(self, message):
        self.image = message

    def spin_until(self, pred, timeout_sim, wall_guard=20.0):
        began = self.odom[0] if self.odom else None
        end = time.monotonic() + wall_guard
        while rclpy.ok() and time.monotonic() < end:
            rclpy.spin_once(self, timeout_sec=0.04)
            if pred():
                return True
            if began is not None and self.odom[0] - began >= timeout_sim:
                break
        return False

    def reset(self, target):
        reason = self.start.confirm(self.scene, target, lambda: self.odom)
        if reason:
            raise RuntimeError(reason)
        stamp = self.odom[0]
        if not self.spin_until(lambda: self.physics is not None and self.scan is not None and (
            abs(self.physics[0] - self.odom[0]) <= 0.20
            and stamp_s(self.scan) >= stamp
        ), 2.0, wall_guard=12):
            raise RuntimeError("重置后接触遥测或雷达尚未同步")

    def drive(self, name, start, goal_x, timeout, contact_expected):
        self.reset(start)
        pose0 = self.odom
        before = self.physics[1]
        scan = self.scan
        ray = round(-scan.angle_min / scan.angle_increment)
        front = float(scan.ranges[ray])
        if self.image:
            (self.out / f"{name}_start.jpg").write_bytes(jpeg_encode(image_to_bgr(self.image), 85).tobytes())
        self.trace = [pose0]
        next_command = -math.inf
        command = Twist()
        command.linear.x = 0.40

        def done():
            nonlocal next_command
            if self.physics[1] > before or self.odom[1] >= goal_x:
                return True
            if self.odom[0] >= next_command:
                self.publisher.publish(command)
                next_command = self.odom[0] + 0.08
            return False

        try:
            finished = self.spin_until(done, timeout, wall_guard=70)
        finally:
            self.publisher.publish(Twist())
            self.spin_until(lambda: False, 1.25, wall_guard=10)
        path, self.trace = self.trace, None
        hit = self.physics[1] - before
        end = self.odom
        result = {"start": list(pose0[1:4]), "final": list(end[1:4]), "max_x": max(p[1] for p in path),
                  "front_lidar_at_start_m": front if math.isfinite(front) else None,
                  "monitor_contacts": hit, "stopped_mps": abs(end[4]), "trace": path}
        if self.image:
            (self.out / f"{name}_final.jpg").write_bytes(jpeg_encode(image_to_bgr(self.image), 85).tobytes())
        result["passed"] = finished and abs(end[4]) < 0.05
        if contact_expected:
            result["passed"] &= hit >= 1 and result["max_x"] < 6.10 and 0.70 <= front <= 1.15
        else:
            result["passed"] &= hit == 0 and end[1] >= goal_x and abs(end[2] - start[1]) <= 0.45
        return result

    def survey(self, points):
        grid = np.zeros((MAP_SIZE[1], MAP_SIZE[0]), dtype=np.uint8)
        hits = np.zeros_like(grid)
        for x, y in points:
            self.reset([x, y, math.pi / 2])
            _, px, py, yaw, _, _ = self.odom
            scan = self.scan
            distances = np.asarray(scan.ranges, dtype=float)
            azimuth = scan.angle_min + np.arange(len(distances)) * scan.angle_increment + yaw
            directions = np.column_stack((np.cos(azimuth), np.sin(azimuth)))
            ray_distance = np.minimum(np.nan_to_num(distances, nan=0, posinf=14.0), 14.0)
            shorter = np.minimum.reduce((ray_distance, np.roll(ray_distance, -1), np.roll(ray_distance, 1)))
            vertices = np.array([px, py]) + np.maximum(0, shorter - 0.08)[:, None] * directions
            cells = np.floor((vertices - MAP_ORIGIN) / MAP_RESOLUTION).astype(np.int32)
            cv2.fillPoly(grid, [cells], 1)
            valid = (distances >= 0.15) & (distances < 14.0)
            surface = np.array([px, py]) + distances[valid, None] * directions[valid]
            cells = np.floor((surface - MAP_ORIGIN) / MAP_RESOLUTION).astype(np.int32)
            bounds = (cells >= 0).all(axis=1) & (cells < MAP_SIZE).all(axis=1)
            col, row = cells[bounds].T
            hits[row, col] = 1
        pgm = np.full(grid.shape, 127, dtype=np.uint8)
        pgm[grid > 0] = 254
        pgm[hits > 0] = 0
        pgm[[0, -1], :] = 0
        pgm[:, [0, -1]] = 0
        if not cv2.imwrite(str(self.out / "row_check.pgm"), np.flipud(pgm)):
            raise RuntimeError("写入实测雷达地图失败")
        (self.out / "row_check.yaml").write_text(yaml.safe_dump({
            "image": "row_check.pgm", "resolution": MAP_RESOLUTION,
            "origin": [*MAP_ORIGIN.tolist(), 0.0], "trinary": True,
            "negate": 0, "occupied_thresh": 0.65, "free_thresh": 0.25,
        }, sort_keys=False), encoding="utf-8")


def inside_strip(x, y, strip):
    left, bottom, right, top = strip["bounds_xyxy"]
    return left <= x <= right and bottom <= y <= top


def check_plan(scene, out):
    node = Node("v7_row_plan_check")
    try:
        client = ActionClient(node, ComputePathToPose, "/compute_path_to_pose")
        if not client.wait_for_server(timeout_sec=25):
            raise RuntimeError("Nav2 规划 action 未就绪")
        request = ComputePathToPose.Goal()
        request.planner_id = "GridBased"
        request.use_start = True
        for attr, x in (("start", WEST_LANE_X), ("goal", EAST_LANE_X)):
            pose = PoseStamped()
            pose.header.frame_id = "map"
            pose.pose.position.x, pose.pose.position.y = x, CROSSING_Y
            pose.pose.orientation.w = 1.0
            setattr(request, attr, pose)
        sent = client.send_goal_async(request)
        rclpy.spin_until_future_complete(node, sent, timeout_sec=12)
        if not sent.done() or not sent.result().accepted:
            raise RuntimeError("Nav2 未接受跨行规划请求")
        handle = sent.result()
        result = handle.get_result_async()
        rclpy.spin_until_future_complete(node, result, timeout_sec=18)
        if not result.done():
            handle.cancel_goal_async()
            raise RuntimeError("跨行规划超时")
        response = result.result()
        path = [[p.pose.position.x, p.pose.position.y] for p in response.result.path.poses]
        length = sum(math.dist(a, b) for a, b in zip(path, path[1:]))
        middle = next(s for s in scene["crop_row_guards"] if s["bounds_xyxy"][0] < 7.2 < s["bounds_xyxy"][2])
        center_x = sum(middle["bounds_xyxy"][::2]) / 2
        passes = []
        sampled_points = []
        for a, b in zip(path, path[1:]):
            steps = max(1, math.ceil(math.dist(a, b) / 0.025))
            sampled_points.extend((a[0] + (b[0]-a[0])*i/steps, a[1] + (b[1]-a[1])*i/steps)
                                  for i in range(steps))
            if a[0] < center_x <= b[0] or b[0] < center_x <= a[0]:
                frac = (center_x - a[0]) / (b[0] - a[0])
                passes.append(a[1] + frac * (b[1] - a[1]))
        intrusions = sum(any(inside_strip(*xy, s) for s in scene["crop_row_guards"]) for xy in sampled_points)
        checks = {"scene_id": scene["scene_id"], "nav2_status": response.status, "length_m": length,
                  "lane_crossing_y_m": passes, "crop_strip_samples": intrusions, "path": path}
        checks["passed"] = (response.status == GoalStatus.STATUS_SUCCEEDED and bool(passes) and not intrusions and
                            math.dist(path[-1], [EAST_LANE_X, CROSSING_Y]) <= 0.22)
        (out / "nav2_row_plan.json").write_text(json.dumps(checks, indent=2) + "\n", encoding="utf-8")
        print(json.dumps({k: v for k,v in checks.items() if k!="path"}, indent=2), flush=True)
        return 0 if checks["passed"] else 1
    finally:
        node.destroy_node()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--plan-only", action="store_true")
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    scene = json.loads((SCENE / "metadata.json").read_text(encoding="utf-8"))
    rclpy.init()
    if args.plan_only:
        try:
            return check_plan(scene, args.out)
        finally:
            rclpy.shutdown()
    node = RowCheck(scene, args.out)
    try:
        if not node.spin_until(lambda: node.odom is not None, 4, wall_guard=30):
            raise RuntimeError("未收到仿真里程计")
        away = node.drive("blocked", [WEST_LANE_X, CROSSING_Y, 0.0], EAST_LANE_X, 12.0, True)
        head = node.drive("headland", [WEST_LANE_X, HEADLAND_Y, 0.0], EAST_LANE_X - 0.08, 16.0, False)
        result = {"scene_id": scene["scene_id"], "blocked_attempt": away, "headland_attempt": head}
        (args.out / "physics_checks.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
        print(json.dumps({k: {a:b for a,b in v.items() if a!="trace"} if isinstance(v,dict) else v for k,v in result.items()},
                         indent=2), flush=True)
        if not away["passed"] or not head["passed"]:
            return 1
        node.survey([(x, y) for x in (WEST_LANE_X, EAST_LANE_X) for y in (-8.5, -2.0, 7.68, 14.5, 20.0)]
                    + [(7.2, 20.0), (WEST_LANE_X, CROSSING_Y)])
        return 0
    finally:
        node.publisher.publish(Twist())
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    raise SystemExit(main())
