"""在新建 SLAM 地图上自主探索并保存同步的空间观测。"""

import argparse
from collections import deque
import json
import math
from pathlib import Path
import sys
import time

import cv2
import h5py
import numpy as np
import rclpy
from action_msgs.msg import GoalStatus
from lifecycle_msgs.msg import State
from lifecycle_msgs.srv import GetState
from nav2_msgs.action import NavigateToPose
from nav_msgs.msg import OccupancyGrid, Odometry, Path as NavPath
from rclpy.action import ActionClient
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy, qos_profile_sensor_data
from rclpy.time import Time
from sensor_msgs.msg import CameraInfo, Image, LaserScan, PointCloud2
from std_msgs.msg import String
from tf2_ros import Buffer, TransformException, TransformListener

from frontier import choose_goal

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "scripts"))
from collect_episodes import image_to_bgr, jpeg_encode, stamp_s, yaw_from_quat

CONFIG = ROOT / "configs/tasks/research/v7_a_exploration_row_guarded_v2.json"
CLOUD_LAYOUT = np.dtype({"names": ["x", "y", "z", "ring"], "formats": ["<f4", "<f4", "<f4", "<u2"],
                        "offsets": [0, 4, 8, 12], "itemsize": 16})
MAP_QOS = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL,
                     reliability=ReliabilityPolicy.RELIABLE)


class Exploration(Node):
    def __init__(self, config, out):
        super().__init__("orchard_exploration")
        self.config = config
        self.out = out
        self.directory = out / "maps"
        self.directory.mkdir()
        self.events = (out / "exploration.jsonl").open("x", encoding="utf-8", buffering=1)
        self.area = np.asarray(config["work_area_map_xyxy"], dtype=float)
        self.origin = self.area[:2]
        self.resolution = None
        self.grid = self.slam_grid = self.ray_free = self.last_ray_pose = None
        self.version = -1
        self.pose = self.odom = self.physics = self.camera_k = self.scan_info = None
        self.scans = deque(maxlen=12)
        self.images = deque(maxlen=4)
        self.frames = []
        self.cloud_topic = config.get("point_cloud_topic")
        self.cloud_messages = deque(maxlen=12)
        self.cloud_frames = []
        self.cloud_count = 0
        self.trail, self.truth_trace, self.excluded = [], [], []
        self.last_progress = self.last_trace = self.last_frame = -math.inf
        self.goal = self.pending = self.result = None
        self.goal_started = self.began = None
        self.last_report = 0.0
        self.n_goal = self.n_arrived = self.n_failed = self.plans = 0
        self.contact_baseline = None
        self.clock_last_moved_at = time.monotonic()
        self.tf = Buffer()
        self.listener = TransformListener(self.tf, self)
        self.map_pub = self.create_publisher(OccupancyGrid, "/bounded_map", MAP_QOS)
        self.create_subscription(OccupancyGrid, "/map", self.on_map, MAP_QOS)
        self.create_subscription(Odometry, "/odom", self.on_odom, 30)
        self.create_subscription(LaserScan, "/scan", self.on_scan, qos_profile_sensor_data)
        if self.cloud_topic:
            self.create_subscription(PointCloud2, self.cloud_topic, self.on_cloud, qos_profile_sensor_data)
        self.create_subscription(Image, "/camera/color/image_raw", self.on_image, qos_profile_sensor_data)
        self.create_subscription(CameraInfo, "/camera/color/camera_info", self.on_camera_info, 10)
        self.create_subscription(String, "/agri/physics", self.on_physics, 20)
        self.create_subscription(NavPath, "/plan", self.on_plan, 10)
        self.client = ActionClient(self, NavigateToPose, "/navigate_to_pose")
        self.state = self.create_client(GetState, "/bt_navigator/get_state")

    def log_event(self, kind, **detail):
        now = None if self.odom is None else self.odom[0]
        event = {"kind": kind, "sim_time": now, **detail}
        self.events.write(json.dumps(event, ensure_ascii=False) + "\n")
        if kind not in ("map", "plan"):
            print(json.dumps(event, ensure_ascii=False), flush=True)

    def on_odom(self, message):
        stamp = stamp_s(message)
        if self.odom is None or self.odom[0] != stamp:
            self.clock_last_moved_at = time.monotonic()
        pose = message.pose.pose
        self.odom = (stamp, pose.position.x, pose.position.y, yaw_from_quat(pose.orientation))

    def on_scan(self, message):
        self.scan_info = (message.angle_min, message.angle_increment, message.range_min, message.range_max)
        self.scans.append((stamp_s(message), np.asarray(message.ranges, dtype=np.float32)))

    def on_cloud(self, message):
        fields = {field.name: field.offset for field in message.fields}
        if (message.point_step != CLOUD_LAYOUT.itemsize or message.is_bigendian
                or fields != {"x": 0, "y": 4, "z": 8, "ring": 12} or message.height != 1):
            raise RuntimeError("三维点云字段或传感器版本与探索记录器不匹配")
        if message.width:
            self.cloud_count += 1
            self.cloud_messages.append(message)

    def cloud_sample(self, stamp):
        if not self.cloud_messages:
            return None
        message = min(self.cloud_messages, key=lambda cloud: abs(stamp_s(cloud) - stamp))
        cloud_time = stamp_s(message)
        if abs(cloud_time - stamp) > 0.08:
            return None
        try:
            tf = self.tf.lookup_transform("map", message.header.frame_id, Time.from_msg(message.header.stamp))
        except TransformException:
            return None
        t, q = tf.transform.translation, tf.transform.rotation
        points = np.frombuffer(message.data, dtype=CLOUD_LAYOUT).copy()
        return cloud_time, (t.x, t.y, t.z, q.x, q.y, q.z, q.w), points, message.header.frame_id

    def on_image(self, message):
        self.images.append(message)

    def on_camera_info(self, message):
        self.camera_k = list(message.k)

    def on_physics(self, message):
        report = json.loads(message.data)
        if report["scene_id"] != self.config["scene_id"]:
            raise RuntimeError("探索桥接的场景 ID 与配置不一致")
        self.physics = (report["stamp"], report["obstacle_contacts"])

    def on_plan(self, message):
        if self.goal is not None and message.poses:
            self.plans += 1
            if not self.goal["has_plan"]:
                self.goal["has_plan"] = True
                path = [[p.pose.position.x, p.pose.position.y] for p in message.poses]
                self.log_event("plan", index=self.goal["index"], path=path)

    def on_map(self, message):
        info = message.info
        if message.header.frame_id != "map" or not math.isclose(yaw_from_quat(info.origin.orientation), 0.0, abs_tol=1e-5):
            raise RuntimeError("探索区需要与 SLAM 栅格使用同一水平坐标系")
        res = info.resolution
        size = np.rint((self.area[2:] - self.origin) / res).astype(int)
        src = np.asarray(message.data, dtype=np.int8).reshape(info.height, info.width)
        xx = self.origin[0] + (np.arange(size[0]) + 0.5) * res
        yy = self.origin[1] + (np.arange(size[1]) + 0.5) * res
        cols = np.floor((xx - info.origin.position.x) / res).astype(int)
        rows = np.floor((yy - info.origin.position.y) / res).astype(int)
        col_ok = (cols >= 0) & (cols < info.width)
        row_ok = (rows >= 0) & (rows < info.height)
        grid = np.full((size[1], size[0]), -1, dtype=np.int8)
        grid[np.ix_(row_ok, col_ok)] = src[np.ix_(rows[row_ok], cols[col_ok])]
        self.resolution = res
        self.slam_grid = grid
        if self.ray_free is None:
            self.ray_free = np.zeros(grid.shape, dtype=np.uint8)
        self.publish_map(stamp_s(message))

    def integrate_scan(self):
        if self.slam_grid is None or not self.scans:
            return
        stamp, ranges = self.scans[-1]
        pose = self.map_pose(Time(seconds=stamp))
        if pose is None:
            return
        previous = self.last_ray_pose
        if previous and math.dist(pose[:2], previous[:2]) < 0.28 and (
            abs(math.remainder(pose[2] - previous[2], math.tau)) < 0.28
        ):
            return
        self.last_ray_pose = pose
        # No return clears only to the mapping range. The shorter of adjacent
        # returns bounds each angular gap without clearing behind an obstacle.
        limits = np.minimum(np.nan_to_num(ranges, nan=0.0, posinf=12.0), 12.0)
        limits = np.maximum(0.0, np.minimum.reduce((limits, np.roll(limits, 1), np.roll(limits, -1))) - 0.13)
        angle_min, angle_inc, _, _ = self.scan_info
        angles = angle_min + np.arange(len(limits)) * angle_inc + pose[2]
        endpoints = np.asarray(pose[:2]) + limits[:, None] * np.column_stack((np.cos(angles), np.sin(angles)))
        cells = np.floor((endpoints - self.origin) / self.resolution).astype(np.int32)
        cv2.fillPoly(self.ray_free, [cells], 1)
        self.publish_map(stamp)

    def publish_map(self, stamp):
        grid = self.slam_grid.copy()
        grid[(grid == -1) & (self.ray_free != 0)] = 0
        if np.array_equal(grid, self.grid):
            return
        self.grid = grid
        self.version += 1
        np.savez_compressed(self.directory / f"{self.version:04d}.npz", occupancy=grid,
                            slam_occupancy=self.slam_grid, origin=self.origin,
                            resolution=self.resolution, stamp=stamp)
        self.log_event("map", version=self.version, stamp=stamp,
                       known=int((grid >= 0).sum()), slam_known=int((self.slam_grid >= 0).sum()))
        bounded = OccupancyGrid()
        bounded.header.frame_id = "map"
        bounded.header.stamp = Time(seconds=stamp).to_msg()
        bounded.info.resolution = self.resolution
        bounded.info.height, bounded.info.width = grid.shape
        bounded.info.origin.position.x, bounded.info.origin.position.y = self.origin.tolist()
        bounded.info.origin.orientation.w = 1.0
        blocked = grid.copy()
        blocked[[0, -1], :] = 100
        blocked[:, [0, -1]] = 100
        bounded.data = blocked.reshape(-1).tolist()
        self.map_pub.publish(bounded)

    def map_pose(self, stamp):
        try:
            tf = self.tf.lookup_transform("map", "base_link", stamp)
        except TransformException:
            return None
        return (tf.transform.translation.x, tf.transform.translation.y,
                yaw_from_quat(tf.transform.rotation))

    def record(self):
        if self.began is None or self.odom is None or self.version < 0:
            return
        now, x, y, yaw = self.odom
        if now - self.last_trace >= 0.24:
            pose = self.map_pose(Time())
            if pose:
                self.pose = pose
                self.truth_trace.append([now, x, y, yaw, *pose])
                if not self.trail or math.dist(self.trail[-1], pose[:2]) >= 0.60:
                    self.trail.append(list(pose[:2]))
                self.last_trace = now
        while self.images:
            message = self.images[0]
            stamp = stamp_s(message)
            if stamp <= self.last_frame + 0.45:
                self.images.popleft()
                continue
            if not self.scans:
                return
            scan_time, ranges = min(self.scans, key=lambda row: abs(row[0] - stamp))
            pose = self.map_pose(Time.from_msg(message.header.stamp))
            cloud = self.cloud_sample(stamp) if self.cloud_topic else None
            if (pose is None or (self.cloud_topic and cloud is None)
                    or abs(scan_time - stamp) > 0.13 or scan_time < stamp - 0.04
                    or abs(now - stamp) > 0.13):
                if now - stamp < 0.18:
                    return
                self.images.popleft()
                continue
            self.images.popleft()
            self.frames.append((stamp, scan_time, self.version, pose, (x, y, yaw),
                                ranges.copy(), jpeg_encode(image_to_bgr(message), 85)))
            if cloud is not None:
                self.cloud_frames.append(cloud)
            self.last_frame = stamp

    def next_goal(self, now):
        candidate = choose_goal(self.grid, self.origin, self.resolution,
                                self.pose, self.trail, self.excluded, self.config.get("use_path_distance", False))
        if candidate is None:
            return False
        self.n_goal += 1
        self.goal = {**candidate, "index": self.n_goal, "has_plan": False}
        self.log_event("goal", map_version=self.version, **self.goal)
        self.goal_started = now
        request = NavigateToPose.Goal()
        request.pose.header.frame_id = "map"
        request.pose.header.stamp = self.get_clock().now().to_msg()
        x, y, yaw = candidate["pose"]
        p = request.pose.pose
        p.position.x, p.position.y = x, y
        p.orientation.z, p.orientation.w = math.sin(yaw / 2), math.cos(yaw / 2)
        self.pending = self.client.send_goal_async(request)
        return True

    def end_goal(self, status):
        if status == "succeeded":
            self.n_arrived += 1
        else:
            self.n_failed += 1
            self.excluded.append(self.goal["pose"][:2])
        self.log_event("goal_result", index=self.goal["index"], status=status, has_plan=self.goal["has_plan"])
        self.last_progress = self.odom[0]
        self.goal = self.pending = self.result = None

    def run(self):
        deadline = time.monotonic() + 100.0
        while time.monotonic() < deadline:
            rclpy.spin_once(self, timeout_sec=0.10)
            self.integrate_scan()
            cloud_ready = not self.cloud_topic or bool(self.cloud_messages)
            if self.grid is not None and self.odom and self.physics and cloud_ready and self.client.server_is_ready():
                if self.state.service_is_ready():
                    request = self.state.call_async(GetState.Request())
                    rclpy.spin_until_future_complete(self, request, timeout_sec=2.0)
                    if request.done() and request.result().current_state.id == State.PRIMARY_STATE_ACTIVE:
                        self.pose = self.map_pose(Time())
                        if self.pose:
                            break
        else:
            raise RuntimeError("空图 SLAM、雷达或 Nav2 生命周期启动超时")
        self.began = self.odom[0]
        self.contact_baseline = self.physics[1]
        self.log_event("start", map_pose=self.pose, map_version=self.version, bounds=self.area.tolist())
        no_goal_since = None
        while rclpy.ok():
            rclpy.spin_once(self, timeout_sec=0.025)
            self.integrate_scan()
            self.record()
            if time.monotonic() - self.clock_last_moved_at > 18:
                return "clock_stalled"
            now = self.odom[0]
            if now - self.began - self.last_report >= 15.0:
                self.last_report = now - self.began
                self.log_event("progress", keyframes=len(self.frames), maps=self.version + 1,
                               arrived=self.n_arrived, failed=self.n_failed)
            if self.physics[1] != self.contact_baseline:
                return "monitored_obstacle_contact"
            if now - self.began >= self.config["simulation_budget_s"]:
                return "sim_budget"
            if self.goal is None and self.pose and now - self.last_progress >= 1.0:
                if self.next_goal(now):
                    no_goal_since = None
                elif no_goal_since is None:
                    no_goal_since = now
                elif now - no_goal_since >= 8.0:
                    return "no_unvisited_reachable_viewpoint"
            elif self.goal is not None:
                if self.result is None and self.pending.done():
                    handle = self.pending.result()
                    if handle.accepted:
                        self.result = handle.get_result_async()
                    else:
                        self.end_goal("rejected")
                if self.result is not None and self.result.done():
                    status = self.result.result().status
                    self.end_goal("succeeded" if status == GoalStatus.STATUS_SUCCEEDED else f"nav2_status_{status}")
                elif self.goal is not None and now - self.goal_started >= self.config["navigation_goal_timeout_s"]:
                    if not self.cancel_goal():
                        return "navigation_cancel_timeout"
                    self.end_goal("goal_timeout")
        return "shutdown"

    def cancel_goal(self):
        if self.pending is None:
            return True
        if not self.pending.done():
            rclpy.spin_until_future_complete(self, self.pending, timeout_sec=3.0)
        if not self.pending.done():
            return False
        handle = self.pending.result()
        if not handle.accepted or (self.result is not None and self.result.done()):
            return True
        cancel = handle.cancel_goal_async()
        rclpy.spin_until_future_complete(self, cancel, timeout_sec=5.0)
        if not cancel.done():
            return False
        result = self.result or handle.get_result_async()
        rclpy.spin_until_future_complete(self, result, timeout_sec=5.0)
        return result.done()

    def save(self, reason):
        self.log_event("end", reason=reason)
        self.events.close()
        if self.frames:
            temp = self.out / "memory.h5.partial"
            with h5py.File(temp, "w") as memory:
                stamps, scan_stamps, versions, poses, truth, scans, images = zip(*self.frames)
                memory.attrs["scene_id"] = self.config["scene_id"]
                memory.attrs["frame_id"] = "map"
                memory.attrs["camera_k"] = self.camera_k or []
                memory.attrs["scan_angle_min_inc_range_min_max"] = self.scan_info
                memory.create_dataset("time_s", data=stamps)
                memory.create_dataset("scan_time_s", data=scan_stamps)
                memory.create_dataset("map_version", data=versions)
                memory.create_dataset("base_pose_map_xy_yaw", data=poses)
                memory.create_dataset("sim_odom_pose_xy_yaw_audit", data=truth)
                memory.create_dataset("scan_m", data=np.asarray(scans), compression="gzip")
                jpeg = memory.create_dataset("rgb_jpeg", (len(images),), dtype=h5py.vlen_dtype(np.dtype("uint8")))
                for i, image in enumerate(images):
                    jpeg[i] = image
                if self.cloud_frames:
                    cloud_times, cloud_poses, clouds, sensors = zip(*self.cloud_frames)
                    if len(clouds) != len(images) or len(set(sensors)) != 1:
                        raise RuntimeError("三维点云无法与图像一一对齐")
                    offsets = np.r_[0, np.cumsum([len(cloud) for cloud in clouds])]
                    group = memory.create_group("lidar_3d")
                    group.attrs["sensor_frame"] = sensors[0]
                    group.create_dataset("time_s", data=cloud_times)
                    group.create_dataset("sensor_pose_map_xyz_xyzw", data=cloud_poses)
                    group.create_dataset("offsets", data=offsets)
                    group.create_dataset("points_xyz_ring", data=np.concatenate(clouds), compression="gzip")
            temp.replace(self.out / "memory.h5")
        (self.out / "trace.json").write_text(json.dumps(self.truth_trace) + "\n", encoding="utf-8")
        report = {
            "reason": reason, "scope": self.config, "nav2_goals": self.n_goal,
            "nav2_arrived": self.n_arrived, "nav2_failed": self.n_failed, "plans_published": self.plans,
            "keyframes": len(self.frames), "map_snapshots": self.version + 1,
            "cloud_keyframes": len(self.cloud_frames), "cloud_messages_received": self.cloud_count,
            "elapsed_sim_s": None if self.began is None else self.odom[0] - self.began,
            "monitored_obstacle_contacts": None if self.contact_baseline is None else self.physics[1] - self.contact_baseline,
        }
        (self.out / "exploration_metrics.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(report, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--config", type=Path, default=CONFIG)
    args = parser.parse_args()
    config = json.loads(args.config.read_text(encoding="utf-8"))
    scene = json.loads((ROOT / config["scene_dir"] / "metadata.json").read_text(encoding="utf-8"))
    if scene["scene_id"] != config["scene_id"]:
        raise ValueError("探索任务与选定场景的版本 ID 不一致")
    args.out.mkdir(parents=True, exist_ok=True)
    rclpy.init(args=["--ros-args", "-p", "use_sim_time:=true"])
    node = Exploration(config, args.out)
    reason = "exception"
    try:
        reason = node.run()
    except KeyboardInterrupt:
        reason = "interrupted"
    finally:
        if node.cancel_goal() and rclpy.ok():
            until = time.monotonic() + 1.0
            while time.monotonic() < until:
                rclpy.spin_once(node, timeout_sec=0.05)
                node.record()
        node.save(reason)
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
    return 0 if reason in ("sim_budget", "no_unvisited_reachable_viewpoint") else 1


if __name__ == "__main__":
    raise SystemExit(main())
