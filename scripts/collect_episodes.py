"""用 Nav2 作为专家，在 Isaac 果园里逐任务采集 VLA 示范数据（HDF5）。

每条 episode 记录：
  - 前视 RGB（JPEG 压缩，默认 5 Hz）
  - 专家指令 /cmd_vel（Nav2 输出）
  - 真值里程计 /odom（30 Hz）、雷达 /scan（对齐到图像）
  - 语言指令、任务类型、目标点（地图系 + 每帧车体系）
  - 成功/失败、仿真起止时间、相机内参

运行前提：Isaac 桥接已在跑（/camera、/odom、/scan、/cmd_vel、/reset），
宿主机 Nav2 已 bringup（/navigate_to_pose）。推荐流程：

  scripts/collect_episodes.sh --tasks configs/tasks/orchard_approach.json

数据写到 data/episodes/<scene>/<task>_<时间>.h5，另写 summary.json。
"""

import argparse
import datetime as dt
import json
import math
import os
import re
import time
from pathlib import Path

import cv2
import h5py
import numpy as np
import rclpy
from action_msgs.msg import GoalStatus
from geometry_msgs.msg import PoseStamped, PoseWithCovarianceStamped, Twist
from nav2_msgs.action import NavigateToPose
from nav_msgs.msg import Odometry
from rclpy.action import ActionClient
from rclpy.node import Node
from rclpy.qos import (DurabilityPolicy, QoSProfile, ReliabilityPolicy,
                       qos_profile_sensor_data)
from sensor_msgs.msg import CameraInfo, Image, LaserScan
from std_msgs.msg import Float64MultiArray, String
from std_srvs.srv import Trigger

ROOT = Path(__file__).resolve().parents[1]
import sys
sys.path.insert(0, str(ROOT))

from vla.data.episode_contract import apply_episode_schema  # noqa: E402

SIDE_CAMERAS = ("left", "right", "rear")

from agri_task_runtime import REFINED_V2, PhysicsMonitor, TaskScore, agri_tasks
from episode_start import EpisodeStart, offset_spawn

STATUS_NAMES = {
    GoalStatus.STATUS_SUCCEEDED: "succeeded",
    GoalStatus.STATUS_ABORTED: "aborted",
    GoalStatus.STATUS_CANCELED: "canceled",
}


class RosContextInvalid(RuntimeError):
    """ROS context disappeared while an episode was being driven."""


def stamp_s(msg):
    return msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9


def yaw_from_quat(q):
    return math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))


def path_errors(centerline, x, y, yaw):
    """最近路径段的有符号横向误差（左正）与航向误差。"""
    pts = [(float(px), float(py)) for px, py in centerline]
    best = (float("inf"), 0.0, 0.0)
    for (x0, y0), (x1, y1) in zip(pts[:-1], pts[1:]):
        dx, dy = x1 - x0, y1 - y0
        d2 = dx * dx + dy * dy
        if d2 < 1e-9:
            continue
        a = max(0.0, min(1.0, ((x - x0) * dx + (y - y0) * dy) / d2))
        px, py = x0 + a * dx, y0 + a * dy
        dist = math.hypot(x - px, y - py)
        if dist < best[0]:
            seg_yaw = math.atan2(dy, dx)
            cte = -(x - px) * math.sin(seg_yaw) + (y - py) * math.cos(seg_yaw)
            heading = (yaw - seg_yaw + math.pi) % (2.0 * math.pi) - math.pi
            best = (dist, cte, heading)
    return best


def image_to_bgr(msg):
    arr = np.frombuffer(msg.data, dtype=np.uint8).reshape(msg.height, msg.width, -1)
    if msg.encoding.lower() in ("rgb8", "rgba8"):
        return arr[..., :3][..., ::-1].copy()
    if msg.encoding.lower() in ("bgr8", "bgra8"):
        return arr[..., :3].copy()
    raise ValueError(f"unsupported image encoding: {msg.encoding}")


def image_to_depth(msg):
    if msg.encoding.lower() != "32fc1":
        raise ValueError(f"unsupported depth encoding: {msg.encoding}")
    return np.frombuffer(msg.data, dtype=np.float32).reshape(msg.height, msg.width).copy()


def jpeg_encode(bgr, quality):
    ok, buf = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, int(quality)])
    if not ok:
        raise RuntimeError("cv2.imencode failed")
    return np.frombuffer(buf.tobytes(), dtype=np.uint8)


def depth_encode(depth_m):
    mm = np.clip(np.nan_to_num(depth_m, nan=0.0, posinf=0.0) * 1000.0, 0, 65535)
    ok, buf = cv2.imencode(".png", mm.astype(np.uint16))
    if not ok:
        raise RuntimeError("cv2.imencode depth failed")
    return np.frombuffer(buf.tobytes(), dtype=np.uint8)


_BLANK_PNG = np.frombuffer(
    cv2.imencode(".png", np.zeros((1, 1), dtype=np.uint16))[1].tobytes(), dtype=np.uint8)


class Episode:
    """单条 episode 的内存缓冲与 HDF5 落盘。"""

    def __init__(self, task, out_dir, fps, store_scan=True, store_depth=False,
                 depth_scale_mm=1, four_cameras=False, side_camera_max_dt=0.20):
        self.task = task
        self.out_dir = Path(out_dir)
        self.fps = float(fps)
        self.store_scan = bool(store_scan)
        self._depth_enabled = bool(store_depth)
        self.depth_scale_mm = depth_scale_mm
        self.four_cameras = bool(four_cameras)
        self.side_camera_max_dt = float(side_camera_max_dt)

        self.goal = None
        self.t = []
        self.rgb_jpeg = []
        self.camera_valid = []
        self.side_jpegs = {camera: [] for camera in SIDE_CAMERAS}
        self.side_valid = {camera: [] for camera in SIDE_CAMERAS}
        self.pending_sides = {}
        self.depth_png = []
        self.depth_valid = []
        self.goal_ego = []
        self.scan = []
        self.odom = []          # (t, x, y, yaw, v, w)
        self.cmd = []           # (t, v, w)
        self.cam_info = None
        self.latest_odom = None
        self.latest_scan = None
        self.latest_depth = None
        self.last_img_t = None

    def add_odom(self, t, x, y, yaw, v, w):
        self.latest_odom = (t, x, y, yaw, v, w)
        self.odom.append(self.latest_odom)

    def add_cmd(self, t, v, w):
        self.cmd.append((t, v, w))

    def add_scan(self, t, ranges):
        self.latest_scan = (t, ranges)

    def add_image(self, msg):
        t = stamp_s(msg)
        if self.last_img_t is not None and t - self.last_img_t < 1.0 / self.fps - 1e-6:
            return False
        self.last_img_t = t

        if self.goal is None or self.latest_odom is None:
            # 丢帧而不是写零标签：首帧可能早于新 recorder 收到第一条 odom
            return False

        self.t.append(t)
        self.rgb_jpeg.append(jpeg_encode(image_to_bgr(msg), 88))
        self.camera_valid.append(1)
        for camera in SIDE_CAMERAS:
            self.side_jpegs[camera].append(b"")
            self.side_valid[camera].append(0)
            pending = self.pending_sides.pop(camera, None)
            if pending is not None and abs(pending[0] - t) <= self.side_camera_max_dt:
                self.side_jpegs[camera][-1] = pending[1]
                self.side_valid[camera][-1] = 1
        _, x, y, yaw, _, _ = self.latest_odom
        dx, dy = self.goal[0] - x, self.goal[1] - y
        c, s = math.cos(-yaw), math.sin(-yaw)
        self.goal_ego.append(np.array(
            [c * dx - s * dy, s * dx + c * dy, math.hypot(dx, dy)], dtype=np.float32))

        if self.store_scan:
            if self.latest_scan is not None and abs(self.latest_scan[0] - t) < 0.3:
                self.scan.append(self.latest_scan[1].copy())
            else:
                self.scan.append(np.full(360, np.inf, dtype=np.float32))

        if self.latest_depth is not None and abs(self.latest_depth[0] - t) < 0.3:
            self.depth_png.append(self.latest_depth[1])
            self.depth_valid.append(1)
        elif self.depth_png is not None and self._depth_enabled:
            self.depth_png.append(_BLANK_PNG)
            self.depth_valid.append(0)
        return True

    def add_camera(self, camera, msg):
        if camera not in SIDE_CAMERAS:
            return False
        stamp = stamp_s(msg)
        encoded = jpeg_encode(image_to_bgr(msg), 88)
        self.pending_sides[camera] = (stamp, encoded)
        if not self.t:
            return False
        times = np.asarray(self.t, dtype=np.float64)
        index = int(np.argmin(np.abs(times - stamp)))
        if abs(float(times[index]) - stamp) > self.side_camera_max_dt:
            return False
        self.side_jpegs[camera][index] = encoded
        self.side_valid[camera][index] = 1
        return True

    def add_depth(self, msg):
        self.latest_depth = (stamp_s(msg), depth_encode(image_to_depth(msg)))

    def save(self, success, status):
        if len(self.t) < 5:
            return None

        ts = np.asarray(self.t, dtype=np.float64)
        odom = np.asarray(self.odom, dtype=np.float64) if self.odom else np.zeros((0, 6))
        cmd = np.asarray(self.cmd, dtype=np.float64) if self.cmd else np.zeros((0, 3))

        def sample(rows, cols, max_dt=None):
            if len(rows) == 0:
                return np.zeros((len(ts), cols), dtype=np.float32)
            rt = rows[:, 0]
            idx = np.searchsorted(rt, ts)
            idx = np.clip(idx, 1, len(rt) - 1)
            left = np.abs(rt[idx - 1] - ts)
            right = np.abs(rt[idx] - ts)
            pick = np.where(right < left, idx, idx - 1)
            out = rows[pick, 1:].astype(np.float32)
            if max_dt is not None:
                out[np.abs(rt[pick] - ts) > max_dt] = 0.0
            return out

        odom_at_img = sample(odom, 5, max_dt=0.2)[:, :4]   # x, y, yaw, v
        cmd_at_img = sample(cmd, 2, max_dt=0.3)            # v, w
        goal_ego = np.asarray(self.goal_ego, dtype=np.float32)

        name = re.sub(r"[^A-Za-z0-9_.-]+", "_", self.task["name"])[:48]
        stamp = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
        path = self.out_dir / f"{name}_{stamp}.h5"
        n = 1
        while path.exists():
            path = self.out_dir / f"{name}_{stamp}_{n}.h5"
            n += 1
        self.out_dir.mkdir(parents=True, exist_ok=True)

        with h5py.File(path, "w") as f:
            a = f.attrs
            apply_episode_schema(f)
            a["instruction"] = self.task.get("instruction", self.task["name"])
            a["instruction_zh"] = self.task.get("instruction_zh", "")
            a["task_name"] = self.task["name"]
            a["task_type"] = self.task.get("task_type", "navigate")
            a["target"] = self.task.get("target") or ""
            a["scene"] = self.task.get("scene", "orchard")
            a["scene_family"] = self.task.get("scene", "orchard")
            a["layout_id"] = self.task.get("layout_id", "")
            for key in ("scene_id", "base_layout_id", "lane_id", "plant_id", "parking_zone_id"):
                if key in self.task:
                    a[key] = self.task[key]
            if "agri_score" in self.task:
                a["agri_score"] = json.dumps(self.task["agri_score"], ensure_ascii=False)
            a["layout_json"] = self.task.get("layout_json", "")
            a["layout_seed"] = int(self.task.get("layout_seed", -1))
            a["lighting_id"] = self.task.get("lighting_id", "")
            a["split"] = self.task.get("split", "")
            a["trajectory_id"] = self.task.get("trajectory_id", self.task["name"])
            a["instruction_template_id"] = self.task.get("instruction_template_id", "")
            a["instruction_variant_index"] = int(self.task.get("instruction_variant_index", -1))
            a["lateral_offset"] = float(self.task.get("lateral_offset", 0.0))
            a["yaw_offset"] = float(self.task.get("yaw_offset", 0.0))
            a["path_offset"] = float(self.task.get("path_offset", 0.0))
            a["target_speed"] = float(self.task.get("target_speed", 0.0))
            a["offset_hold"] = float(self.task.get("offset_hold", 0.0))
            a["offset_blend"] = float(self.task.get("offset_blend", 0.0))
            a["success"] = int(bool(success))
            a["status"] = status
            for key in ("task_protocol", "baseline_task", "supervision_end_sim", "termination_reason"):
                if key in self.task:
                    a[key] = self.task[key]
            a["fps"] = self.fps
            a["sim_start"] = float(ts[0])
            a["sim_end"] = float(ts[-1])
            a["duration_sim"] = float(ts[-1] - ts[0])
            if self.task.get("spawn"):
                a["spawn"] = np.asarray(self.task["spawn"], dtype=np.float64)
            if self.task.get("centerline"):
                a["centerline"] = json.dumps(self.task["centerline"], ensure_ascii=False)
            if self.task.get("stop_zone"):
                a["stop_zone"] = json.dumps(self.task["stop_zone"], ensure_ascii=False)
            if self.goal is not None:
                a["goal_global"] = np.asarray(self.goal, dtype=np.float64)
            if self.cam_info is not None:
                a["camera_fx"] = float(self.cam_info[0])
                a["camera_fy"] = float(self.cam_info[1])
                a["camera_cx"] = float(self.cam_info[2])
                a["camera_cy"] = float(self.cam_info[3])
                a["camera_width"] = int(self.cam_info[4])
                a["camera_height"] = int(self.cam_info[5])

            f.create_dataset("t", data=ts)
            vlen = h5py.vlen_dtype(np.dtype("uint8"))
            d = f.create_dataset("rgb_jpeg", (len(self.rgb_jpeg),), dtype=vlen)
            for i, b in enumerate(self.rgb_jpeg):
                d[i] = b
            f.create_dataset("camera_valid", data=np.asarray(self.camera_valid, dtype=np.uint8))
            for camera in SIDE_CAMERAS:
                jpegs = self.side_jpegs[camera]
                valid = self.side_valid[camera]
                if not self.four_cameras or len(jpegs) != len(self.t):
                    jpegs = [b"" for _ in range(len(self.t))]
                    valid = [0 for _ in range(len(self.t))]
                d = f.create_dataset("camera_" + camera + "_jpeg", (len(jpegs),), dtype=vlen)
                for i, b in enumerate(jpegs):
                    # Some pinned h5py wheels segfault on empty vlen payloads.
                    # Invalid frames are excluded by the validity mask.
                    if len(b) == 0:
                        d[i] = np.zeros(1, dtype=np.uint8)
                    else:
                        d[i] = np.frombuffer(b, dtype=np.uint8)
                f.create_dataset("camera_" + camera + "_valid", data=np.asarray(valid, dtype=np.uint8))
            if self.depth_png:
                d = f.create_dataset("depth_png", (len(self.depth_png),), dtype=vlen)
                for i, b in enumerate(self.depth_png):
                    d[i] = b
                f.create_dataset("depth_valid", data=np.asarray(self.depth_valid, dtype=np.uint8))
                f.attrs["depth_scale_mm"] = self.depth_scale_mm

            cl = self.task.get("centerline") or []
            cte = np.full((len(odom_at_img),), np.nan, dtype=np.float32)
            herr = np.full((len(odom_at_img),), np.nan, dtype=np.float32)
            if cl:
                for k, row in enumerate(odom_at_img):
                    if abs(row[0]) > 1e-9 or abs(row[1]) > 1e-9:
                        _, cte[k], herr[k] = path_errors(cl, row[0], row[1], row[2])
            f.create_dataset("cte", data=cte)
            f.create_dataset("heading_err", data=herr)
            f.create_dataset("goal_ego", data=goal_ego, compression="gzip", compression_opts=4)
            f.create_dataset("odom_at_img", data=odom_at_img, compression="gzip", compression_opts=4)
            f.create_dataset("cmd_at_img", data=cmd_at_img, compression="gzip", compression_opts=4)
            f.create_dataset("odom", data=odom, compression="gzip", compression_opts=4)
            f.create_dataset("cmd", data=cmd, compression="gzip", compression_opts=4)
            f.create_dataset("cmd_valid", data=np.ones(len(self.t), dtype=np.uint8))
            f.create_dataset("odom_valid", data=np.ones(len(self.t), dtype=np.uint8))
            if self.store_scan:
                f.create_dataset("scan", data=np.asarray(self.scan, dtype=np.float32),
                                 compression="gzip", compression_opts=4)
        return str(path)


class Collector(Node):
    def __init__(self, args):
        super().__init__("episode_collector")
        self.args = args
        self.rec = None
        self.latest_odom = None
        self.cam_info = None
        self.goal = None
        self._latest_scan_ranges = None
        self.physics = PhysicsMonitor()
        self.create_subscription(String, "/agri/physics", self.physics.receive, 20)

        self.create_subscription(Image, "/camera/color/image_raw",
                                 self.on_image, qos_profile_sensor_data)
        if getattr(args, "four_cameras", False):
            for camera in SIDE_CAMERAS:
                self.create_subscription(
                    Image, "/camera/" + camera + "/color/image_raw",
                    lambda msg, name=camera: self.on_side_image(name, msg),
                    qos_profile_sensor_data)
        if args.depth:
            self.create_subscription(Image, "/camera/depth/image_rect_raw",
                                     self.on_depth, qos_profile_sensor_data)
        self.create_subscription(Odometry, "/odom", self.on_odom, 50)
        self.create_subscription(Twist, "/cmd_vel", self.on_cmd, qos_profile_sensor_data)
        self.create_subscription(LaserScan, "/scan", self.on_scan, qos_profile_sensor_data)
        self.create_subscription(CameraInfo, "/camera/color/camera_info",
                                 self.on_cam_info, 10)

        self.instruction_pub = self.create_publisher(
            String, "/task/instruction",
            QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL,
                       reliability=ReliabilityPolicy.RELIABLE))

        self.reset_cli = self.create_client(Trigger, "/reset")
        self.reset_pose_pub = self.create_publisher(Float64MultiArray, "/reset_pose", 10)
        self.pose_pub = self.create_publisher(PoseWithCovarianceStamped, "/initialpose", 10)
        self.cmd_pub = self.create_publisher(Twist, "/cmd_vel", 10)
        self.action_cli = ActionClient(self, NavigateToPose, "/navigate_to_pose")

        self.out_dir = Path(args.out)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.summary_path = self.out_dir / "summary.json"
        self.episode_start = None

    def confirm_start(self, task, lateral, yaw_offset):
        if self.episode_start is None:
            self.episode_start = EpisodeStart(self)
        self.rec = self.goal = None
        self._cmd_v = self._cmd_w = 0.0
        self.publish_cmd(Twist())
        return self.episode_start.confirm(task, offset_spawn(task["spawn"], lateral, yaw_offset),
                                          lambda: self.latest_odom)

    def record_initialization_failure(self, task, reason):
        summary = json.loads(self.summary_path.read_text()) if self.summary_path.exists() else {"episodes": []}
        summary.setdefault("initialization_failures", []).append({
            "task": task["name"], "task_protocol": task["task_protocol"], "reason": reason,
            "lateral_offset": task["lateral_offset"], "yaw_offset": task["yaw_offset"],
        })
        self.summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False))
        print(f"collect: 初始化失败 {task['name']}: {reason}", flush=True)

    # ---------- callbacks ----------
    def on_odom(self, m):
        p, q = m.pose.pose.position, m.pose.pose.orientation
        t = stamp_s(m)
        self.latest_odom = (t, p.x, p.y, yaw_from_quat(q),
                            m.twist.twist.linear.x, m.twist.twist.angular.z)
        if self.rec is not None:
            self.rec.add_odom(*self.latest_odom)

    def on_cmd(self, m):
        t = self.sim_now()
        if self.rec is not None and t is not None:
            self.rec.add_cmd(t, m.linear.x, m.angular.z)

    def on_scan(self, m):
        ranges = np.asarray(m.ranges, dtype=np.float32)
        self._latest_scan_ranges = ranges
        if self.rec is not None:
            self.rec.add_scan(stamp_s(m), ranges)

    def on_cam_info(self, m):
        self.cam_info = (m.k[0], m.k[4], m.k[2], m.k[5], m.width, m.height)
        if self.rec is not None:
            self.rec.cam_info = self.cam_info

    def on_image(self, m):
        if self.rec is not None:
            self.rec.add_image(m)

    def on_side_image(self, camera, m):
        if self.rec is not None:
            self.rec.add_camera(camera, m)

    def on_depth(self, m):
        if self.rec is not None:
            self.rec.add_depth(m)

    # ---------- helpers ----------
    def sim_now(self):
        return None if self.latest_odom is None else self.latest_odom[0]

    def publish_cmd(self, message):
        """Publish a command and turn a dead ROS context into a recoverable error."""
        try:
            self.cmd_pub.publish(message)
        except Exception as exc:  # rclpy exposes RCLError subclasses per build
            if "context is invalid" in str(exc).lower() or "publisher" in str(exc).lower():
                raise RosContextInvalid(str(exc)) from exc
            raise

    def spin_until(self, pred, timeout_sim=5.0, wall_guard=20.0):
        t0 = self.sim_now()
        w0 = time.time()
        while rclpy.ok():
            rclpy.spin_once(self, timeout_sec=0.05)
            if pred():
                return True
            if t0 is not None and self.sim_now() is not None and self.sim_now() - t0 > timeout_sim:
                return False
            if time.time() - w0 > wall_guard:
                return False
        return False

    def seed_amcl(self):
        if self.latest_odom is None:
            return False
        _, x, y, yaw, _, _ = self.latest_odom
        m = PoseWithCovarianceStamped()
        m.header.frame_id = "map"
        m.pose.pose.position.x = float(x)
        m.pose.pose.position.y = float(y)
        m.pose.pose.orientation.z = float(math.sin(yaw / 2))
        m.pose.pose.orientation.w = float(math.cos(yaw / 2))
        m.pose.covariance[0] = m.pose.covariance[7] = 0.05
        m.pose.covariance[35] = 0.02
        for _ in range(5):
            m.header.stamp = self.get_clock().now().to_msg()
            self.pose_pub.publish(m)
            self.spin_until(lambda: False, 0.2, wall_guard=8.0)
        return True

    def reset_and_seed(self, spawn, lateral=0.0, yaw_offset=0.0, strict=False):
        spawn = list(spawn) + [0.0] * (3 - len(spawn))
        if abs(lateral) > 1e-6 or abs(yaw_offset) > 1e-6:
            # 正 lateral = 车头方向左侧；用于生成偏移后自己回正的数据。
            yaw = float(spawn[2])
            spawn[0] += -math.sin(yaw) * lateral
            spawn[1] += math.cos(yaw) * lateral
            spawn[2] += yaw_offset
        if self.reset_pose_pub.get_subscription_count() > 0:
            msg = Float64MultiArray()
            msg.data = [float(spawn[0]), float(spawn[1]), float(spawn[2])]
            for _ in range(3):
                self.reset_pose_pub.publish(msg)
                self.spin_until(lambda: False, 0.1, wall_guard=3.0)
        else:
            if not self.reset_cli.wait_for_service(timeout_sec=5.0):
                print("collect: /reset 不可用（桥接在跑吗？）", flush=True)
                return False
            fut = self.reset_cli.call_async(Trigger.Request())
            if not self.spin_until(lambda: fut.done(), 5.0, wall_guard=15.0):
                return False
        arrived = self.spin_until(
            lambda: self.latest_odom is not None and
            math.hypot(self.latest_odom[1] - spawn[0], self.latest_odom[2] - spawn[1]) < (0.30 if strict else 0.60)
            and (not strict or abs(math.remainder(self.latest_odom[3] - spawn[2], math.tau)) < 0.30),
            8.0, wall_guard=20.0)
        if strict and not arrived:
            return False
        self.spin_until(lambda: False, 1.0, wall_guard=10.0)
        self.seed_amcl()
        self.spin_until(lambda: False, 1.0, wall_guard=10.0)
        return True

    def _front_min(self):
        scans = self._latest_scan_ranges
        if scans is None:
            return float("inf")
        n = len(scans)
        if n == 0:
            return float("inf")
        # /scan 的 0 索引对应 -pi；取 ±20° 的扇区
        center = n // 2
        half = max(1, n // 18)
        vals = [scans[(center + k) % n] for k in range(-half, half + 1)]
        vals = [v for v in vals if np.isfinite(v) and v > 0]
        return float(min(vals)) if vals else float("inf")

    def drive_centerline(self, task, timeout, score=None, contact_start=None):
        """Pure-pursuit expert along task.centerline; publishes /cmd_vel.

        Used when Nav2 is not available in the deployment container. The
        centerline comes from layout GT, so this is a scalable demonstration
        expert (the Nav2 baseline remains the reference in the host container).
        """
        goal = (float(task["goal"][0]), float(task["goal"][1]))
        task_type = task.get("task_type", "")
        is_stop = "stop" in task_type
        is_follow = task_type.startswith("follow")
        zone_r = float(task.get("stop_zone", {}).get("radius", 0.7))
        arrive_r = 0.36 if is_stop else 0.60
        if score:
            arrive_r = min(0.24, 0.70 * score.radius)
        pts = task.get("centerline") or [task["spawn"][:2], task["goal"][:2]]
        pts = [(float(x), float(y)) for x, y in pts]
        if len(pts) < 2:
            return False, "empty_centerline"
        if math.hypot(pts[-1][0] - goal[0], pts[-1][1] - goal[1]) > 0.25:
            pts.append(goal)
        # 停靠任务的任务 JSON 已给出「沿垄沟到目标 x，再横向进停靠区」的 L 形中心线；
        # 不要在这里改成起点到目标的直线，否则示范会斜穿垄沟、丢掉回正行为。
        seg = []
        cum = [0.0]
        for (x0, y0), (x1, y1) in zip(pts[:-1], pts[1:]):
            d = math.hypot(x1 - x0, y1 - y0)
            seg.append((x0, y0, x1, y1, max(d, 1e-6)))
            cum.append(cum[-1] + d)
        total = cum[-1]
        t0 = self.sim_now()
        w0 = time.time()
        stopped_at = None
        stop_samples = []
        self._cmd_v = 0.0
        self._cmd_w = 0.0
        alpha_f = 0.0
        wz_f = 0.0

        def target_at(s):
            s = max(0.0, min(total, s))
            for i, (x0, y0, x1, y1, d) in enumerate(seg):
                if s <= cum[i + 1] + 1e-9:
                    a = (s - cum[i]) / d
                    return x0 + a * (x1 - x0), y0 + a * (y1 - y0)
            return pts[-1]

        def nearest_s(x, y):
            best = (float("inf"), 0.0)
            for i, (x0, y0, x1, y1, d) in enumerate(seg):
                dx, dy = x1 - x0, y1 - y0
                a = max(0.0, min(1.0, ((x - x0) * dx + (y - y0) * dy) / (d * d)))
                px, py = x0 + a * dx, y0 + a * dy
                dist = math.hypot(x - px, y - py)
                if dist < best[0]:
                    best = (dist, cum[i] + a * d)
            return best[1]

        def normal_at(s):
            """路径左法线：用于把跟踪目标整体平移出中线（持续偏置）。"""
            s = max(0.0, min(total, s))
            for i, (x0, y0, x1, y1, d) in enumerate(seg):
                if s <= cum[i + 1] + 1e-9:
                    return -(y1 - y0) / d, (x1 - x0) / d
            x0, y0, x1, y1, d = seg[-1]
            return -(y1 - y0) / d, (x1 - x0) / d

        base_speed = max(0.10, float(self.args.speed))
        path_off = float(self.args.path_offset)
        hold_s = max(0.0, min(1.0, float(self.args.offset_hold))) * total
        blend_len = max(0.5, float(self.args.offset_blend))

        def offset_at(s):
            # 持续偏置后在最后几米线性收回中线，给后面帧一段回正示范
            if abs(path_off) < 1e-6:
                return 0.0
            a = max(0.0, min(1.0, (hold_s + blend_len - s) / blend_len))
            return path_off * a

        while rclpy.ok():
            rclpy.spin_once(self, timeout_sec=0.05)
            if self.latest_odom is None:
                continue
            now = self.sim_now()
            _, x, y, yaw, v, _ = self.latest_odom
            dist_goal = math.hypot(goal[0] - x, goal[1] - y)
            s = nearest_s(x, y)
            front = self._front_min()

            if score:
                contacts = self.physics.count(task["scene_id"], now)
                if contacts is not None and contacts != contact_start:
                    self.publish_cmd(Twist())
                    return False, "obstacle_contact"
                if score.update(self.latest_odom) and contacts is not None:
                    self.publish_cmd(Twist())
                    return True, "succeeded"
                if dist_goal < arrive_r or (stopped_at is not None and dist_goal <= score.radius):
                    if task.get("task_protocol") == REFINED_V2 and task.get("baseline_task") == "T2":
                        task.setdefault("supervision_end_sim", now)
                        task["termination_reason"] = "recording_boundary"
                    stopped_at = now
                    command = Twist()
                    if score.goal_yaw is not None:
                        align = math.remainder(score.goal_yaw - yaw, math.tau)
                        if abs(align) > score.heading_limit * 0.65:
                            if front < 0.30:
                                self.publish_cmd(Twist())
                                return False, f"obstacle_{front:.2f}"
                            command.angular.z = max(-0.24, min(0.24, 1.2 * align))
                    self.publish_cmd(command)
                    if now - t0 <= timeout and time.time() - w0 <= timeout * 5.0 + 60.0:
                        continue
            elif is_stop and x > goal[0] + 0.70:
                self.publish_cmd(Twist())
                return False, "overshoot"
            # follow 任务按路径进度停车，避免终点附近为对准目标点而转向
            if score is None and (dist_goal < arrive_r or (is_follow and total - s < 0.50)):
                if stopped_at is None:
                    stopped_at = now
                    stop_samples = []
                stop_samples.append((now, x, y))
                tw = Twist()
                self.publish_cmd(tw)
                if now - stopped_at >= 3.0:
                    recent = [sp for sp in stop_samples if sp[0] >= now - 1.5]
                    drift = 0.0
                    if len(recent) >= 2:
                        (ta, xa, ya), (tb, xb, yb) = recent[0], recent[-1]
                        if tb > ta:
                            drift = math.hypot(xb - xa, yb - ya) / (tb - ta)
                    ok = drift < 0.15 and dist_goal < (zone_r + 0.05)
                    return ok, ("succeeded" if ok else
                                f"goal_not_stopped_d{drift:.2f}_e{dist_goal:.2f}")
                continue
            stopped_at = None

            if front < 0.30:
                self.publish_cmd(Twist())
                return False, f"obstacle_{front:.2f}"
            if t0 is not None and now - t0 > timeout:
                self.publish_cmd(Twist())
                return False, "timeout"
            if time.time() - w0 > timeout * 5.0 + 60.0:
                self.publish_cmd(Twist())
                return False, "wall_timeout"

            # 沿（已平滑的）中心线纯跟踪；停靠任务在终点 1.2 m 内直接对准目标
            tx, ty = target_at(s + 0.9)
            off = offset_at(s + 0.9)
            if off:
                nx, ny = normal_at(s + 0.9)
                tx, ty = tx + nx * off, ty + ny * off
            alpha = math.atan2(ty - y, tx - x) - yaw
            while alpha > math.pi:
                alpha -= 2 * math.pi
            while alpha < -math.pi:
                alpha += 2 * math.pi
            ld = max(math.hypot(tx - x, ty - y), 0.30)
            speed = base_speed * max(0.60, 1.0 - abs(alpha) / 1.0)
            vcmd = float(max(0.70 * base_speed, min(1.15 * base_speed, speed)))
            # 4WS 在舵角快速正反切换时会侧滑甚至回弹：航向误差和角速度都先低通，
            # 并把角速度阻尼作用在滤波值上，避免把底盘速度噪声灌回舵角指令
            alpha_f += 0.35 * (alpha - alpha_f)
            wz_f += 0.20 * (self.latest_odom[5] - wz_f)
            w = 2.0 * vcmd * math.sin(alpha_f) / ld - 0.50 * wz_f
            # 底盘在 v≈0.3 时约 +0.045 rad/s 的左偏，直行时做前馈补偿
            w -= 0.10 * vcmd
            if abs(w) < 0.025:
                w = 0.0
            w = float(max(-0.28, min(0.28, w)))
            # 限制转向角与指令变化率，避免 4WS 舵角在大幅正反切换时激起车体抖动
            max_w = max(0.08, vcmd / 1.1)
            w = float(max(-max_w, min(max_w, w)))
            prev_v, prev_w = self._cmd_v, self._cmd_w
            vcmd = prev_v + max(-0.02, min(0.02, vcmd - prev_v))
            w = prev_w + max(-0.02, min(0.02, w - prev_w))
            self._cmd_v, self._cmd_w = vcmd, w
            tw = Twist()
            tw.linear.x = float(vcmd)
            tw.angular.z = float(w)
            self.publish_cmd(tw)

        return False, "shutdown"

    def start(self, task, goal):
        self.goal = goal
        self.rec = Episode(task, self.out_dir, self.args.fps,
                           store_scan=not self.args.no_scan,
                           store_depth=self.args.depth,
                           depth_scale_mm=1,
                           four_cameras=getattr(self.args, "four_cameras", False))
        self.rec.goal = goal
        self.rec.cam_info = self.cam_info
        if self.latest_odom is not None:
            self.rec.add_odom(*self.latest_odom)

        msg = String()
        msg.data = task.get("instruction", task["name"])
        self.instruction_pub.publish(msg)
        print(f"collect: 开始记录 {task['name']} | {msg.data}", flush=True)

    def stop(self, success, status):
        rec, self.rec = self.rec, None
        self.goal = None
        if rec is None:
            return None
        path = rec.save(success, status)
        if path is None:
            print("collect: 帧数不足，丢弃本条", flush=True)
            return None
        entry = {
            "task": rec.task["name"],
            "instruction": rec.task.get("instruction", ""),
            "task_type": rec.task.get("task_type", "navigate"),
            "path": path,
            "frames": len(rec.t),
            "duration_sim": float(rec.t[-1] - rec.t[0]),
            "success": bool(success),
            "status": status,
            "layout_id": rec.task.get("layout_id", ""),
            "lighting_id": rec.task.get("lighting_id", ""),
            "split": rec.task.get("split", ""),
            "trajectory_id": rec.task.get("trajectory_id", ""),
            **rec.task.get("agri_score", {}),
        }
        if self.summary_path.exists():
            summary = json.loads(self.summary_path.read_text())
        else:
            summary = {"episodes": []}
        summary["episodes"].append(entry)
        self.summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False))
        print(f"collect: 保存 {path} ({entry['frames']} 帧, "
              f"{entry['duration_sim']:.1f} 仿真秒, {status})", flush=True)
        return path


def load_tasks(path):
    cfg = json.loads(Path(path).read_text())
    generated = agri_tasks(path, cfg)
    if generated is not None:
        return generated
    tasks = []
    for raw in cfg.get("tasks", []):
        task = dict(raw)
        if "goal" in task:
            goal = [float(v) for v in task["goal"]]
        else:
            goal = [float(task["x"]), float(task["y"]), float(task.get("yaw", 0.0))]
        task["goal"] = goal
        task.setdefault("name", f"task_{len(tasks)}")
        task.setdefault("instruction", task["name"])
        task.setdefault("instruction_zh", task["instruction"])
        task.setdefault("task_type", "navigate")
        task.setdefault("timeout_sim", float(cfg.get("timeout_sim", 120.0)))
        task.setdefault("spawn", list(cfg.get("spawn", [0.5, 0.5])))
        tasks.append(task)
    return tasks


def self_test(out):
    out = Path(out)
    task = {"name": "self_test", "instruction": "stop beside the tree trunk",
            "task_type": "approach_tree", "target": "tree_1"}
    rec = Episode(task, out, fps=5.0)
    rec.goal = (2.0, 1.2)
    rng = np.random.default_rng(0)
    for i in range(60):
        t = i * 0.2
        rec.t.append(t)
        rec.rgb_jpeg.append(jpeg_encode(
            rng.integers(0, 255, (360, 640, 3), dtype=np.uint8), 88))
        rec.goal_ego.append(np.array([2.0 - 0.1 * i, 1.2, 1.0], dtype=np.float32))
        rec.odom.append((t, 0.1 * i, 0.0, 0.0, 0.4, 0.1))
        rec.cmd.append((t, 0.4, 0.1))
        rec.scan.append(np.full(360, 3.0, dtype=np.float32))
    rec.cam_info = (549.75, 549.75, 320.0, 180.0, 640, 360)
    path = rec.save(True, "succeeded")
    with h5py.File(path, "r") as f:
        print("self-test:", path)
        print(" attrs:", dict(f.attrs))
        for k in ("t", "goal_ego", "odom_at_img", "cmd_at_img", "odom", "cmd", "scan"):
            print(f" {k}: {f[k].shape}")
        print(" rgb_jpeg[0]:", f["rgb_jpeg"][0].shape)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", default="configs/tasks/orchard_approach.json")
    ap.add_argument("--task-name", action="append", help="按给定顺序采集任务，可重复指定")
    ap.add_argument("--out", default="data/episodes/orchard")
    ap.add_argument("--fps", type=float, default=5.0, help="图像采样率（仿真时间）")
    ap.add_argument("--max-episodes", type=int, default=0, help="0=全部")
    ap.add_argument("--repeat", type=int, default=1, help="任务列表重复次数（增加数据量）")
    ap.add_argument("--variant-indices", default="",
                    help="指令同义改写索引，如 0,1（留空=轮换全部）；SimLingo 留出测试用 --variant-indices 2")
    ap.add_argument("--lateral-offset", type=float, default=0.0,
                    help="出生点横向偏移（米，正=车头左侧），用于采集偏移回正示范")
    ap.add_argument("--yaw-offset", type=float, default=0.0,
                    help="出生点朝向偏移（弧度）")
    ap.add_argument("--speed", type=float, default=0.4,
                    help="专家巡航速度（m/s），转弯按航向误差降到 0.7 倍")
    ap.add_argument("--path-offset", type=float, default=0.0,
                    help="持续跟踪偏置（米，正=左）：让车沿中线旁 offset 行驶，"
                         "最后 --offset-blend 米线性收回，出生点默认同步偏移")
    ap.add_argument("--offset-hold", type=float, default=0.6,
                    help="偏置保持到的路径比例（0–1），之后开始收回中线")
    ap.add_argument("--offset-blend", type=float, default=4.0,
                    help="回正过渡长度（米）")
    ap.add_argument("--continuous", action="store_true",
                    help="任务之间不回出生点（从上一终点继续，起始位姿更多样）")
    ap.add_argument("--goal-jitter", type=float, default=0.0,
                    help="每个任务目标点随机偏移幅度（米），增加示范多样性")
    ap.add_argument("--depth", action="store_true", help="同时记录 16-bit PNG 深度")
    ap.add_argument("--four-cameras", action="store_true",
                    help="同时订阅前视以及左/右/后三个 RGB 相机并写入 Episode")
    ap.add_argument("--no-scan", action="store_true")
    ap.add_argument("--timeout", type=float, default=0.0,
                    help="覆盖任务超时（仿真秒），0=用任务文件")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--split", default="", help="只跑指定 split（train/val/unseen_layout）")
    ap.add_argument("--task-type", default="", help="只跑指定任务类型，如 follow_furrow（逗号分隔可多选）")
    ap.add_argument("--layout", default="", help="只跑指定 layout_id")
    ap.add_argument("--lighting", default="",
                    help="覆盖任务里的 lighting_id（仅元数据；实际光照用桥接 --lighting）")
    ap.add_argument("--expert", choices=["nav2", "centerline"], default="nav2",
                    help="示范专家：nav2=宿主机 Nav2 action；centerline=任务中心线纯跟踪")
    args = ap.parse_args()
    variant_pool = [int(v) for v in args.variant_indices.split(",") if v.strip()] \
        if args.variant_indices.strip() else None

    if args.self_test:
        self_test(args.out)
        return 0

    tasks = load_tasks(args.tasks)
    if args.task_name:
        by_name = {task["name"]: task for task in tasks}
        unknown = set(args.task_name) - by_name.keys()
        if unknown:
            ap.error(f"未知任务 {sorted(unknown)}")
        tasks = [by_name[name] for name in args.task_name]
    if any(task.get("scene_id") for task in tasks) and (
            args.expert != "centerline" or args.goal_jitter or args.lighting or args.continuous):
        ap.error("AgriGen 任务需要 --expert centerline、逐任务重置和场景固有光照与目标")
    if args.split:
        tasks = [t for t in tasks if t.get("split", "") == args.split]
    if args.layout:
        tasks = [t for t in tasks if t.get("layout_id", "") == args.layout]
    if args.task_type.strip():
        wanted = {x.strip() for x in args.task_type.split(",") if x.strip()}
        tasks = [t for t in tasks if t.get("task_type", "") in wanted]
    if args.lighting:
        for t in tasks:
            t["lighting_id"] = args.lighting
    if not tasks:
        raise SystemExit("no tasks after filtering")
    tasks = [dict(t) for _ in range(max(1, args.repeat)) for t in tasks]
    rng = np.random.default_rng(0)
    if args.goal_jitter > 0:
        for task in tasks:
            task["goal"] = [task["goal"][0] + float(rng.uniform(-args.goal_jitter, args.goal_jitter)),
                            task["goal"][1] + float(rng.uniform(-args.goal_jitter, args.goal_jitter)),
                            task["goal"][2]]
    rclpy.init()
    node = Collector(args)
    print(f"collect: {len(tasks)} 个任务 -> {args.out}", flush=True)

    if not node.spin_until(lambda: node.latest_odom is not None, 10.0, wall_guard=30.0):
        print("collect: 没有 /odom（桥接在跑吗？）", flush=True)
        for task in tasks:
            if task.get("task_protocol") == REFINED_V2:
                node.record_initialization_failure(dict(task, lateral_offset=args.lateral_offset,
                                                        yaw_offset=args.yaw_offset), "no_initial_odom")
        node.destroy_node()
        rclpy.shutdown()
        return 2
    if args.expert == "nav2":
        if not node.action_cli.wait_for_server(timeout_sec=15.0):
            print("collect: /navigate_to_pose 不可用（宿主机 Nav2 没起？）", flush=True)
            print("collect: 可改用 --expert centerline 沿任务中心线采集", flush=True)
            node.destroy_node()
            rclpy.shutdown()
            return 1

    saved = 0
    base_tasks = max(1, len(tasks) // max(1, args.repeat))
    for task_i, task in enumerate(tasks):
        if args.max_episodes and saved >= args.max_episodes:
            break
        variants = (task.get("instruction_variants_en")
                    or task.get("instructions") or [])
        if variants:
            task = dict(task)
            pool = variant_pool or list(range(len(variants)))
            vi = pool[(task_i // base_tasks) % len(pool)]
            vi = min(vi, len(variants) - 1)
            task["instruction"] = variants[vi]
            task["instruction_variant_index"] = vi
            zh = (task.get("instruction_variants_zh")
                  or task.get("instructions_zh") or [])
            if zh and vi < len(zh):
                task["instruction_zh"] = zh[vi]
        task = dict(task)
        spawn_lat = (float(args.lateral_offset) if abs(args.lateral_offset) > 1e-6
                     else float(args.path_offset))
        task["lateral_offset"] = spawn_lat
        task["yaw_offset"] = float(args.yaw_offset)
        task["path_offset"] = float(args.path_offset)
        task["target_speed"] = float(args.speed)
        task["offset_hold"] = float(args.offset_hold)
        task["offset_blend"] = float(args.offset_blend)
        timeout = args.timeout or task["timeout_sim"]
        print(f"\ncollect: ==== {task['name']} -> {task['goal']} "
              f"(timeout {timeout:.0f} 仿真秒) ====", flush=True)
        versioned = task.get("task_protocol") == REFINED_V2
        if versioned:
            reason = node.confirm_start(task, spawn_lat, args.yaw_offset)
            if reason:
                node.record_initialization_failure(task, reason)
                continue
        elif task_i == 0 or not args.continuous:
            if not node.reset_and_seed(task["spawn"], spawn_lat, args.yaw_offset,
                                       strict=bool(task.get("scene_id"))):
                print("collect: reset 失败，跳过", flush=True)
                continue
        else:
            node.spin_until(lambda: False, 1.0, wall_guard=10.0)

        score = TaskScore(task) if task.get("scene_id") else None
        contact_start = None
        if score:
            ready = node.spin_until(lambda: node.physics.count(task["scene_id"], node.sim_now()) is not None,
                                    2.0, wall_guard=5.0)
            if not ready:
                if versioned:
                    node.record_initialization_failure(task, "physics_scene_mismatch")
                    continue
                raise SystemExit(f"collect: /agri/physics 缺失或仿真场景与任务不匹配 {task['scene_id']}")
            contact_start = node.physics.count(task["scene_id"], node.sim_now())
        node.start(task, task["goal"][:2])
        node.spin_until(lambda: node.rec is not None and len(node.rec.t) >= 3,
                        3.0, wall_guard=15.0)

        if args.expert == "centerline":
            try:
                success, status_name = node.drive_centerline(task, timeout, score, contact_start)
            except RosContextInvalid as exc:
                # The bridge can disappear between two episodes. Save the partial
                # observation before exiting so the outer runner can restart one
                # episode without losing the diagnostic record.
                print(f"collect: ROS 上下文失效，保存失败片段: {exc}", flush=True)
                success, status_name = False, "ros_context_invalid"
                node.stop(False, status_name)
                node.destroy_node()
                try:
                    rclpy.shutdown()
                except Exception:
                    pass
                return 3
            node.spin_until(lambda: False, 1.0, wall_guard=10.0)
            if score:
                end_count = node.physics.count(task["scene_id"], node.sim_now())
                contact = None if end_count is None else end_count != contact_start
                if contact is not False:
                    success = False
                    status_name = "contact_stream_missing" if contact is None else "obstacle_contact"
                cte = [abs(path_errors(task["centerline"], *row[1:4])[1]) for row in node.rec.odom]
                ranges = np.asarray(node.rec.scan)
                valid_ranges = ranges[np.isfinite(ranges) & (ranges > 0)]
                task["agri_score"] = {"scene_id": task["scene_id"], "base_layout_id": task["base_layout_id"],
                                      "plant_id": task.get("plant_id"),
                                      "parking_zone_id": task.get("parking_zone_id"),
                                      "stopped_plant_id": score.stopped_plant_id,
                                      "wrong_object": (score.stopped_plant_id is not None
                                                       and score.stopped_plant_id != task.get("plant_id")),
                                      "obstacle_contact": contact, "final_dist": score.error,
                                      "min_lidar_m": float(valid_ranges.min()) if valid_ranges.size else None,
                                      "cte_mean_abs": sum(cte) / len(cte) if cte else None}
            path = node.stop(success, status_name)
            if path is not None:
                saved += 1
            if not success and not versioned:
                node.reset_and_seed(task["spawn"], spawn_lat, args.yaw_offset)
            continue

        goal = NavigateToPose.Goal()
        goal.pose = PoseStamped()
        goal.pose.header.frame_id = "map"
        now_s = node.sim_now() or 0.0
        goal.pose.header.stamp.sec = int(now_s)
        goal.pose.header.stamp.nanosec = int((now_s - int(now_s)) * 1e9)
        goal.pose.pose.position.x = float(task["goal"][0])
        goal.pose.pose.position.y = float(task["goal"][1])
        goal.pose.pose.orientation.z = float(math.sin(task["goal"][2] / 2))
        goal.pose.pose.orientation.w = float(math.cos(task["goal"][2] / 2))

        send_fut = node.action_cli.send_goal_async(goal)
        if not node.spin_until(lambda: send_fut.done(), 5.0, wall_guard=15.0):
            node.stop(False, "send_timeout")
            continue
        gh = send_fut.result()
        if not gh.accepted:
            print("collect: 目标被拒绝", flush=True)
            node.stop(False, "rejected")
            continue

        t0 = node.sim_now()
        w0 = time.time()
        res_fut = gh.get_result_async()
        timed_out = False
        while rclpy.ok() and not res_fut.done():
            rclpy.spin_once(node, timeout_sec=0.1)
            if node.sim_now() is not None and t0 is not None and node.sim_now() - t0 > timeout:
                gh.cancel_goal_async()
                timed_out = True
                break
            if time.time() - w0 > timeout * 5.0 + 60.0:
                gh.cancel_goal_async()
                timed_out = True
                break
        if timed_out:
            node.spin_until(lambda: False, 1.0, wall_guard=10.0)
            node.stop(False, "timeout")
            node.reset_and_seed(task["spawn"], args.lateral_offset, args.yaw_offset)
            continue
        status = res_fut.result().status
        success = status == GoalStatus.STATUS_SUCCEEDED
        node.spin_until(lambda: False, 1.0, wall_guard=10.0)
        path = node.stop(success, STATUS_NAMES.get(status, f"status_{status}"))
        if path is not None:
            saved += 1
        if not success:
            node.reset_and_seed(task["spawn"], args.lateral_offset, args.yaw_offset)

    print(f"\ncollect: 完成，保存 {saved} 条 episode -> {node.out_dir}", flush=True)
    node.destroy_node()
    rclpy.shutdown()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
