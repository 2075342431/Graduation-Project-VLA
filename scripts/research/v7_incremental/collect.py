"""Capture isolated, synchronized RGB, 2D/3D lidar and audited control episodes."""

import argparse
from collections import deque
import json
import math
from pathlib import Path
import sys

import h5py
import numpy as np
from sensor_msgs.msg import CameraInfo, LaserScan, PointCloud2

ROOT = Path(__file__).resolve().parents[3]
SPEC = ROOT / "configs/tasks/research/v7_a_incremental_memory_v1.json"
sys.path.insert(0, str(ROOT / "scripts/research/v7_retrieval"))
from capture import Recorder, Twist, image_to_bgr, jpeg_encode, rclpy, qos_profile_sensor_data, stamp_s

CLOUD_LAYOUT = np.dtype({
    "names": ["x", "y", "z", "ring"], "formats": ["<f4", "<f4", "<f4", "<u2"],
    "offsets": [0, 4, 8, 12], "itemsize": 16,
})


class SurveyRecorder(Recorder):
    def __init__(self, scene):
        super().__init__(scene)
        self.scans, self.clouds = deque(maxlen=5), deque(maxlen=5)
        self.scan_config = self.cloud_frame = self.camera_k = None
        self.actions, self.motion = [], []
        self.create_subscription(LaserScan, "/scan", self.on_scan, qos_profile_sensor_data)
        self.create_subscription(PointCloud2, "/lidar/points", self.on_cloud, qos_profile_sensor_data)
        self.create_subscription(CameraInfo, "/camera/color/camera_info", self.on_camera_info, qos_profile_sensor_data)

    def on_scan(self, message):
        self.scan_config = message.angle_min, message.angle_increment, message.range_min, message.range_max
        ranges = np.asarray(message.ranges, dtype=np.float32)
        angles = message.angle_min + np.arange(len(ranges)) * message.angle_increment
        sector = (np.abs(angles) < math.radians(14)) & np.isfinite(ranges) & (ranges > 0)
        front = float(ranges[sector].min()) if sector.any() else float("inf")
        self.scans.append((stamp_s(message), ranges, front))

    def on_cloud(self, message):
        expected = [("x", 0), ("y", 4), ("z", 8), ("ring", 12)]
        if (message.point_step != CLOUD_LAYOUT.itemsize or message.is_bigendian
                or [(field.name, field.offset) for field in message.fields] != expected):
            raise RuntimeError("三维点云字段与 V7 模拟雷达约定不一致")
        self.cloud_frame = message.header.frame_id
        points = np.frombuffer(message.data, dtype=CLOUD_LAYOUT).copy()
        self.clouds.append((stamp_s(message), points))

    def on_camera_info(self, message):
        self.camera_k = list(message.k)

    def receive_odom(self, message):
        super().receive_odom(message)
        if self.buffer is not None:
            self.motion.append(self.odom)

    def receive_image(self, message):
        if self.buffer is None or self.odom is None or not self.scans or not self.clouds:
            return
        stamp = stamp_s(message)
        scan_time, ranges, _ = min(self.scans, key=lambda item: abs(item[0] - stamp))
        cloud_time, points = min(self.clouds, key=lambda item: abs(item[0] - stamp))
        if (abs(stamp - self.odom[0]) <= 0.13 and abs(stamp - scan_time) <= 0.13
                and abs(stamp - cloud_time) <= 0.20 and len(points)):
            self.buffer.append((stamp, *self.odom[1:4], jpeg_encode(image_to_bgr(message), 86),
                                scan_time, ranges, cloud_time, points))

    def drive(self, clip):
        reason = self.confirm.confirm({"scene_id": self.scene}, clip["spawn"], lambda: self.odom)
        if reason:
            return [], {"status": reason}
        if not self.spin_until(
            lambda: self.physics is not None and self.scans and self.clouds
                    and abs(self.physics[0] - self.odom[0]) <= 0.20
                    and abs(self.scans[-1][0] - self.odom[0]) <= 0.20,
            2.0, wall_guard=12,
        ):
            return [], {"status": "telemetry_missing"}

        before = self.physics[1]
        start = self.odom[0]
        self.buffer, self.actions, self.motion = [], [], []
        x0, y0, yaw = clip["spawn"]
        c, s = math.cos(yaw), math.sin(yaw)
        goal, speed = clip["distance_m"], clip["speed_mps"]
        last_send = float("-inf")
        reason, advance, max_lateral = "timeout", 0.0, 0.0

        def finished():
            nonlocal last_send, reason, advance, max_lateral
            t, x, y, theta, *_ = self.odom
            dx, dy = x - x0, y - y0
            advance = c * dx + s * dy
            lateral = -s * dx + c * dy
            max_lateral = max(max_lateral, abs(lateral))
            heading = math.remainder(yaw - theta, math.tau)
            if self.physics[1] != before:
                reason = "obstacle_contact"
            elif t - self.physics[0] > 0.38 or t - self.scans[-1][0] > 0.38:
                reason = "telemetry_stale"
            elif max_lateral > 0.36:
                reason = "outside_corridor"
            elif self.scans[-1][2] < 0.64:
                reason = "front_clearance"
            elif advance >= goal:
                reason = "succeeded"
            else:
                if t - last_send >= 0.08:
                    cmd = Twist()
                    cmd.linear.x = speed
                    cmd.angular.z = float(np.clip(2.2 * heading - 1.5 * lateral, -0.40, 0.40))
                    self.command.publish(cmd)
                    self.actions.append((t, cmd.linear.x, cmd.angular.z))
                    last_send = t
                return False
            return True

        expected = goal / speed
        try:
            self.spin_until(finished, expected + 3.5, wall_guard=4 * expected + 25)
        finally:
            self.command.publish(Twist())
            self.actions.append((self.odom[0], 0.0, 0.0))
            self.spin_until(lambda: False, 0.55, wall_guard=6)
        contact_count = self.physics[1] - before
        if contact_count:
            reason = "obstacle_contact"
        frames, self.buffer = self.buffer, None
        if len(frames) < 3 and reason == "succeeded":
            reason = "too_few_frames"
        return frames, {
            "status": reason, "frames": len(frames), "start_time_s": start, "elapsed_sim_s": self.odom[0] - start,
            "advance_m": advance, "max_cross_track_m": max_lateral, "obstacle_contacts": contact_count,
        }


def save_episode(target, frames, record, node):
    temp = target.with_suffix(".partial")
    with h5py.File(temp, "x") as archive:
        archive.attrs["scene_id"] = node.scene
        archive.attrs["record_json"] = json.dumps(record, ensure_ascii=False)
        archive.attrs["pose_frame"] = "sim-world planar odometry"
        archive.attrs["action_source"] = "scripted_pose_feedback"
        archive.attrs["scan_angle_min_inc_range_min_max"] = node.scan_config
        if node.camera_k is not None:
            archive.attrs["camera_intrinsics_3x3"] = node.camera_k
        archive.create_dataset("time_s", data=[frame[0] for frame in frames])
        archive.create_dataset("xy_yaw", data=[frame[1:4] for frame in frames])
        archive.create_dataset("scan_time_s", data=[frame[5] for frame in frames])
        archive.create_dataset("scan_m", data=np.asarray([frame[6] for frame in frames]), compression="gzip")
        archive.create_dataset("odom", data=node.motion)
        archive.create_dataset("cmd", data=node.actions)
        rgb = archive.create_dataset("rgb_jpeg", (len(frames),), dtype=h5py.vlen_dtype(np.dtype("uint8")))
        for i, frame in enumerate(frames):
            rgb[i] = frame[4]
        cloud = archive.create_group("lidar_3d")
        cloud.attrs["sensor_frame"] = node.cloud_frame
        cloud.create_dataset("time_s", data=[frame[7] for frame in frames])
        cloud.create_dataset("offsets", data=np.r_[0, np.cumsum([len(frame[8]) for frame in frames])])
        cloud.create_dataset("points_xyz_ring", data=np.concatenate([frame[8] for frame in frames]), compression="gzip")
    temp.replace(target)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=SPEC)
    parser.add_argument("--clip", action="append")
    args = parser.parse_args()
    config = json.loads(args.config.read_text(encoding="utf-8"))
    scene = json.loads((ROOT / config["scene_dir"] / "metadata.json").read_text())["scene_id"]
    if config["scene_id"] != scene:
        raise ValueError("采集配置的场景 ID 不一致")
    planned = [item for item in config["clips"] if args.clip is None or item["id"] in args.clip]
    if args.clip is not None and len(planned) != len(set(args.clip)):
        raise ValueError("采集回合不存在")
    episodes = args.out / "episodes"
    episodes.mkdir(exist_ok=True, parents=True)
    manifest = args.out / "capture.jsonl"
    rclpy.init()
    node = SurveyRecorder(scene)
    try:
        if not node.spin_until(lambda: node.odom is not None, 6, wall_guard=35):
            raise RuntimeError("未收到桥接里程计")
        with manifest.open("a", encoding="utf-8", buffering=1) as log:
            for clip in planned:
                path = episodes / (clip["id"] + ".h5")
                if path.exists():
                    with h5py.File(path) as prior:
                        previous = json.loads(prior.attrs["record_json"])
                    if all(previous[key] == value for key, value in clip.items()) and previous["status"] == "succeeded":
                        continue
                    raise FileExistsError(path)
                frames, stats = node.drive(clip)
                record = {**clip, **stats}
                if frames:
                    if stats["status"] != "succeeded":
                        failed_dir = args.out / "failed"
                        failed_dir.mkdir(exist_ok=True)
                        path = failed_dir / f'{clip["id"]}_{stats["start_time_s"]:.3f}.h5'
                    save_episode(path, frames, record, node)
                line = json.dumps(record, ensure_ascii=False)
                log.write(line + "\n")
                print(line, flush=True)
    finally:
        node.command.publish(Twist())
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
