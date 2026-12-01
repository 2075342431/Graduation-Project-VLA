"""Capture paired RGB and lidar observations at stationary field poses."""

import argparse
import json
import math
import time
from collections import deque
from pathlib import Path

import numpy as np
import rclpy
from nav_msgs.msg import Odometry
from PIL import Image as PNG
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import CameraInfo, Image, LaserScan
from std_msgs.msg import Float64MultiArray


def stamp(msg):
    return msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9


def pose(msg):
    p, q = msg.pose.pose.position, msg.pose.pose.orientation
    yaw = math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y**2 + q.z**2))
    return p.x, p.y, yaw


class Capture(Node):
    def __init__(self):
        super().__init__("field_diagnostics")
        self.odom = None
        self.rgb = deque(maxlen=12)
        self.scan = None
        self.camera_info = None
        self.create_subscription(Odometry, "/odom", self.on_odom, 10)
        self.create_subscription(Image, "/camera/color/image_raw", self.on_rgb,
                                 qos_profile_sensor_data)
        self.create_subscription(LaserScan, "/scan", self.on_scan, qos_profile_sensor_data)
        self.create_subscription(CameraInfo, "/camera/color/camera_info", self.on_camera_info, 10)
        self.reset = self.create_publisher(Float64MultiArray, "/reset_pose", 10)

    def on_odom(self, msg):
        self.odom = msg

    def on_scan(self, msg):
        self.scan = msg

    def on_rgb(self, msg):
        self.rgb.append(msg)

    def on_camera_info(self, msg):
        self.camera_info = msg

    def wait_for(self, predicate, timeout=30):
        end = time.monotonic() + timeout
        while rclpy.ok() and time.monotonic() < end:
            rclpy.spin_once(self, timeout_sec=0.1)
            if predicate():
                return
        raise RuntimeError("等待 ROS 数据或目标位姿超时")

    def place(self, target):
        if self.count_publishers("/cmd_vel"):
            raise RuntimeError("检测到 /cmd_vel 发布者，请停止控车节点后采样")
        previous = stamp(self.odom)
        self.reset.publish(Float64MultiArray(data=[float(v) for v in target]))
        settled_since = None

        def settled():
            nonlocal settled_since
            odom = self.odom
            x, y, yaw = pose(odom)
            velocity = odom.twist.twist
            t = stamp(odom)
            ready = (t > previous and math.hypot(x - target[0], y - target[1]) < 0.025
                     and abs(math.remainder(yaw - target[2], math.tau)) < 0.035
                     and math.hypot(velocity.linear.x, velocity.linear.y) < 0.05
                     and abs(velocity.angular.z) < 0.08)
            if not ready:
                settled_since = None
                return False
            if settled_since is None:
                settled_since = t
            return t - settled_since >= 0.35

        try:
            self.wait_for(settled)
        except RuntimeError as exc:
            raise RuntimeError(f"目标 {target} 未稳定，末次里程计 {pose(self.odom)}") from exc
        return stamp(self.odom)

    def capture(self, after):
        def paired():
            return (self.scan is not None and stamp(self.scan) > after
                    and any(stamp(img) > after and abs(stamp(img) - stamp(self.scan)) < 0.035
                            for img in self.rgb)
                    and abs(stamp(self.odom) - stamp(self.scan)) < 0.08)

        self.wait_for(paired)
        scan = self.scan
        rgb = min((img for img in self.rgb if stamp(img) > after),
                  key=lambda img: abs(stamp(img) - stamp(scan)))
        return rgb, scan, self.odom


def write_sample(path, center, target, messages):
    rgb, scan, odom = messages
    actual = pose(odom)
    if (math.dist(actual[:2], target[:2]) >= 0.025
            or abs(math.remainder(actual[2] - target[2], math.tau)) >= 0.035):
        raise RuntimeError(f"采样时位姿偏离请求目标：{actual}")
    if rgb.encoding != "rgb8":
        raise ValueError(f"未知 RGB 编码 {rgb.encoding}")
    pixels = np.frombuffer(rgb.data, dtype=np.uint8).reshape(rgb.height, rgb.step)
    pixels = pixels[:, :rgb.width * 3].reshape(rgb.height, rgb.width, 3)
    ranges = np.asarray(scan.ranges, dtype=np.float32)
    if not np.any(np.isfinite(ranges) & (ranges >= scan.range_min) & (ranges <= scan.range_max)):
        raise RuntimeError("扫描没有有效量程")
    path.mkdir()
    PNG.fromarray(pixels).save(path / "rgb.png")
    np.save(path / "scan.npy", ranges)
    position = odom.pose.pose.position
    orientation = odom.pose.pose.orientation
    (path / "pose.json").write_text(json.dumps({
        "requested_xy_yaw": target, "actual_xy_yaw": actual, "z": position.z,
        "quaternion_xyzw": [orientation.x, orientation.y, orientation.z, orientation.w],
        "stamp_s": {"rgb": stamp(rgb), "scan": stamp(scan), "odom": stamp(odom)},
        "scan": {key: getattr(scan, key) for key in
                 ("angle_min", "angle_increment", "range_min", "range_max")},
    }, indent=2))
    (path / "ground_truth.json").write_text(json.dumps({
        "cte_m": actual[1] - center[1],
        "heading_error_rad": math.remainder(actual[2], math.tau),
    }, indent=2))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--layout", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--joint", action="store_true", help="横移与航向各三档")
    parser.add_argument("--furrows", type=int, nargs="+", default=[0])
    parser.add_argument("--resume", action="store_true", help="仅补采缺失样本")
    args = parser.parse_args()
    scene = json.loads(args.layout.read_text())
    ridge = scene["ridges"][0]
    start, end = ridge["x0"], ridge["x1"]
    positions = {"entry": start + 0.5, "middle": (start + end) / 2, "headland": end - 0.5}
    offsets = {"center": (0, 0), "left": (0.20, 0), "right": (-0.20, 0),
               "yaw_left": (0, 0.12), "yaw_right": (0, -0.12)}
    if args.joint:
        offsets = {f"cte_{dy:+.2f}_yaw_{yaw:+.2f}": (dy, yaw)
                   for dy in (-0.20, 0, 0.20) for yaw in (-0.12, 0, 0.12)}
    rclpy.init()
    node = Capture()
    try:
        node.wait_for(lambda: node.odom is not None and node.scan is not None and node.rgb
                      and node.camera_info is not None
                      and node.reset.get_subscription_count() == 1, timeout=120)
        if any(node.count_publishers(topic) != 1 for topic in
               ("/odom", "/scan", "/camera/color/image_raw")):
            raise RuntimeError("请在仅有一个 Isaac 桥接的 ROS 域采样")
        original = pose(node.odom)
        camera = node.camera_info
        camera_info = {
            "frame_id": camera.header.frame_id, "width": camera.width, "height": camera.height,
            "distortion_model": camera.distortion_model, "k": list(camera.k), "d": list(camera.d),
            "r": list(camera.r), "p": list(camera.p),
        }
        scene_path = args.out / "scene_config.json"
        camera_path = args.out / "camera_info.json"
        if args.resume:
            if (json.loads(scene_path.read_text()) != scene
                    or json.loads(camera_path.read_text()) != camera_info):
                raise RuntimeError("场景或相机参数与已有样本不一致")
        else:
            args.out.mkdir(parents=True)
            scene_path.write_text(args.layout.read_text())
            camera_path.write_text(json.dumps(camera_info, indent=2))
        failures = []
        try:
            for index in args.furrows:
                furrow = scene["furrows"][index]
                for station, x in positions.items():
                    center = (x, furrow["y"], 0)
                    for condition, (dy, yaw) in offsets.items():
                        target = (x, center[1] + dy, yaw)
                        name = f"{station}_{condition}"
                        if args.joint or args.furrows != [0]:
                            name = f"f{index}_{name}"
                        sample_path = args.out / name
                        if args.resume and sample_path.exists():
                            if not all((sample_path / f).is_file() for f in
                                       ("rgb.png", "scan.npy", "pose.json", "ground_truth.json")):
                                raise RuntimeError(f"已有样本不完整，请保留后另行检查 {sample_path}")
                            continue
                        try:
                            messages = node.capture(node.place(target))
                            write_sample(sample_path, center, target, messages)
                        except RuntimeError as exc:
                            failures.append({"sample": name, "target": target, "error": str(exc)})
                            if "cmd_vel" in str(exc):
                                raise
                            print(f"{scene['layout_id']}: {name} 失败 {exc}", flush=True)
                            continue
                        print(f"{scene['layout_id']}: {name}", flush=True)
        finally:
            name = f"failures_retry_{time.time_ns()}.json" if args.resume else "failures.json"
            (args.out / name).write_text(json.dumps(failures, indent=2, ensure_ascii=False))
            try:
                node.place(original)
            except RuntimeError as exc:
                print(f"恢复初始位姿失败 {exc}", flush=True)
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
