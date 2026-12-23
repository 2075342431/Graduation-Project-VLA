"""在 Isaac ROS 域复位同一条 C 通道，按相机帧闭环执行两套权重。"""
import base64
import json
import math
import socket
import sys
import time
from argparse import Namespace
from pathlib import Path

import cv2
import numpy as np
import rclpy
from collect_episodes import Collector, TaskScore, Twist, image_to_bgr, load_tasks, stamp_s


def request(work, payload):
    with socket.socket(socket.AF_UNIX) as client:
        client.settimeout(8)
        client.connect(str(work / "infer.sock"))
        client.sendall(json.dumps(payload).encode() + b"\n")
        if not payload.get("shutdown"):
            return json.loads(client.makefile("rb").readline())


class Driver(Collector):
    image = None
    scan_time = -1

    def on_image(self, msg):
        self.image = msg

    def on_scan(self, msg):
        super().on_scan(msg)
        self.scan_time = stamp_s(msg)

    def run(self, task, group, work):
        if not self.reset_and_seed(task["spawn"], strict=True):
            raise RuntimeError("spawn mismatch")
        scene = task["scene_id"]
        start = self.sim_now()
        if not self.spin_until(lambda: self.image is not None and stamp_s(self.image) >= start
                               and self.physics.count(scene, self.sim_now()) is not None
                               and self.scan_time >= start):
            raise RuntimeError("missing sensors")
        score = TaskScore(task)
        start = self.sim_now()
        deadline = time.monotonic() + 650
        initial = self.physics.count(scene, start)
        last_frame = last_cmd = -100
        command = Twist()
        frames = []
        reason = None
        trace = []
        folder = work / group
        folder.mkdir()
        while rclpy.ok() and time.monotonic() < deadline:
            now, x, y, yaw, speed, omega = self.latest_odom
            elapsed = now - start
            contacts = self.physics.count(scene, now)
            front = self._front_min()
            stamp = stamp_s(self.image)
            if contacts is None or now - self.scan_time > 0.4 or now - stamp > 0.85:
                reason = "sensor_stale"
            elif contacts > initial:
                reason = "contact"
            elif not math.isfinite(front) or front < task["acceptance"]["safety_front_m"]:
                reason = "lidar_stop"
            elif score.update(self.latest_odom):
                reason = "success"
            elif elapsed >= task["timeout_sim"]:
                reason = "timeout"
            if not trace or elapsed > trace[-1][0]:
                trace.append([elapsed, x, y, yaw, speed, omega, contacts])
            if reason:
                break
            if stamp > last_frame:
                last_frame = stamp
                image = image_to_bgr(self.image)
                ok, jpeg = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 92])
                if not ok:
                    raise ValueError("jpeg encoding")
                before = time.monotonic()
                result = request(work, dict(group=group, instruction=task["instruction"],
                                            jpeg=base64.b64encode(jpeg).decode()))
                command.linear.x = result["v"]
                command.angular.z = result["w"]
                frames.append(dict(t=elapsed, pose=[x, y, yaw], speed=speed, omega=omega,
                                   front=front, latency=time.monotonic()-before, **result))
                cv2.imwrite(str(folder / f"{len(frames)-1:04}.jpg"),
                            cv2.resize(image, (480, round(480*image.shape[0]/image.shape[1]))))
                if len(frames) % 20 == 1:
                    print(group, elapsed, x, y, front, result["v"], result["w"], flush=True)
                last_cmd = -100
            if now - last_cmd >= 0.08:
                self.publish_cmd(command)
                last_cmd = now
            rclpy.spin_once(self, timeout_sec=0.05)
        self.publish_cmd(Twist())
        record = dict(task=task, group=group, frames=frames, trace=trace,
                      reason=reason or "wall_timeout", contacts=None if contacts is None else contacts-initial)
        (work / (group + ".json")).write_text(json.dumps(record, allow_nan=False))
        print(group, reason, len(frames), trace[-1], flush=True)


def main():
    scene, work = map(Path, sys.argv[1:])
    task = next(t for t in load_tasks(scene / "tasks.json") if t["name"] == "v8_c_lane_01_follow")
    rclpy.init()
    node = Driver(Namespace(depth=False, out=work))
    try:
        if not node.spin_until(lambda: node.latest_odom and node.reset_pose_pub.get_subscription_count()):
            raise RuntimeError("bridge unavailable")
        for group in ("base", "lora"):
            node.run(task, group, work)
        request(work, {"shutdown": True})
    finally:
        node.publish_cmd(Twist())
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
