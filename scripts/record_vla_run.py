"""Record one manual VLA run to CSV for trajectory / deviation plots.

Subscribes: /odom, /cmd_vel, /scan, /task/instruction
Writes:     data/vla_runs/run_<stamp>[_tag].csv

Run it before publishing an instruction, then Ctrl-C when the car stops.
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import math
import time
from pathlib import Path

import numpy as np
import rclpy
from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy, qos_profile_sensor_data
from sensor_msgs.msg import LaserScan
from std_msgs.msg import String

HEADER = ["wall_t", "sim_t", "segment", "x", "y", "yaw", "v", "w",
          "cmd_v", "cmd_w", "scan_min", "instruction"]


def yaw_from_quat(q):
    return math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))


def stamp_s(msg):
    return msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9


class RunRecorder(Node):
    def __init__(self, args, path):
        super().__init__("vla_run_recorder")
        self.args = args
        self.path = path
        self.file = open(path, "w", newline="")
        self.writer = csv.writer(self.file)
        self.writer.writerow(HEADER)
        self.odom = None
        self.cmd = (0.0, 0.0)
        self.scan_min = float("inf")
        self.instruction = ""
        self.segment = 0
        self.last_sim = None
        self.start_sim = None
        self.rows = 0
        self.stopped = False

        self.create_subscription(Odometry, "/odom", self.on_odom, 50)
        self.create_subscription(Twist, "/cmd_vel", self.on_cmd, 50)
        self.create_subscription(LaserScan, "/scan", self.on_scan, qos_profile_sensor_data)
        self.create_subscription(
            String, "/task/instruction", self.on_instruction,
            QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL,
                       reliability=ReliabilityPolicy.RELIABLE))
        self.create_timer(1.0 / args.rate, self.tick)

    def on_odom(self, m):
        p, q = m.pose.pose.position, m.pose.pose.orientation
        self.odom = (stamp_s(m), p.x, p.y, yaw_from_quat(q),
                     m.twist.twist.linear.x, m.twist.twist.angular.z)

    def on_cmd(self, m):
        self.cmd = (m.linear.x, m.angular.z)

    def on_scan(self, m):
        if not m.ranges:
            self.scan_min = float("inf")
            return
        vals = np.asarray(m.ranges, dtype=np.float32)
        vals = vals[np.isfinite(vals) & (vals > 0)]
        self.scan_min = float(vals.min()) if vals.size else float("inf")

    def on_instruction(self, m):
        self.instruction = (m.data or "").strip()

    def tick(self):
        if self.odom is None or self.stopped:
            return
        t, x, y, yaw, v, w = self.odom
        if self.start_sim is None:
            self.start_sim = t
        if self.last_sim is not None:
            jump = math.hypot(x - self.last_x, y - self.last_y)
            if t < self.last_sim - 1e-3 or jump > 1.5:
                self.segment += 1
        self.last_sim, self.last_x, self.last_y = t, x, y
        self.writer.writerow([f"{time.time():.3f}", f"{t:.4f}", self.segment,
                              f"{x:.4f}", f"{y:.4f}", f"{yaw:.5f}",
                              f"{v:.4f}", f"{w:.4f}",
                              f"{self.cmd[0]:.4f}", f"{self.cmd[1]:.4f}",
                              f"{self.scan_min:.3f}", self.instruction])
        self.rows += 1
        if self.args.duration > 0 and t - self.start_sim >= self.args.duration:
            print(f"recorder: reached {self.args.duration:.0f} sim s, stopping", flush=True)
            self.stopped = True
            rclpy.shutdown()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default="data/vla_runs")
    ap.add_argument("--tag", default="")
    ap.add_argument("--rate", type=float, default=10.0)
    ap.add_argument("--duration", type=float, default=0.0,
                    help="按仿真时间自动停止；0=Ctrl-C")
    args = ap.parse_args()

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    stamp = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    name = f"run_{stamp}" + (f"_{args.tag}" if args.tag else "") + ".csv"
    path = out / name

    rclpy.init()
    node = RunRecorder(args, path)
    print(f"recorder: writing {path}", flush=True)
    print("recorder: 现在可以发 /task/instruction；跑完 Ctrl-C", flush=True)
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, SystemExit):
        pass
    finally:
        node.file.close()
        print(f"recorder: {node.rows} rows, {node.segment + 1} segment(s) -> {path}",
              flush=True)
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
