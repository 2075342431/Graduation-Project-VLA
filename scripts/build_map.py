"""容器内离线建图：订阅 /scan + /odom，log-odds 反投影，输出 Nav2 可直接用的 pgm+yaml。

不依赖 slam_toolbox / Nav2（宿主机容器没起来时也能出图）。位姿用 /odom 真值，
本场景里程计无漂移，因此不做回环；建图质量等价于 slam_toolbox 的增量模式。

用法（配合 scripts/step2_run.sh --robot ranger 与 scripts/map_drive.sh --route orchard）：
    scripts/build_map.sh --out maps/orchard --duration 120
"""

import argparse
import math
import os
import sys

import numpy as np
import rclpy
from nav_msgs.msg import Odometry
from PIL import Image
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import LaserScan

parser = argparse.ArgumentParser()
parser.add_argument("--out", default="maps/orchard", help="输出前缀（不含扩展名）")
parser.add_argument("--duration", type=float, default=0.0, help="采集时长（仿真秒），0=手动 Ctrl-C")
parser.add_argument("--resolution", type=float, default=0.05)
parser.add_argument("--min-x", type=float, default=-2.0)
parser.add_argument("--min-y", type=float, default=-2.0)
parser.add_argument("--max-x", type=float, default=13.0)
parser.add_argument("--max-y", type=float, default=7.0)
parser.add_argument("--hit", type=float, default=0.9, help="命中 log-odds 增量")
parser.add_argument("--miss", type=float, default=0.4, help="穿空 log-odds 增量")
parser.add_argument("--lmax", type=float, default=2.0, help="log-odds 截断")
parser.add_argument("--min-range", type=float, default=0.15)
parser.add_argument("--max-range", type=float, default=12.0)
args = parser.parse_args()

W = int(round((args.max_x - args.min_x) / args.resolution))
H = int(round((args.max_y - args.min_y) / args.resolution))
logodds = np.zeros((H, W), dtype=np.float32)  # 行 0 = y_min（pgm 写出时上下翻转）


def yaw_of(q):
    x, y, z, w = q.x, q.y, q.z, q.w
    return math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


class Mapper(Node):
    def __init__(self):
        super().__init__("occupancy_mapper")
        self.create_subscription(Odometry, "/odom", self.on_odom, 10)
        self.create_subscription(LaserScan, "/scan", self.on_scan, qos_profile_sensor_data)
        self.pose = None
        self.t = 0.0
        self.n_scans = 0

    def on_odom(self, m):
        p = m.pose.pose.position
        self.pose = (p.x, p.y, yaw_of(m.pose.pose.orientation))
        self.t = m.header.stamp.sec + m.header.stamp.nanosec * 1e-9

    def on_scan(self, m):
        if self.pose is None:
            return
        px, py, yaw = self.pose
        ox, oy = px, py  # 激光水平位置≈base_link（offset 只有 z）
        res = args.resolution
        oc = int(round((ox - args.min_x) / res))
        orow = int(round((oy - args.min_y) / res))
        for i, r in enumerate(m.ranges):
            if not math.isfinite(r) or r < args.min_range:
                continue
            a = yaw + m.angle_min + i * m.angle_increment
            hit = r < args.max_range - 1e-3
            rr = min(r, args.max_range)
            ex, ey = ox + rr * math.cos(a), oy + rr * math.sin(a)
            ec = int(round((ex - args.min_x) / res))
            erow = int(round((ey - args.min_y) / res))
            # Bresenham：沿途减 log-odds，端点（真命中）加
            dc, drow = abs(ec - oc), abs(erow - orow)
            sc = 1 if ec >= oc else -1
            srow = 1 if erow >= orow else -1
            err = dc - drow
            c, row = oc, orow
            while True:
                if c == ec and row == erow:
                    break
                e2 = 2 * err
                if e2 > -drow:
                    err -= drow
                    c += sc
                if e2 < dc:
                    err += dc
                    row += srow
                if 0 <= c < W and 0 <= row < H:
                    logodds[row, c] = max(-args.lmax, logodds[row, c] - args.miss)
            if hit and 0 <= ec < W and 0 <= erow < H:
                logodds[erow, ec] = min(args.lmax, logodds[erow, ec] + args.hit)
        self.n_scans += 1


def save(out):
    p = 1.0 / (1.0 + np.exp(-logodds))
    img = np.full((H, W), 205, dtype=np.uint8)
    img[p < 0.4] = 254
    img[p > 0.65] = 0
    img = np.flipud(img)  # row 0 = y_max，符合 map_server 约定
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    Image.fromarray(img).save(out + ".pgm")
    with open(out + ".yaml", "w") as f:
        f.write(
            f"image: {os.path.basename(out)}.pgm\n"
            f"resolution: {args.resolution}\n"
            f"origin: [{args.min_x}, {args.min_y}, 0.0]\n"
            "negate: 0\n"
            "occupied_thresh: 0.65\n"
            "free_thresh: 0.25\n"
        )
    Image.fromarray(img).save(out + "_preview.png")
    n_occ = int((img == 0).sum())
    n_free = int((img == 254).sum())
    print(f"[map] saved {out}.pgm {W}x{H} occ={n_occ} free={n_free} scans={M.n_scans}", flush=True)


def main():
    global M
    rclpy.init()
    M = Mapper()
    try:
        while rclpy.ok():
            rclpy.spin_once(M, timeout_sec=0.05)
            if args.duration > 0 and M.t >= args.duration:
                break
    except KeyboardInterrupt:
        pass
    save(args.out)
    rclpy.shutdown()


if __name__ == "__main__":
    main()
