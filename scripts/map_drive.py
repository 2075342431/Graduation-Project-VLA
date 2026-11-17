"""建图行驶：按里程计闭环的直线/转向序列，边跑边看 /map 增长。

用法（scripts/probe_ros2.sh 的环境）：
    scripts/map_drive.sh [--route corridor]

仿真时间约为墙钟 0.25x，距离/角度都按仿真时间闭环，与墙钟速度无关。
"""

import argparse
import math
import sys

import rclpy
from geometry_msgs.msg import Twist
from nav_msgs.msg import OccupancyGrid, Odometry
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy, qos_profile_sensor_data
from sensor_msgs.msg import LaserScan

parser = argparse.ArgumentParser()
parser.add_argument("--v", type=float, default=0.45, help="直行速度 m/s")
parser.add_argument("--w", type=float, default=0.6, help="转向角速度 rad/s")
parser.add_argument("--clearance", type=float, default=0.8, help="前向最近障碍阈值 m")
parser.add_argument("--route", default="corridor", choices=["corridor", "extend", "orchard"],
                    help="corridor=从出生点出发的完整路线；extend=在当前位置向后补图")
args = parser.parse_args()

# (类型, 值)：drive 为米，turn 为相对弧度（+逆时针），face 为绝对偏航角
ROUTES = {
    "corridor": [("face", math.pi / 2), ("drive", 19.0), ("turn", math.pi), ("drive", 19.0),
                 ("turn", -math.pi / 2), ("drive", 7.0), ("turn", math.pi), ("drive", 7.0)],
    "extend":   [("face", math.pi / 2), ("drive", 9.0), ("turn", math.pi), ("drive", 26.0),
                 ("turn", -math.pi / 2), ("drive", 7.0), ("turn", math.pi), ("drive", 7.0)],
    # 果园：绕树排（树干 y=2.11，x=2.93/5.43/7.93；树冠 y 0.59–3.64，冠底 z=0.87）走一圈矩形
    "orchard":  [("face", 0.0), ("drive", 10.5), ("turn", math.pi / 2), ("drive", 4.0),
                 ("turn", math.pi / 2), ("drive", 10.5), ("turn", math.pi / 2), ("drive", 4.0),
                 ("turn", math.pi / 2)],
}

def yaw_of(q):
    x, y, z, w = q
    return math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))

def wrap(a):
    while a > math.pi:
        a -= 2 * math.pi
    while a < -math.pi:
        a += 2 * math.pi
    return a

class Driver(Node):
    def __init__(self):
        super().__init__("map_driver")
        self.pub = self.create_publisher(Twist, "/cmd_vel", 10)
        self.create_subscription(Odometry, "/odom", self.on_odom, 10)
        self.create_subscription(LaserScan, "/scan", self.on_scan, qos_profile_sensor_data)
        self.create_subscription(
            OccupancyGrid, "/map", self.on_map,
            QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE,
                       durability=DurabilityPolicy.TRANSIENT_LOCAL, history=HistoryPolicy.KEEP_LAST))
        self.t = None          # sim seconds
        self.x = self.y = self.yaw = None
        self.front = float("inf")
        self.map_cells = 0

    def on_odom(self, m: Odometry):
        p = m.pose.pose
        self.t = m.header.stamp.sec + m.header.stamp.nanosec * 1e-9
        self.x, self.y = p.position.x, p.position.y
        q = p.orientation
        self.yaw = yaw_of((q.x, q.y, q.z, q.w))

    def on_scan(self, m: LaserScan):
        n = len(m.ranges)
        idx = [(i - n // 2) % n for i in range(-n // 16, n // 16)]
        vals = [m.ranges[i] for i in idx if math.isfinite(m.ranges[i])]
        self.front = min(vals) if vals else float("inf")

    def on_map(self, m: OccupancyGrid):
        self.map_cells = sum(1 for v in m.data if v != -1)

    def stop(self):
        self.pub.publish(Twist())

    def drive(self, dist):
        start = (self.x, self.y)
        heading = self.yaw
        t0 = self.t
        timeout = max(10.0, dist / args.v * 3.0) + 5.0
        while rclpy.ok():
            rclpy.spin_once(self, timeout_sec=0.05)
            filled = math.hypot(self.x - start[0], self.y - start[1])
            if filled >= dist:
                self.stop()
                return True
            if self.front < args.clearance:
                self.stop()
                print(f"map_drive: obstacle {self.front:.2f} m ahead, abort drive", flush=True)
                return False
            if self.t - t0 > timeout:
                self.stop()
                print("map_drive: drive timeout", flush=True)
                return False
            tw = Twist()
            tw.linear.x = float(args.v * max(0.2, 1.0 - abs(wrap(heading - self.yaw))))
            tw.angular.z = float(max(-0.8, min(0.8, 2.5 * wrap(heading - self.yaw))))
            self.pub.publish(tw)

    def turn(self, angle):
        return self.turn_to(wrap(self.yaw + angle))

    def turn_to(self, target):
        t0 = self.t
        timeout = math.pi / args.w * 3.0 + 5.0
        while rclpy.ok():
            rclpy.spin_once(self, timeout_sec=0.05)
            err = wrap(target - self.yaw)
            if abs(err) < 0.05:
                self.stop()
                return True
            if self.t - t0 > timeout:
                self.stop()
                print("map_drive: turn timeout", flush=True)
                return False
            tw = Twist()
            tw.angular.z = float(math.copysign(min(args.w, max(0.15, 1.5 * abs(err))), err))
            self.pub.publish(tw)

def main():
    rclpy.init()
    d = Driver()
    # 等第一帧 odom/scan
    end = 5.0
    import time
    t0 = time.time()
    while time.time() - t0 < end and (d.t is None or d.front == float("inf")):
        rclpy.spin_once(d, timeout_sec=0.1)
    if d.t is None:
        print("map_drive: no /odom", flush=True)
        return 2
    print(f"map_drive: start pos=({d.x:.2f},{d.y:.2f}) yaw={math.degrees(d.yaw):.1f} front={d.front:.2f}", flush=True)

    ok = True
    for kind, val in ROUTES[args.route]:
        if not ok:
            break
        label = {"drive": f"drive {val:.1f} m", "turn": f"turn {math.degrees(val):.0f} deg",
                 "face": f"face {math.degrees(val):.0f} deg"}[kind]
        print(f"map_drive: {label} from sim t={d.t:.1f}", flush=True)
        if kind == "drive":
            ok = d.drive(val)
        elif kind == "turn":
            ok = d.turn(val)
        else:
            ok = d.turn_to(val)
        print(f"map_drive: after step pos=({d.x:.2f},{d.y:.2f}) yaw={math.degrees(d.yaw):.0f} "
              f"map_cells={d.map_cells} ok={ok}", flush=True)

    d.stop()
    print(f"map_drive: done ok={ok} pos=({d.x:.2f},{d.y:.2f}) map_cells={d.map_cells}", flush=True)
    d.destroy_node()
    rclpy.shutdown()
    return 0 if ok else 1

if __name__ == "__main__":
    sys.exit(main())
