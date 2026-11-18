"""手动驾驶助手：按坐标开到指定点（纯 /cmd_vel，不依赖 Nav2），或发 /reset 回出生点。

示例（Isaac 容器内）：
    scripts/drive_to.sh --x 18.2 --y 3.78          # 沿当前垄沟开到地头
    scripts/drive_to.sh --x 3.0 --y 4.47 --v 0.2   # 低速斜穿到垄边停靠点
    scripts/drive_to.sh --reset                    # 瞬移回出生点并清零速度
"""

import argparse
import math
import sys
import time

import rclpy
from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry
from rclpy.node import Node
from rclpy.qos import HistoryPolicy, QoSProfile, QoSReliabilityPolicy, qos_profile_sensor_data
from std_srvs.srv import Trigger

PROGRESS_PERIOD = 2.0


def wrap(a: float) -> float:
    while a > math.pi:
        a -= 2.0 * math.pi
    while a < -math.pi:
        a += 2.0 * math.pi
    return a


class DriveTo(Node):
    def __init__(self, args):
        super().__init__("drive_to")
        self.args = args
        qos = QoSProfile(depth=10, reliability=QoSReliabilityPolicy.RELIABLE,
                         history=HistoryPolicy.KEEP_LAST)
        self.pub = self.create_publisher(Twist, "/cmd_vel", qos)
        self.x = self.y = self.yaw = None
        self.create_subscription(Odometry, "/odom", self.on_odom, qos_profile_sensor_data)
        self.last_log = 0.0

    def on_odom(self, msg):
        p = msg.pose.pose
        q = p.orientation
        self.x, self.y = p.position.x, p.position.y
        self.yaw = math.atan2(2.0 * (q.w * q.z + q.x * q.y),
                              1.0 - 2.0 * (q.y * q.y + q.z * q.z))

    def send(self, v, w=0.0):
        m = Twist()
        m.linear.x = float(v)
        m.angular.z = float(w)
        self.pub.publish(m)

    def stop(self, ticks=20):
        for _ in range(ticks):
            self.send(0.0, 0.0)
            rclpy.spin_once(self, timeout_sec=0.05)


def do_reset(node: DriveTo) -> int:
    cli = node.create_client(Trigger, "/reset")
    if not cli.wait_for_service(timeout_sec=10.0):
        print("ERROR: /reset service not found (domain/bridge running?)", flush=True)
        return 1
    fut = cli.call_async(Trigger.Request())
    rclpy.spin_until_future_complete(node, fut, timeout_sec=10.0)
    res = fut.result()
    if res is None:
        print("ERROR: no response from /reset", flush=True)
        return 1
    print(f"reset success={res.success} message={res.message}", flush=True)
    return 0 if res.success else 1


def drive(node: DriveTo) -> int:
    a = node.args
    t0 = time.time()
    tol = a.tol
    w_prev = 0.0
    while time.time() - t0 < a.timeout:
        rclpy.spin_once(node, timeout_sec=0.1)
        if node.x is None:
            continue
        dx, dy = a.x - node.x, a.y - node.y
        dist = math.hypot(dx, dy)
        err = wrap(math.atan2(dy, dx) - node.yaw)
        now = time.time()
        if now - node.last_log > PROGRESS_PERIOD:
            node.last_log = now
            print(f"x={node.x:.2f} y={node.y:.2f} yaw={math.degrees(node.yaw):.1f} "
                  f"dist={dist:.2f} err={math.degrees(err):.1f}", flush=True)
        if dist < tol:
            break
        # 航向误差大时先转向、几乎不前进；误差小再正常走。角速度变化做斜坡，
        # 4WS 在舵角正反突变时会侧滑，和中心线专家用的是同一套限幅思路
        v = a.v * max(0.15, 1.0 - abs(err) / 0.9)
        w = max(-a.wmax, min(a.wmax, 1.1 * err))
        w = w_prev + max(-0.05, min(0.05, w - w_prev))
        w_prev = w
        if dist < 0.6:
            v = min(v, 0.15)
        node.send(v, w)
    else:
        node.stop()
        print(f"TIMEOUT after {a.timeout:.0f}s at "
              f"x={node.x if node.x is not None else float('nan'):.2f} "
              f"y={node.y if node.y is not None else float('nan'):.2f}", flush=True)
        return 1

    node.stop()
    node.last_log = 0.0
    rclpy.spin_once(node, timeout_sec=0.3)
    print(f"arrived x={node.x:.2f} y={node.y:.2f} yaw={math.degrees(node.yaw):.1f} "
          f"(target {a.x:.2f},{a.y:.2f})", flush=True)
    return 0


def main():
    ap = argparse.ArgumentParser(description="Manual /cmd_vel driver (go-to point or reset)")
    ap.add_argument("--x", type=float, default=None, help="目标 x（map 系）")
    ap.add_argument("--y", type=float, default=None, help="目标 y（map 系）")
    ap.add_argument("--v", type=float, default=0.25, help="线速度 m/s")
    ap.add_argument("--wmax", type=float, default=0.35, help="角速度上限 rad/s")
    ap.add_argument("--tol", type=float, default=0.20, help="到点判定半径 m")
    ap.add_argument("--timeout", type=float, default=600.0, help="墙钟超时秒数")
    ap.add_argument("--reset", action="store_true", help="只发 /reset 回出生点")
    args = ap.parse_args()
    if not args.reset and (args.x is None or args.y is None):
        ap.error("需要 --x 和 --y，或使用 --reset")

    rclpy.init()
    node = DriveTo(args)
    try:
        return do_reset(node) if args.reset else drive(node)
    finally:
        node.stop()
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    sys.exit(main())
