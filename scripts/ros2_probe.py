"""阶段 2 验证：独立进程收听 bridge 的话题，可选发 /cmd_vel 驱动。

用法（用 scripts/probe_ros2.sh 启动，它会准备好自带 ROS 2 环境）：
    scripts/probe_ros2.sh                          # 只收听 10 秒
    scripts/probe_ros2.sh --duration 40 --drive 20 # 收听 40 秒，其中 20 秒发 0.3 m/s

输出：每秒一行速率统计；结束打印 PASS/FAIL。
"""

import argparse
import math
import time

import rclpy
from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy, qos_profile_sensor_data
from rosgraph_msgs.msg import Clock
from sensor_msgs.msg import CameraInfo, Image, LaserScan
from tf2_msgs.msg import TFMessage

parser = argparse.ArgumentParser()
parser.add_argument("--duration", type=float, default=10.0, help="收听墙钟秒数")
parser.add_argument("--drive", type=float, default=0.0, help="其中前 N 秒发 cmd_vel")
parser.add_argument("--v", type=float, default=0.3, help="线速度 m/s")
parser.add_argument("--w", type=float, default=0.0, help="角速度 rad/s")
parser.add_argument("--list", action="store_true", help="等待 3 秒发现后列出所有话题并退出")
args = parser.parse_args()

rclpy.init()
node = Node("nav_probe")

if args.list:
    end = time.time() + 3.0
    while time.time() < end:
        rclpy.spin_once(node, timeout_sec=0.1)
    for name, types in sorted(node.get_topic_names_and_types()):
        print(f"{name:52s} {','.join(types)}")
    node.destroy_node()
    rclpy.shutdown()
    raise SystemExit(0)

counts = {"clock": 0, "odom": 0, "scan": 0, "img": 0, "depth": 0, "tf": 0, "tf_static": 0}
last = {"odom_t": 0.0, "odom_pos": None, "scan_ranges": None, "img_wh": None, "frames": set()}

qos_latched = QoSProfile(
    depth=1,
    reliability=ReliabilityPolicy.RELIABLE,
    durability=DurabilityPolicy.TRANSIENT_LOCAL,
    history=HistoryPolicy.KEEP_LAST,
)

node.create_subscription(Clock, "/clock", lambda m: counts.__setitem__("clock", counts["clock"] + 1), 10)


def on_odom(m: Odometry):
    counts["odom"] += 1
    last["odom_t"] = m.header.stamp.sec + m.header.stamp.nanosec * 1e-9
    last["odom_pos"] = (m.pose.pose.position.x, m.pose.pose.position.y, m.twist.twist.linear.x)


def on_scan(m: LaserScan):
    counts["scan"] += 1
    last["scan_ranges"] = m.ranges
    last["scan_ranges_finite"] = sum(1 for r in m.ranges if math.isfinite(r))


def on_img(m: Image):
    counts["img"] += 1
    last["img_wh"] = (m.width, m.height, m.encoding, len(m.data))


def on_depth(m: Image):
    counts["depth"] += 1


def on_tf(m: TFMessage):
    counts["tf"] += 1
    for ts in m.transforms:
        last["frames"].add(f"{ts.header.frame_id}->{ts.child_frame_id}")


def on_tf_static(m: TFMessage):
    counts["tf_static"] += 1
    for ts in m.transforms:
        last["frames"].add(f"{ts.header.frame_id}->{ts.child_frame_id}")


node.create_subscription(Odometry, "/odom", on_odom, 10)
node.create_subscription(LaserScan, "/scan", on_scan, qos_profile_sensor_data)
node.create_subscription(Image, "/camera/color/image_raw", on_img, qos_profile_sensor_data)
node.create_subscription(Image, "/camera/depth/image_rect_raw", on_depth, qos_profile_sensor_data)
node.create_subscription(CameraInfo, "/camera/color/camera_info", lambda m: None, 10)
node.create_subscription(TFMessage, "/tf", on_tf, 10)
node.create_subscription(TFMessage, "/tf_static", on_tf_static, qos_latched)

pub_cmd = node.create_publisher(Twist, "/cmd_vel", 10)

t0 = time.perf_counter()
prev = dict(counts)
last_report = 0.0
drive_until = args.drive

while True:
    rclpy.spin_once(node, timeout_sec=0.05)
    wall = time.perf_counter() - t0
    if wall < drive_until:
        tw = Twist()
        tw.linear.x = args.v
        tw.angular.z = args.w
        pub_cmd.publish(tw)

    if wall - last_report >= 1.0:
        d = {k: counts[k] - prev[k] for k in counts}
        prev = dict(counts)
        pos = last["odom_pos"]
        pos_s = f"({pos[0]:.2f},{pos[1]:.2f}) vx={pos[2]:.2f}" if pos else "None"
        rng = last["scan_ranges"]
        if rng:
            finite = last.get("scan_ranges_finite", 0)
            smin = min((r for r in rng if math.isfinite(r)), default=float("nan"))
            rng_s = f"n={len(rng)} finite={finite} min={smin:.2f}"
        else:
            rng_s = "None"
        img = last["img_wh"]
        img_s = f"{img[0]}x{img[1]} {img[2]} {img[3]}B" if img else "None"
        print(
            f"[{wall:5.1f}s] clock={d['clock']:3d}/s odom={d['odom']:2d}/s scan={d['scan']:2d}/s "
            f"img={d['img']:2d}/s depth={d['depth']:2d}/s tf={d['tf']:2d}/s | pos={pos_s} | "
            f"scan[{rng_s}] | img[{img_s}]",
            flush=True,
        )
        last_report = wall

    if wall >= args.duration:
        break

print("\n=== summary ===")
for k, v in counts.items():
    print(f"  {k:10s} {v}")
print(f"  tf frames: {sorted(last['frames'])}")
ok = counts["clock"] > 0 and counts["odom"] > 0 and counts["scan"] > 0 and counts["img"] > 0 and counts["depth"] > 0
print(f"RESULT: {'PASS' if ok else 'FAIL'}")
node.destroy_node()
rclpy.shutdown()
raise SystemExit(0 if ok else 1)
