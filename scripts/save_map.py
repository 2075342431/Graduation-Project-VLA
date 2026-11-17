"""订阅 /map 并保存为 Nav2 地图（pgm + yaml），不依赖宿主机 Nav2 容器。

用法（scripts/save_map.sh 提供 ROS 环境）：
    scripts/save_map.sh --out maps/warehouse
"""

import argparse
import os
import sys
import time

import rclpy
from nav_msgs.msg import OccupancyGrid
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy

parser = argparse.ArgumentParser()
parser.add_argument("--out", default="maps/warehouse", help="输出前缀（不含扩展名）")
parser.add_argument("--timeout", type=float, default=30.0, help="等 /map 的墙钟秒数")
args = parser.parse_args()

rclpy.init()
node = Node("map_saver")
msg = {}


def on_map(m: OccupancyGrid):
    if "m" not in msg:
        msg["m"] = m


node.create_subscription(
    OccupancyGrid, "/map", on_map,
    QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE,
               durability=DurabilityPolicy.TRANSIENT_LOCAL, history=HistoryPolicy.KEEP_LAST))

t0 = time.time()
while time.time() - t0 < args.timeout and "m" not in msg:
    rclpy.spin_once(node, timeout_sec=0.2)
if "m" not in msg:
    print("save_map: no /map received (SLAM 在跑吗？)")
    sys.exit(2)

m = msg["m"]
w, h = m.info.width, m.info.height
data = m.data

# PGM：第 0 行 = 图像顶部 = 最大 y；nav2 惯例 -1 -> 205，占用 100 -> 0，空闲 0 -> 255
rows = []
for y in range(h - 1, -1, -1):
    base = y * w
    row = bytearray(w)
    for x in range(w):
        v = data[base + x]
        row[x] = 205 if v < 0 else 255 - (v * 255) // 100
    rows.append(bytes(row))

prefix = os.path.abspath(args.out)
os.makedirs(os.path.dirname(prefix), exist_ok=True)
with open(prefix + ".pgm", "wb") as f:
    f.write(b"P5\n%d %d\n255\n" % (w, h))
    for r in rows:
        f.write(r)

origin = m.info.origin.position
with open(prefix + ".yaml", "w") as f:
    f.write(f"""image: {os.path.basename(prefix)}.pgm
mode: trinary
resolution: {m.info.resolution}
origin: [{origin.x}, {origin.y}, 0.0]
negate: 0
occupied_thresh: 0.65
free_thresh: 0.25
""")

known = sum(1 for v in data if v >= 0)
occ = sum(1 for v in data if v >= 65)
print(f"save_map: {prefix}.pgm {w}x{h} res={m.info.resolution} origin=({origin.x:.2f},{origin.y:.2f})")
print(f"save_map: known={known} occupied={occ} unknown={w * h - known}")
node.destroy_node()
rclpy.shutdown()
