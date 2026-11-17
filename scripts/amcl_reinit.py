"""把 AMCL 调成「强信任里程计」并重新初始化位姿。

仿真 /odom 是真值，长直走廊里 AMCL 的扫描似然会出现沿轴混叠（曾漂 4.5 m），
所以把 alpha1..alpha5 压低（默认 0.2 -> 0.02），并在出生点重发 /initialpose。

用法（scripts/amcl_reinit.sh 提供 ROS 环境；桥接 + Nav2 需已运行）：
    scripts/amcl_reinit.sh                 # 仓库：configs/step1_config.py 的出生点
    scripts/amcl_reinit.sh --robot ranger  # 果园：configs/step5_config.py 的出生点 (0.5, 0.5) 朝 +X
    scripts/amcl_reinit.sh --x -0.46 --y -8.0 --yaw 1.5708
"""

import argparse
import math
import time

import rclpy
from geometry_msgs.msg import PoseWithCovarianceStamped
from rcl_interfaces.msg import Parameter, ParameterType, ParameterValue
from rcl_interfaces.srv import SetParameters
from rclpy.node import Node

import configs.step1_config as C
import configs.step5_config as C5

parser = argparse.ArgumentParser()
parser.add_argument("--robot", choices=("nova_carter", "ranger"), default="nova_carter")
parser.add_argument("--x", type=float)
parser.add_argument("--y", type=float)
parser.add_argument("--yaw", type=float)
parser.add_argument("--alpha", type=float, default=0.02)
parser.add_argument("--pub-count", type=int, default=10)
args = parser.parse_args()

if args.robot == "ranger":
    default_x, default_y, default_yaw = C5.SPAWN_POS[0], C5.SPAWN_POS[1], 0.0
else:
    default_x, default_y, default_yaw = C.SPAWN_POS[0], C.SPAWN_POS[1], math.pi / 2
args.x = default_x if args.x is None else args.x
args.y = default_y if args.y is None else args.y
args.yaw = default_yaw if args.yaw is None else args.yaw


def main():
    rclpy.init()
    node = Node("amcl_reinit")
    log = lambda m: print(f"[amcl_reinit] {m}", flush=True)  # noqa: E731

    cli = node.create_client(SetParameters, "/amcl/set_parameters")
    if not cli.wait_for_service(timeout_sec=10.0):
        log("/amcl/set_parameters 不可用（Nav2 没起？）")
        return 2
    req = SetParameters.Request()
    for i in range(1, 6):
        req.parameters.append(
            Parameter(
                name=f"alpha{i}",
                value=ParameterValue(type=ParameterType.PARAMETER_DOUBLE, double_value=args.alpha),
            )
        )
    fut = cli.call_async(req)
    rclpy.spin_until_future_complete(node, fut, timeout_sec=10.0)
    res = fut.result()
    ok = res is not None and all(r.successful for r in res.results)
    log(f"set alpha1..5={args.alpha} -> {'ok' if ok else 'FAILED'}")

    pub = node.create_publisher(PoseWithCovarianceStamped, "/initialpose", 10)
    msg = PoseWithCovarianceStamped()
    msg.header.frame_id = "map"
    msg.pose.pose.position.x = args.x
    msg.pose.pose.position.y = args.y
    msg.pose.pose.orientation.z = math.sin(args.yaw / 2)
    msg.pose.pose.orientation.w = math.cos(args.yaw / 2)
    msg.pose.covariance[0] = 0.05
    msg.pose.covariance[7] = 0.05
    msg.pose.covariance[35] = 0.02
    for _ in range(args.pub_count):
        msg.header.stamp = node.get_clock().now().to_msg()
        pub.publish(msg)
        time.sleep(0.2)
    log(f"/initialpose x={args.x} y={args.y} yaw={args.yaw}")
    node.destroy_node()
    rclpy.shutdown()
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
