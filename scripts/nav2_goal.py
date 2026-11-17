"""向 Nav2 发一个目标点（NavigateToPose），打印剩余距离和最终结果。

用法（scripts/nav2_goal.sh 提供 ROS 环境；Nav2 必须已运行）：
    scripts/nav2_goal.sh --x 10.5 --y 0.5                 # 果园：沿树行到头
    scripts/nav2_goal.sh --x 5.5 --y 4.5 --yaw 3.1416     # 朝向按弧度
    scripts/nav2_goal.sh --x 10.5 --y 0.5 --reset         # 先回出生点并给 AMCL 真值位姿
    scripts/nav2_goal.sh --x -0.46 --y -2.0 --yaw 1.5708  # 仓库场景（换 --spawn 也行）
"""

import argparse
import math
import time

import rclpy
from action_msgs.msg import GoalStatus
from geometry_msgs.msg import PoseStamped, PoseWithCovarianceStamped
from nav2_msgs.action import NavigateToPose
from nav_msgs.msg import Odometry
from rclpy.action import ActionClient
from rclpy.node import Node
from std_srvs.srv import Trigger

parser = argparse.ArgumentParser()
parser.add_argument("--x", type=float, required=True)
parser.add_argument("--y", type=float, required=True)
parser.add_argument("--yaw", type=float, default=0.0, help="终点朝向，弧度（0=+X，1.5708=+Y）")
parser.add_argument("--reset", action="store_true", help="发送前先 /reset 回出生点并给 AMCL 喂真值位姿")
parser.add_argument("--spawn", type=float, nargs=2, default=[0.5, 0.5], help="--reset 用的出生点 x y")
parser.add_argument("--timeout", type=float, default=120.0, help="超时（仿真秒）")
args = parser.parse_args()

STATUS_NAMES = {
    GoalStatus.STATUS_SUCCEEDED: "succeeded",
    GoalStatus.STATUS_ABORTED: "aborted",
    GoalStatus.STATUS_CANCELED: "canceled",
}


class GoalSender(Node):
    def __init__(self):
        super().__init__("nav2_goal")
        self.t = None
        self.x = self.y = self.yaw = None
        self.create_subscription(Odometry, "/odom", self.on_odom, 10)
        self.cli = ActionClient(self, NavigateToPose, "/navigate_to_pose")
        self.reset_cli = self.create_client(Trigger, "/reset")
        self.pose_pub = self.create_publisher(PoseWithCovarianceStamped, "/initialpose", 10)
        self.fb = None

    def on_odom(self, m: Odometry):
        self.t = m.header.stamp.sec + m.header.stamp.nanosec * 1e-9
        p = m.pose.pose.position
        q = m.pose.pose.orientation
        self.x, self.y = p.x, p.y
        self.yaw = math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))

    def spin_until(self, pred, timeout_sim, wall_guard):
        t0 = self.t
        w0 = time.time()
        while rclpy.ok():
            rclpy.spin_once(self, timeout_sec=0.05)
            if pred():
                return True
            if self.t is not None and t0 is not None and self.t - t0 > timeout_sim:
                return False
            if time.time() - w0 > wall_guard:
                return False
        return False

    def seed_amcl(self):
        m = PoseWithCovarianceStamped()
        m.header.frame_id = "map"
        m.pose.pose.position.x = float(self.x)
        m.pose.pose.position.y = float(self.y)
        m.pose.pose.orientation.z = float(math.sin(self.yaw / 2))
        m.pose.pose.orientation.w = float(math.cos(self.yaw / 2))
        m.pose.covariance[0] = m.pose.covariance[7] = 0.05
        m.pose.covariance[35] = 0.02
        for _ in range(5):
            m.header.stamp = self.get_clock().now().to_msg()
            self.pose_pub.publish(m)
            self.spin_until(lambda: False, 0.2, wall_guard=5.0)

    def reset(self):
        if not self.reset_cli.wait_for_service(timeout_sec=5.0):
            print("nav2_goal: /reset 服务不可用（桥接在跑吗？）", flush=True)
            return False
        fut = self.reset_cli.call_async(Trigger.Request())
        if not self.spin_until(lambda: fut.done(), 5.0, wall_guard=15.0):
            return False
        self.spin_until(
            lambda: math.hypot(self.x - args.spawn[0], self.y - args.spawn[1]) < 0.6,
            5.0, wall_guard=15.0)
        self.spin_until(lambda: False, 2.0, wall_guard=20.0)
        self.seed_amcl()
        return True


def main():
    rclpy.init()
    node = GoalSender()
    node.spin_until(lambda: node.t is not None, 10.0, wall_guard=20.0)
    if node.t is None:
        print("nav2_goal: 没有 /odom（桥接在跑吗？）", flush=True)
        return 2

    if args.reset:
        print(f"nav2_goal: /reset -> spawn {args.spawn}", flush=True)
        node.reset()

    if not node.cli.wait_for_server(timeout_sec=15.0):
        print("nav2_goal: /navigate_to_pose 不可用（Nav2 没起？先起 bringup）", flush=True)
        return 1

    goal = NavigateToPose.Goal()
    goal.pose = PoseStamped()
    goal.pose.header.frame_id = "map"
    goal.pose.header.stamp.sec = int(node.t)
    goal.pose.header.stamp.nanosec = int((node.t - int(node.t)) * 1e9)
    goal.pose.pose.position.x = float(args.x)
    goal.pose.pose.position.y = float(args.y)
    goal.pose.pose.orientation.z = float(math.sin(args.yaw / 2))
    goal.pose.pose.orientation.w = float(math.cos(args.yaw / 2))

    def feedback(msg):
        d = msg.feedback.distance_remaining
        if math.isfinite(d):
            node.fb = float(d)

    print(f"nav2_goal: 目标 ({args.x}, {args.y}) yaw={args.yaw}, 当前位置 "
          f"({node.x:.2f}, {node.y:.2f})", flush=True)
    send_fut = node.cli.send_goal_async(goal, feedback_callback=feedback)
    if not node.spin_until(lambda: send_fut.done(), 10.0, wall_guard=20.0):
        print("nav2_goal: 发送超时", flush=True)
        return 1
    gh = send_fut.result()
    if not gh.accepted:
        print("nav2_goal: 目标被拒绝", flush=True)
        return 1

    t0_sim = node.t
    w0 = time.time()
    last_print = 0.0
    res_fut = gh.get_result_async()
    while rclpy.ok() and not res_fut.done():
        rclpy.spin_once(node, timeout_sec=0.1)
        if time.time() - last_print > 2.0:
            last_print = time.time()
            print(f"  走行中: 剩余 {node.fb if node.fb is None else round(node.fb, 2)} m, "
                  f"位置 ({node.x:.2f}, {node.y:.2f})", flush=True)
        if node.t is not None and node.t - t0_sim > args.timeout:
            gh.cancel_goal_async()
            print(f"nav2_goal: 超时（>{args.timeout} 仿真秒），已取消", flush=True)
            return 1

    code = res_fut.result().status
    dist = math.hypot(node.x - args.x, node.y - args.y)
    print(f"nav2_goal: {STATUS_NAMES.get(code, f'status_{code}')} "
          f"仿真耗时 {node.t - t0_sim:.1f}s 墙钟 {time.time() - w0:.1f}s "
          f"终点 ({node.x:.2f}, {node.y:.2f}) 误差 {dist:.2f} m", flush=True)
    node.destroy_node()
    rclpy.shutdown()
    return 0 if code == GoalStatus.STATUS_SUCCEEDED else 1


if __name__ == "__main__":
    raise SystemExit(main())
