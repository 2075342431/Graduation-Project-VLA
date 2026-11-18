"""Evaluate the trained VLA policy task-by-task (replaces Nav2 for control).

For each task: /reset -> publish instruction + goal -> wait until the policy
stops near the goal or times out. Records final error and the closest lidar
return seen during the run.

The policy node (scripts/vla_policy_qwen.sh) must already be running, and Nav2
must not be publishing /cmd_vel.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import math
import time
from pathlib import Path

import numpy as np
import rclpy
from geometry_msgs.msg import PoseStamped, PoseWithCovarianceStamped
from nav_msgs.msg import Odometry
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy, qos_profile_sensor_data
from sensor_msgs.msg import LaserScan
from std_msgs.msg import Float64MultiArray, String
from std_srvs.srv import Trigger


def yaw_from_quat(q):
    return math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))


def stamp_s(msg):
    return msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9


def load_tasks(path):
    cfg = json.loads(Path(path).read_text())
    tasks = []
    for raw in cfg.get("tasks", []):
        t = dict(raw)
        if "goal" in t:
            t["goal"] = [float(v) for v in t["goal"]]
        else:
            t["goal"] = [float(t["x"]), float(t["y"]), float(t.get("yaw", 0.0))]
        t.setdefault("name", f"task_{len(tasks)}")
        t.setdefault("instruction", t["name"])
        t.setdefault("instruction_zh", t["instruction"])
        t.setdefault("timeout_sim", float(cfg.get("timeout_sim", 90.0)))
        t.setdefault("spawn", list(cfg.get("spawn", [0.5, 0.5])))
        tasks.append(t)
    return tasks


class EvalVLA(Node):
    def __init__(self, args):
        super().__init__("eval_vla")
        self.args = args
        self.odom = None
        self.min_scan = float("inf")
        self.traj = []

        self.create_subscription(Odometry, "/odom", self.on_odom, 50)
        self.create_subscription(LaserScan, "/scan", self.on_scan, qos_profile_sensor_data)
        self.reset_cli = self.create_client(Trigger, "/reset")
        self.reset_pose_pub = self.create_publisher(Float64MultiArray, "/reset_pose", 10)
        self.pose_pub = self.create_publisher(PoseWithCovarianceStamped, "/initialpose", 10)
        self.instruction_pub = self.create_publisher(
            String, "/task/instruction",
            QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL,
                       reliability=ReliabilityPolicy.RELIABLE))
        self.goal_pub = self.create_publisher(PoseStamped, "/vla/goal", 10)

    def on_odom(self, m):
        p, q = m.pose.pose.position, m.pose.pose.orientation
        self.odom = (stamp_s(m), p.x, p.y, yaw_from_quat(q),
                     m.twist.twist.linear.x, m.twist.twist.angular.z)
        self.traj.append(self.odom)

    def on_scan(self, m):
        vals = np.asarray(m.ranges, dtype=np.float32)
        vals = vals[np.isfinite(vals) & (vals > 0)]
        if vals.size:
            self.min_scan = min(self.min_scan, float(vals.min()))

    def sim_now(self):
        return None if self.odom is None else self.odom[0]

    def spin_until(self, pred, timeout_sim=5.0, wall_guard=20.0):
        t0 = self.sim_now()
        w0 = time.time()
        while rclpy.ok():
            rclpy.spin_once(self, timeout_sec=0.05)
            if pred():
                return True
            if t0 is not None and self.sim_now() is not None and self.sim_now() - t0 > timeout_sim:
                return False
            if time.time() - w0 > wall_guard:
                return False
        return False

    def seed_amcl(self):
        _, x, y, yaw, _, _ = self.odom
        m = PoseWithCovarianceStamped()
        m.header.frame_id = "map"
        m.pose.pose.position.x = float(x)
        m.pose.pose.position.y = float(y)
        m.pose.pose.orientation.z = float(math.sin(yaw / 2))
        m.pose.pose.orientation.w = float(math.cos(yaw / 2))
        m.pose.covariance[0] = m.pose.covariance[7] = 0.05
        m.pose.covariance[35] = 0.02
        for _ in range(5):
            m.header.stamp = self.get_clock().now().to_msg()
            self.pose_pub.publish(m)
            self.spin_until(lambda: False, 0.2, wall_guard=8.0)

    def clear_instruction(self):
        self.instruction_pub.publish(String())

    def reset_and_seed(self, spawn):
        # 先让策略 idle，避免 reset 后旧指令继续驱动
        self.clear_instruction()
        spawn = list(spawn) + [0.0] * (3 - len(spawn))
        if self.reset_pose_pub.get_subscription_count() > 0:
            msg = Float64MultiArray()
            msg.data = [float(spawn[0]), float(spawn[1]), float(spawn[2])]
            for _ in range(3):
                self.reset_pose_pub.publish(msg)
                self.spin_until(lambda: False, 0.1, wall_guard=3.0)
        else:
            if not self.reset_cli.wait_for_service(timeout_sec=5.0):
                print("eval: /reset 不可用（桥接在跑吗？）", flush=True)
                return False
            fut = self.reset_cli.call_async(Trigger.Request())
            if not self.spin_until(lambda: fut.done(), 5.0, wall_guard=15.0):
                return False
        self.spin_until(
            lambda: self.odom is not None and
            math.hypot(self.odom[1] - spawn[0], self.odom[2] - spawn[1]) < 0.6,
            8.0, wall_guard=20.0)
        self.spin_until(lambda: False, 1.0, wall_guard=10.0)
        self.seed_amcl()
        self.spin_until(lambda: False, 1.0, wall_guard=10.0)
        return True

    def publish_task(self, task):
        s = String()
        s.data = task["instruction"]
        for _ in range(3):
            self.instruction_pub.publish(s)
            self.spin_until(lambda: False, 0.1, wall_guard=3.0)

        # 主实验不发布目标坐标；只有 --oracle-goal 的上界消融才发。
        if not self.args.oracle_goal:
            return
        g = PoseStamped()
        g.header.frame_id = "map"
        g.pose.position.x = float(task["goal"][0])
        g.pose.position.y = float(task["goal"][1])
        g.pose.orientation.z = float(math.sin(task["goal"][2] / 2))
        g.pose.orientation.w = float(math.cos(task["goal"][2] / 2))
        for _ in range(5):
            g.header.stamp = self.get_clock().now().to_msg()
            self.goal_pub.publish(g)
            self.spin_until(lambda: False, 0.2, wall_guard=5.0)

    def stop_by_goal_here(self):
        if not self.args.oracle_goal:
            self.clear_instruction()
            return
        g = PoseStamped()
        g.header.frame_id = "map"
        g.pose.position.x = float(self.odom[1])
        g.pose.position.y = float(self.odom[2])
        g.pose.orientation.w = 1.0
        for _ in range(3):
            g.header.stamp = self.get_clock().now().to_msg()
            self.goal_pub.publish(g)
            self.spin_until(lambda: False, 0.1, wall_guard=3.0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", default="configs/tasks/orchard_approach.json")
    ap.add_argument("--out", default="data/eval_vla")
    ap.add_argument("--timeout", type=float, default=0.0, help="0=用任务文件")
    ap.add_argument("--success-dist", type=float, default=0.5)
    ap.add_argument("--collision-dist", type=float, default=0.30)
    ap.add_argument("--stop-speed", type=float, default=0.05,
                    help="判定停稳的最大线速度 m/s")
    ap.add_argument("--oracle-goal", action="store_true",
                    help="上界消融：向策略发布 /vla/goal（主实验默认关闭）")
    ap.add_argument("--split", default="", help="只评测指定 split")
    ap.add_argument("--layout", default="", help="只评测指定 layout_id")
    ap.add_argument("--lighting", default="", help="覆盖记录用 lighting_id")
    args = ap.parse_args()

    tasks = load_tasks(args.tasks)
    if args.split:
        tasks = [t for t in tasks if t.get("split", "") == args.split]
    if args.layout:
        tasks = [t for t in tasks if t.get("layout_id", "") == args.layout]
    if args.lighting:
        for t in tasks:
            t["lighting_id"] = args.lighting
    if not tasks:
        raise SystemExit("no tasks after filtering")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    rclpy.init()
    node = EvalVLA(args)
    if not node.spin_until(lambda: node.odom is not None, 10.0, wall_guard=30.0):
        print("eval: 没有 /odom（桥接在跑吗？）", flush=True)
        return 2

    results = []
    for task in tasks:
        timeout = args.timeout or task["timeout_sim"]
        print(f"\neval: ==== {task['name']} -> {task['goal'][:2]} "
              f"(timeout {timeout:.0f} 仿真秒) ====", flush=True)
        if not node.reset_and_seed(task["spawn"]):
            results.append({"task": task["name"], "success": False, "error": "reset_failed"})
            continue
        node.min_scan = float("inf")
        node.traj = []
        node.publish_task(task)

        t0 = node.sim_now()
        w0 = time.time()
        final_dist = None
        final_speed = None
        while rclpy.ok():
            rclpy.spin_once(node, timeout_sec=0.1)
            final_dist = math.hypot(node.odom[1] - task["goal"][0],
                                    node.odom[2] - task["goal"][1])
            final_speed = abs(node.odom[4])
            # 停稳才算成功：到点但高速冲过不算
            if final_dist < args.success_dist and final_speed < args.stop_speed:
                break
            if node.sim_now() is not None and t0 is not None and node.sim_now() - t0 > timeout:
                break
            if time.time() - w0 > timeout * 5.0 + 60.0:
                break
        dur = (node.sim_now() or 0.0) - (t0 or 0.0)
        stopped = final_speed is not None and final_speed < args.stop_speed
        success = (final_dist is not None and final_dist < args.success_dist
                   and stopped)
        collided = node.min_scan < args.collision_dist
        print(f"eval: final dist {final_dist:.2f} m, speed {final_speed:.2f} m/s, "
              f"sim {dur:.1f}s, min_scan {node.min_scan:.2f} m, success={success}",
              flush=True)
        results.append({
            "task": task["name"], "instruction": task["instruction"],
            "goal": task["goal"], "success": bool(success),
            "final_dist": float(final_dist), "final_speed": float(final_speed),
            "stopped": bool(stopped), "duration_sim": float(dur),
            "min_scan": float(node.min_scan), "collided": bool(collided),
            "scene": task.get("scene", ""),
            "layout_id": task.get("layout_id", ""),
            "layout_seed": task.get("layout_seed", -1),
            "lighting_id": task.get("lighting_id", ""),
            "split": task.get("split", ""),
            "trajectory_id": task.get("trajectory_id", task["name"]),
            "instruction_template_id": task.get("instruction_template_id", ""),
            "target": task.get("target", ""),
            "spawn": task.get("spawn", []),
            "centerline": task.get("centerline", []),
            "stop_zone": task.get("stop_zone", {}),
            "traj": [[round(float(v), 4) for v in row] for row in node.traj],
        })
        if not success:
            node.stop_by_goal_here()
        node.clear_instruction()
        node.spin_until(lambda: False, 1.0, wall_guard=10.0)

    stamp = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    path = out / f"eval_{stamp}.json"
    path.write_text(json.dumps({"results": results}, indent=2, ensure_ascii=False))
    n_ok = sum(r.get("success", False) for r in results)
    print(f"\neval: {n_ok}/{len(results)} succeeded -> {path}", flush=True)
    node.destroy_node()
    rclpy.shutdown()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
