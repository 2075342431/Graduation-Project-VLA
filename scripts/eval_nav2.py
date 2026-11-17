"""阶段 3：Nav2 固定任务集评测。

对每个任务：调 /reset 回出生点 -> 发 NavigateToPose -> 记录成功/仿真耗时/路径长度/终点误差。
结果写入 data/eval_<时间戳>.json，并打印汇总表。

用法（scripts/eval_nav2.sh 提供 ROS 环境；Nav2 必须已运行）：
    scripts/eval_nav2.sh --tasks configs/tasks/baseline_tasks.json
    scripts/eval_nav2.sh --no-reset          # 不重置，连续跑
"""

import argparse
import json
import math
import os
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
parser.add_argument("--tasks", default="configs/tasks/baseline_tasks.json")
parser.add_argument("--out", default="", help="结果 JSON 路径，默认 data/eval_<时间戳>.json")
parser.add_argument("--no-reset", action="store_true", help="任务之间不调 /reset")
parser.add_argument("--timeout", type=float, default=0.0, help="覆盖任务超时（仿真秒）")
args = parser.parse_args()


class Eval(Node):
    def __init__(self):
        super().__init__("nav2_eval")
        self.t = None
        self.x = self.y = self.yaw = None
        self.path_len = 0.0
        self.last_xy = None
        self.create_subscription(Odometry, "/odom", self.on_odom, 10)
        self.cli = ActionClient(self, NavigateToPose, "/navigate_to_pose")
        self.reset_cli = self.create_client(Trigger, "/reset")
        self.pose_pub = self.create_publisher(PoseWithCovarianceStamped, "/initialpose", 10)
        self.last_feedback = None
        self.amcl_xy = None
        self.create_subscription(PoseWithCovarianceStamped, "/amcl_pose", self.on_amcl, 10)

    def on_amcl(self, m: PoseWithCovarianceStamped):
        self.amcl_xy = (m.pose.pose.position.x, m.pose.pose.position.y)

    def on_odom(self, m: Odometry):
        self.t = m.header.stamp.sec + m.header.stamp.nanosec * 1e-9
        p = m.pose.pose
        x, y = p.position.x, p.position.y
        q = p.orientation
        self.yaw = math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))
        if self.last_xy is not None and self.path_len is not None:
            self.path_len += math.hypot(x - self.last_xy[0], y - self.last_xy[1])
        self.x, self.y = x, y
        self.last_xy = (x, y)

    def spin_until(self, pred, timeout_sim, wall_guard=180.0):
        t_start_sim = self.t
        t_start_wall = time.time()
        while rclpy.ok():
            rclpy.spin_once(self, timeout_sec=0.05)
            if pred():
                return True
            if (self.t is not None and t_start_sim is not None
                    and self.t - t_start_sim > timeout_sim):
                return False
            if time.time() - t_start_wall > wall_guard:
                return False
        return False

    def seed_amcl(self):
        # map 系 = 世界系（建图时 map->odom≈单位阵），直接把真值位姿喂给 AMCL，
        # 避免直走廊里 AMCL 沿轴向混叠（见 configs/nav2/nav2_warehouse.yaml 的 alpha 说明）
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

    def reset(self, spawn, settle_dist=0.6):
        if not self.reset_cli.wait_for_service(timeout_sec=5.0):
            print("eval: /reset 服务不可用（桥接是旧版本？）", flush=True)
            return False
        fut = self.reset_cli.call_async(Trigger.Request())
        if not self.spin_until(lambda: fut.done(), 5.0, wall_guard=15.0):
            return False
        self.spin_until(lambda: math.hypot(self.x - spawn[0], self.y - spawn[1]) < settle_dist,
                        5.0, wall_guard=15.0)
        self.spin_until(lambda: False, 2.0, wall_guard=20.0)  # 留出 AMCL 收敛时间
        self.seed_amcl()
        self.spin_until(lambda: False, 1.0, wall_guard=10.0)
        return True

    def goto(self, x, y, yaw, timeout_sim):
        if not self.cli.wait_for_server(timeout_sec=10.0):
            print("eval: /navigate_to_pose 不可用（Nav2 没起？）", flush=True)
            return None
        goal = NavigateToPose.Goal()
        goal.pose = PoseStamped()
        goal.pose.header.frame_id = "map"
        sec = int(self.t)
        goal.pose.header.stamp.sec = sec
        goal.pose.header.stamp.nanosec = int((self.t - sec) * 1e9)
        goal.pose.pose.position.x = float(x)
        goal.pose.pose.position.y = float(y)
        goal.pose.pose.orientation.z = float(math.sin(yaw / 2))
        goal.pose.pose.orientation.w = float(math.cos(yaw / 2))

        self.path_len = 0.0
        self.last_xy = (self.x, self.y)
        self.last_feedback = None

        def feedback(msg):
            d = msg.feedback.distance_remaining
            if math.isfinite(d):
                self.last_feedback = float(d)

        t0_sim = self.t
        wall0 = time.time()
        send_fut = self.cli.send_goal_async(goal, feedback_callback=feedback)
        if not self.spin_until(lambda: send_fut.done(), 10.0, wall_guard=20.0):
            return {"status": "send_timeout"}
        gh = send_fut.result()
        if not gh.accepted:
            return {"status": "rejected"}
        res_fut = gh.get_result_async()
        ok = self.spin_until(lambda: res_fut.done(), timeout_sim, wall_guard=timeout_sim * 6 + 60)
        if not ok:
            gh.cancel_goal_async()
            return {"status": "timeout", "sim_duration": self.t - t0_sim,
                    "wall_duration": time.time() - wall0, "path_len": self.path_len}
        code = res_fut.result().status
        names = {GoalStatus.STATUS_SUCCEEDED: "succeeded", GoalStatus.STATUS_ABORTED: "aborted",
                 GoalStatus.STATUS_CANCELED: "canceled"}
        return {"status": names.get(code, f"status_{code}"),
                "sim_duration": self.t - t0_sim, "wall_duration": time.time() - wall0,
                "path_len": self.path_len}


def main():
    with open(args.tasks) as f:
        cfg = json.load(f)
    tasks = cfg["tasks"]
    timeout_sim = args.timeout or cfg.get("timeout_sim", 180.0)
    spawn = cfg.get("spawn", [-0.46, -8.0])

    rclpy.init()
    node = Eval()
    node.spin_until(lambda: node.t is not None, 10.0, wall_guard=20.0)
    if node.t is None:
        print("eval: 没有 /odom")
        return 2

    out_path = args.out or os.path.join(
        "data", time.strftime("eval_%Y%m%d_%H%M%S.json"))
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)

    results = []
    for i, task in enumerate(tasks, 1):
        name = task.get("name", f"task_{i}")
        print(f"\n=== [{i}/{len(tasks)}] {name} -> ({task['x']}, {task['y']}) ===", flush=True)
        if not args.no_reset:
            node.reset(spawn)
        r = node.goto(task["x"], task["y"], task.get("yaw", 0.0), timeout_sim)
        if r is None:
            r = {"status": "unavailable"}
        r.update({"name": name, "goal": [task["x"], task["y"]],
                  "final": [round(node.x, 3), round(node.y, 3)],
                  "dist_to_goal": round(math.hypot(node.x - task["x"], node.y - task["y"]), 3),
                  "distance_remaining_last": node.last_feedback})
        if node.amcl_xy is not None:
            r["amcl_err"] = round(math.hypot(node.amcl_xy[0] - node.x, node.amcl_xy[1] - node.y), 3)
        r["success"] = r.get("status") == "succeeded"
        results.append(r)
        for k in ("sim_duration", "wall_duration", "path_len"):
            if isinstance(r.get(k), float):
                r[k] = round(r[k], 2)
        print(f"    status={r['status']} success={r['success']} "
              f"sim={r.get('sim_duration')}s wall={r.get('wall_duration')}s "
              f"path={r.get('path_len')}m dist_to_goal={r['dist_to_goal']}m "
              f"amcl_err={r.get('amcl_err')}m", flush=True)

    n_ok = sum(1 for r in results if r["success"])
    summary = {"tasks_file": args.tasks, "timeout_sim": timeout_sim,
               "n_tasks": len(results), "n_success": n_ok,
               "success_rate": round(n_ok / len(results), 3), "results": results}
    with open(out_path, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\n=== summary: {n_ok}/{len(results)} succeeded -> {out_path} ===", flush=True)
    node.destroy_node()
    rclpy.shutdown()
    return 0 if n_ok == len(results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
