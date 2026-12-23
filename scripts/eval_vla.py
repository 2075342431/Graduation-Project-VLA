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

from agri_task_runtime import REFINED_V2, PhysicsMonitor, TaskScore, agri_tasks
from episode_start import EpisodeStart, POLICY_IDLE, POLICY_SAFETY_STOP, offset_spawn
from vla.data.artifacts import file_sha256


def yaw_from_quat(q):
    return math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))


def stamp_s(msg):
    return msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9


def path_errors(centerline, x, y, yaw):
    """最近路径段的有符号横向误差（左正）与航向误差。"""
    pts = [(float(px), float(py)) for px, py in centerline]
    best = (float("inf"), 0.0, 0.0)
    for (x0, y0), (x1, y1) in zip(pts[:-1], pts[1:]):
        dx, dy = x1 - x0, y1 - y0
        d2 = dx * dx + dy * dy
        if d2 < 1e-9:
            continue
        a = max(0.0, min(1.0, ((x - x0) * dx + (y - y0) * dy) / d2))
        px, py = x0 + a * dx, y0 + a * dy
        dist = math.hypot(x - px, y - py)
        if dist < best[0]:
            seg_yaw = math.atan2(dy, dx)
            cte = -(x - px) * math.sin(seg_yaw) + (y - py) * math.cos(seg_yaw)
            heading = (yaw - seg_yaw + math.pi) % (2.0 * math.pi) - math.pi
            best = (dist, cte, heading)
    return best


def recovery_metrics(rec):
    """rec: [(t, cte, heading, traveled_m)] after task start.

    回正指标：初始误差、首次 |CTE|<5 cm 的时间/路程、末端误差、超调。
    """
    if not rec:
        return {}
    cte = np.asarray([r[1] for r in rec], dtype=np.float64)
    head = np.asarray([r[2] for r in rec], dtype=np.float64)
    t = np.asarray([r[0] for r in rec], dtype=np.float64)
    cte0 = float(cte[0])
    head0 = float(head[0])
    sign = 1.0 if cte0 >= 0 else -1.0
    hsign = 1.0 if head0 >= 0 else -1.0
    ok = np.abs(cte) <= 0.05
    hok = np.abs(head) <= 0.05
    rec_idx = int(np.argmax(ok)) if ok.any() else -1
    hrec_idx = int(np.argmax(hok)) if hok.any() else -1
    tail_n = max(1, int(round(len(cte) * 0.2)))
    overshoot = float(np.max(-sign * cte)) if cte0 != 0 else 0.0
    head_overshoot = float(np.max(-hsign * head)) if head0 != 0 else 0.0
    return {
        "cte_init": cte0,
        "heading_init": head0,
        "cte_final": float(cte[-1]),
        "heading_final": float(head[-1]),
        "cte_mae": float(np.mean(np.abs(cte))),
        "cte_rms": float(np.sqrt(np.mean(cte ** 2))),
        "cte_settled": float(np.mean(np.abs(cte[-tail_n:]))),
        "heading_mae": float(np.mean(np.abs(head))),
        "heading_settled": float(np.mean(np.abs(head[-tail_n:]))),
        "overshoot": max(0.0, overshoot),
        "heading_overshoot": max(0.0, head_overshoot),
        "recover_time_s": max(0.0, float(t[rec_idx] - t[0])) if rec_idx >= 0 else None,
        "recover_dist_m": float(rec[rec_idx][3]) if rec_idx >= 0 else None,
        "recovered": bool(rec_idx >= 0),
        "heading_recover_time_s": (max(0.0, float(t[hrec_idx] - t[0]))
                                   if hrec_idx >= 0 else None),
        "heading_recover_dist_m": float(rec[hrec_idx][3]) if hrec_idx >= 0 else None,
        "heading_recovered": bool(hrec_idx >= 0),
    }


def load_tasks(path):
    cfg = json.loads(Path(path).read_text())
    generated = agri_tasks(path, cfg)
    if generated is not None:
        return generated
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
        self.run_centerline = []
        self.rec = []
        self.rec_traveled = 0.0
        self.physics = PhysicsMonitor()
        self.run_score = None
        self.front_emergency = False
        self.terminal_parking = None
        self.create_subscription(String, "/agri/physics", self.physics.receive, 20)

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
        self.episode_start = None
        self.policy_idle = None
        self.policy_safety = None
        self.create_subscription(String, POLICY_SAFETY_STOP, self.on_policy_safety, 10)

    def on_policy_safety(self, message):
        event = json.loads(message.data)
        if self.episode_start is not None:
            if event["token"] == self.episode_start.token:
                self.policy_safety = event

    def idle_policy(self):
        self.clear_instruction()
        if self.policy_idle is None:
            self.policy_idle = self.create_client(Trigger, POLICY_IDLE)
        if not self.policy_idle.wait_for_service(timeout_sec=6):
            return None
        result = self.policy_idle.call_async(Trigger.Request())
        if not self.spin_until(result.done, 4, wall_guard=12) or not result.result().success:
            return None
        return json.loads(result.result().message)

    def confirm_start(self, task):
        if self.episode_start is None:
            self.episode_start = EpisodeStart(self)
        self.run_centerline = []
        self.run_score = None
        self.rec = []
        self.rec_traveled = 0.0
        artifact = self.idle_policy()
        if artifact is None:
            return "policy_idle_not_confirmed", None
        if artifact["mode"] != "vla" and not self.args.allow_rule_policy:
            return "not_a_vla_policy", artifact
        if artifact.get("legacy") and not self.args.legacy_artifacts:
            return "legacy_checkpoint_requires_opt_in", artifact
        if (self.args.checkpoint_manifest_sha256
                and artifact.get("manifest_sha256") != self.args.checkpoint_manifest_sha256):
            return "checkpoint_manifest_mismatch", artifact
        target = offset_spawn(task["spawn"], self.args.lateral_offset, self.args.yaw_offset)
        return self.episode_start.confirm(task, target, lambda: self.odom), artifact

    def on_odom(self, m):
        p, q = m.pose.pose.position, m.pose.pose.orientation
        self.odom = (stamp_s(m), p.x, p.y, yaw_from_quat(q),
                     m.twist.twist.linear.x, m.twist.twist.angular.z)
        self.traj.append(self.odom)
        if self.run_score is not None:
            self.run_score.update(self.odom)
        if self.terminal_parking is not None:
            self.terminal_parking.update(self.odom)
        if self.run_centerline:
            if len(self.traj) >= 2:
                prev = self.traj[-2]
                self.rec_traveled += math.hypot(p.x - prev[1], p.y - prev[2])
            _, cte, heading = path_errors(self.run_centerline, p.x, p.y,
                                          self.odom[3])
            self.rec.append((self.odom[0], cte, heading, self.rec_traveled))

    def on_scan(self, m):
        vals = np.asarray(m.ranges, dtype=np.float32)
        if self.run_score is not None:
            safety_front = self.run_score.task.get("acceptance", {}).get("safety_front_m")
            if safety_front is not None:
                angles = m.angle_min + np.arange(vals.size) * m.angle_increment
                front = vals[np.isfinite(vals) & (vals > 0) & (np.abs(angles) <= math.radians(20))]
                self.front_emergency |= bool(front.size and front.min() < safety_front)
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

    def reset_and_seed(self, spawn, strict=False):
        # 先让策略 idle，避免 reset 后旧指令继续驱动
        self.clear_instruction()
        self.run_centerline = []
        self.rec = []
        self.rec_traveled = 0.0
        spawn = list(spawn) + [0.0] * (3 - len(spawn))
        # 回正评测：在生成位姿基础上叠加横向/航向偏移
        spawn[0] += -math.sin(spawn[2]) * self.args.lateral_offset
        spawn[1] += math.cos(spawn[2]) * self.args.lateral_offset
        spawn[2] += self.args.yaw_offset
        # 桥接始终订阅 /reset_pose；不要再按订阅计数选分支（发现延迟会误判成服务分支）
        msg = Float64MultiArray()
        msg.data = [float(spawn[0]), float(spawn[1]), float(spawn[2])]
        for _ in range(3):
            self.reset_pose_pub.publish(msg)
            self.spin_until(lambda: False, 0.1, wall_guard=3.0)
        arrived = self.spin_until(
            lambda: self.odom is not None and
            math.hypot(self.odom[1] - spawn[0], self.odom[2] - spawn[1]) < 0.6,
            8.0, wall_guard=20.0)
        if not arrived:
            print("eval: /reset_pose 未生效，改用 /reset 服务", flush=True)
            if not self.reset_cli.wait_for_service(timeout_sec=5.0):
                print("eval: /reset 不可用（桥接在跑吗？）", flush=True)
                return False
            fut = self.reset_cli.call_async(Trigger.Request())
            if not self.spin_until(lambda: fut.done(), 5.0, wall_guard=15.0):
                return False
            arrived = self.spin_until(
                lambda: self.odom is not None and
                math.hypot(self.odom[1] - spawn[0], self.odom[2] - spawn[1]) < 0.6,
                8.0, wall_guard=20.0)
            if strict and not arrived:
                return False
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
    ap.add_argument("--task-name", action="append", help="按给定顺序评测任务，可重复指定")
    ap.add_argument("--out", default="data/eval_vla")
    ap.add_argument("--timeout", type=float, default=0.0, help="0=用任务文件")
    ap.add_argument("--success-dist", type=float, default=0.5)
    ap.add_argument("--collision-dist", type=float, default=0.30)
    ap.add_argument("--stop-speed", type=float, default=0.05,
                    help="判定停稳的最大线速度 m/s")
    ap.add_argument("--legacy-artifacts", action="store_true", help="显式评测历史 checkpoint")
    ap.add_argument("--checkpoint-manifest-sha256", help="指定本次评测期望的训练清单摘要")
    ap.add_argument("--allow-rule-policy", action="store_true", help="允许 V2 规则闭环，仅作集成测试")
    ap.add_argument("--oracle-goal", action="store_true",
                    help="上界消融：向策略发布 /vla/goal（主实验默认关闭）")
    ap.add_argument("--split", default="", help="只评测指定 split")
    ap.add_argument("--layout", default="", help="只评测指定 layout_id")
    ap.add_argument("--task-type", default="", help="只评测指定 task_type")
    ap.add_argument("--max-tasks", type=int, default=0, help="过滤后只跑前 N 个任务")
    ap.add_argument("--lighting", default="", help="覆盖记录用 lighting_id")
    ap.add_argument("--lateral-offset", type=float, default=0.0,
                    help="重置时横向偏移 m（左正），用于回正评测")
    ap.add_argument("--yaw-offset", type=float, default=0.0,
                    help="重置时航向偏移 rad")
    args = ap.parse_args()

    tasks = load_tasks(args.tasks)
    if args.task_name:
        by_name = {task["name"]: task for task in tasks}
        unknown = set(args.task_name) - by_name.keys()
        if unknown:
            ap.error(f"未知任务 {sorted(unknown)}")
        tasks = [by_name[name] for name in args.task_name]
    if any(task.get("scene_id") for task in tasks) and (args.oracle_goal or args.lighting):
        ap.error("AgriGen 评测使用场景固有光照，策略只接收语言指令和传感器观测")
    if args.split:
        tasks = [t for t in tasks if t.get("split", "") == args.split]
    if args.layout:
        tasks = [t for t in tasks if t.get("layout_id", "") == args.layout]
    if args.task_type:
        tasks = [t for t in tasks if t.get("task_type", "") == args.task_type]
    if args.max_tasks:
        tasks = tasks[:args.max_tasks]
    if args.lighting:
        for t in tasks:
            t["lighting_id"] = args.lighting
    if not tasks:
        raise SystemExit("no tasks after filtering")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    rclpy.init()
    node = EvalVLA(args)
    results = []
    has_odom = node.spin_until(lambda: node.odom is not None, 10.0, wall_guard=30.0)
    if not has_odom and not any(t.get("task_protocol") == REFINED_V2 for t in tasks):
        print("eval: 没有 /odom（桥接在跑吗？）", flush=True)
        return 2

    for task in tasks:
        timeout = args.timeout or task["timeout_sim"]
        print(f"\neval: ==== {task['name']} -> {task['goal'][:2]} "
              f"(timeout {timeout:.0f} 仿真秒) ====", flush=True)
        versioned = task.get("task_protocol") == REFINED_V2
        artifact = None
        if versioned:
            reason, artifact = node.confirm_start(task) if has_odom else ("no_initial_odom", None)
            if reason:
                results.append({"task": task["name"], "success": False, "task_protocol": REFINED_V2,
                                "initialization_failed": True, "error": reason, "policy_artifact": artifact})
                continue
        elif not node.reset_and_seed(task["spawn"], strict=bool(task.get("scene_id"))):
            results.append({"task": task["name"], "success": False, "error": "reset_failed"})
            continue
        node.min_scan = float("inf")
        node.front_emergency = False
        node.policy_safety = None
        node.traj = []
        score = TaskScore(task) if task.get("scene_id") else None
        contact_start = None
        if score:
            ready = node.spin_until(lambda: node.physics.count(task["scene_id"], node.sim_now()) is not None,
                                    2.0, wall_guard=5.0)
            if not ready:
                failure = {"task": task["name"], "success": False, "error": "physics_scene_mismatch"}
                if versioned:
                    failure.update(task_protocol=REFINED_V2, initialization_failed=True,
                                   policy_artifact=artifact)
                results.append(failure)
                continue
            contact_start = node.physics.count(task["scene_id"], node.sim_now())
            node.run_score = score
            node.run_centerline = task.get("centerline", [])
        start_stamp = node.sim_now()
        node.publish_task(task)
        if not score:
            node.rec = []
            node.rec_traveled = 0.0
            node.run_centerline = task.get("centerline", [])

        t0 = start_stamp if versioned else node.sim_now()
        w0 = time.time()
        final_dist = None
        final_speed = None
        while rclpy.ok():
            rclpy.spin_once(node, timeout_sec=0.1)
            final_dist = math.hypot(node.odom[1] - task["goal"][0],
                                    node.odom[2] - task["goal"][1])
            final_speed = abs(node.odom[4])
            # 停稳才算成功：到点但高速冲过不算
            contacts = node.physics.count(task["scene_id"], node.sim_now()) if score else None
            if score and (score.success or node.front_emergency or node.policy_safety is not None or
                          (contacts is not None and contacts != contact_start)):
                break
            if not score and final_dist < args.success_dist and final_speed < args.stop_speed:
                break
            if node.sim_now() is not None and t0 is not None and node.sim_now() - t0 > timeout:
                break
            if time.time() - w0 > timeout * 5.0 + 60.0:
                break
        dur = (node.sim_now() or 0.0) - (t0 or 0.0)
        end_stamp = node.sim_now()
        park_task = versioned and task.get("baseline_task") == "T3"
        if versioned:
            node.run_score = None
            node.terminal_parking = score.parking if park_task else None
            idle_confirmed = node.idle_policy() is not None
        stopped = final_speed is not None and final_speed < args.stop_speed
        success = (final_dist is not None and final_dist < args.success_dist
                   and stopped)
        lidar_near = node.min_scan < args.collision_dist
        collision = None
        score_details = {}
        if score:
            # 接触与里程计来自不同 ROS 话题，等到当前物理步的接触计数。
            node.run_score = None
            node.spin_until(lambda: node.physics.sample is not None
                            and node.physics.sample["stamp"] >= end_stamp, 0.5, wall_guard=2.0)
            end_count = node.physics.count(task["scene_id"], node.sim_now())
            collision = None if end_count is None else end_count != contact_start
            success = score.success and collision is False and not node.front_emergency
            final_dist = score.error
            stopped = final_speed is not None and final_speed <= score.speed_limit
            score_details = {
                "scene_id": task["scene_id"], "base_layout_id": task["base_layout_id"],
                "plant_id": task.get("plant_id"), "parking_zone_id": task.get("parking_zone_id"),
                "stopped_plant_id": score.stopped_plant_id, "obstacle_contact": collision,
                "wrong_object": (score.stopped_plant_id is not None
                                 and score.stopped_plant_id != task.get("plant_id")),
                "cte_mean_abs": (float(np.mean([abs(row[1]) for row in node.rec]))
                                 if node.rec else None),
            }
            if versioned:
                task_reached = score.success
                parking_maintained = None
                if park_task and task_reached and idle_confirmed:
                    hold_until = end_stamp + 0.5
                    node.spin_until(lambda: node.sim_now() is not None and node.sim_now() >= hold_until,
                                    1.5, wall_guard=6)
                    parking_maintained = (node.sim_now() >= hold_until
                                          and score.parking.duration > 0
                                          and score.parking.start <= end_stamp)
                    success = success and parking_maintained
                safety_stop = node.front_emergency or node.policy_safety is not None or collision is True
                success = success and idle_confirmed and not safety_stop
                score_details.update(task_protocol=REFINED_V2, policy_artifact=artifact,
                                     task_reached=task_reached, safety_stop=safety_stop,
                                     policy_safety_event=node.policy_safety,
                                     stop_intent=task.get("baseline_task") != "T2",
                                     idle_confirmed=idle_confirmed, parking_maintained=parking_maintained,
                                     termination_reason=("safety_stop" if safety_stop else
                                         "idle_confirmation_failed" if not idle_confirmed else
                                         "parking_hold_failed" if park_task and task_reached and not parking_maintained else
                                         "contact_stream_missing" if collision is None else
                                         "task_completed" if task_reached else "timeout"))
                if park_task:
                    score_details["first_parked_sim"] = score.parking.first_success
            if score.branch:
                score_details["branch_progress_m"] = score.branch_progress
            if "safety_front_m" in task.get("acceptance", {}):
                score_details["front_emergency"] = node.front_emergency
        metrics = recovery_metrics(node.rec)
        print(f"eval: final dist {final_dist:.2f} m, speed {final_speed:.2f} m/s, "
              f"sim {dur:.1f}s, min_scan {node.min_scan:.2f} m, success={success}",
              flush=True)
        if metrics:
            rt = metrics.get("recover_time_s")
            ht = metrics.get("heading_recover_time_s")
            print(f"eval: CTE {metrics['cte_init']:+.3f} -> {metrics['cte_final']:+.3f} m, "
                  f"recover {'--' if rt is None else f'{rt:.1f}s'}, "
                  f"overshoot {metrics['overshoot']:.3f} m; "
                  f"heading {metrics['heading_init']:+.3f} -> "
                  f"{metrics['heading_final']:+.3f} rad, "
                  f"recover {'--' if ht is None else f'{ht:.1f}s'}", flush=True)
        results.append({
            "task": task["name"], "instruction": task["instruction"],
            "goal": task["goal"], "success": bool(success),
            "lateral_offset": float(args.lateral_offset),
            "yaw_offset": float(args.yaw_offset),
            **metrics,
            "final_dist": float(final_dist), "final_speed": float(final_speed),
            "stopped": bool(stopped), "duration_sim": float(dur),
            "min_scan": float(node.min_scan), "lidar_near": bool(lidar_near),
            "collided": collision if score else bool(lidar_near),
            **score_details,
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
        node.terminal_parking = None
        if not success and not versioned:
            node.stop_by_goal_here()
        node.clear_instruction()
        node.spin_until(lambda: False, 1.0, wall_guard=10.0)

    stamp = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    path = out / f"eval_{stamp}.json"
    report = {"results": results}
    if any(t.get("task_protocol") == REFINED_V2 for t in tasks):
        init_failures = sum(bool(r.get("initialization_failed")) for r in results)
        report.update(task_protocol=REFINED_V2, initialization_failures=init_failures,
                      completed_initialization=len(results) - init_failures,
                      tasks_sha256=file_sha256(args.tasks),
                      metadata_sha256=file_sha256(Path(args.tasks).with_name("metadata.json")))
    path.write_text(json.dumps(report, indent=2, ensure_ascii=False))
    n_ok = sum(r.get("success", False) for r in results)
    print(f"\neval: {n_ok}/{len(results)} succeeded -> {path}", flush=True)
    node.destroy_node()
    rclpy.shutdown()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
