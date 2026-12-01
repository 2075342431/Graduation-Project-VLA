import json
import math
import os
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import rclpy
from geometry_msgs.msg import Twist
from rclpy.executors import SingleThreadedExecutor

from agri_task_runtime import TaskScore
from eval_vla import EvalVLA, load_tasks
from vla_policy_qwen import QwenPolicy, waypoint_lookahead

ROOT = Path(sys.argv[1])
LAYOUT = sys.argv[2]
OUT = ROOT / f"T1_{LAYOUT}"
OUT.mkdir(exist_ok=False)
PILOT = Path("data/qa/refined_orchard_retrain_3xIacmjL")
CKPTS = {arm: str(ROOT / f"T1_{arm}/last.pt") for arm in ("equal", "near")}
TASKS = Path("agri_scene_generator/generated") / LAYOUT / "tasks.json"
SCENE_ID = json.loads(TASKS.read_text())["scene_id"]
tasks = {task["name"]: task for task in load_tasks(TASKS)}
history = {row["run"]: row for row in json.loads((PILOT / "closed_loop/summary.json").read_text())}
instruction = history["lane03_shifted"]["instruction"]
if LAYOUT == "modern_orchard_refined_seed_42_final":
    cases = [
        ("lane03_regression", "lane_03_follow", "regression", history["lane03_shifted"]["spawn"]),
        ("lane03_new_start", "lane_03_follow", "unseen_start", [6.40, 14.68, -0.055]),
    ]
elif LAYOUT == "apple_orchard_seed_43":
    cases = [("seed43_lane02", "lane_02_follow", "unseen_layout", [3.30, 9.59, 0.055])]
else:
    raise SystemExit(LAYOUT)
plans = [(case, name, split, spawn, arm) for case, name, split, spawn in cases
         for arm in (("near", "equal") if split == "unseen_layout" else ("equal", "near"))]
(OUT / "protocol.json").write_text(json.dumps({
    "plans": plans, "checkpoints": CKPTS, "instruction": instruction,
    "checkpoint_selection": "fixed last epoch, before evaluation", "max_v": .40,
    "max_w": .40, "lookahead_m": .70, "control_hz": 10, "watchdog_hz": 30}, indent=2) + "\n")


class LoggedPolicy(QwenPolicy):
    log = None
    track_log = None

    def _waypoint_cmd(self):
        result = super()._waypoint_cmd()
        if self.track_log is not None and self.wps is not None:
            point, index, arc = waypoint_lookahead(self.wps, self.args.lookahead)
            self.track_log.write(json.dumps({"odom": self.latest_odom, "lookahead_xy": point.tolist(),
                "lookahead_index": index, "effective_arc_m": arc, "prediction_time_s": .5 * index,
                "raw_command": [float(value) for value in result], "stop_probability": self.stop_prob}, allow_nan=False) + "\n")
        return result

    def _infer(self):
        fresh = super()._infer()
        if fresh and self.log:
            predicted = self.wps.tolist()
            row = {"image_stamp": self.last_image_stamp, "odom": self.latest_odom,
                   "model_waypoints_xy": predicted, "tracked_waypoints_xy": self.wps.tolist(), "stop_probability": self.stop_prob,
                   "wall_inference_ms": self.infer_ms[-1]}
            self.log.write(json.dumps(row, allow_nan=False) + "\n")
        return fresh

def wait(ex, predicate, seconds):
    deadline = time.monotonic() + seconds
    while rclpy.ok() and time.monotonic() < deadline:
        ex.spin_once(timeout_sec=.04)
        if predicate():
            return True
    return False

def stop(policy):
    policy.set_instruction("")
    policy.cmd_pub.publish(Twist())

assert os.environ.get("ROS_DOMAIN_ID") == "161"
rclpy.init()
judge = EvalVLA(SimpleNamespace(oracle_goal=False))
ex = SingleThreadedExecutor()
ex.add_node(judge)
policy = None
results = []
try:
    def ready():
        return judge.odom and judge.physics.count(SCENE_ID, judge.sim_now()) is not None
    if not wait(ex, ready, 18):
        raise RuntimeError("直播果园里程计和 PhysX 流未就绪")
    topics = ("/odom", "/scan", "/camera/color/image_raw", "/agri/physics")
    if (any(judge.count_publishers(t) != 1 for t in topics)
            or judge.reset_pose_pub.get_subscription_count() != 1
            or judge.count_publishers("/cmd_vel")
            or judge.count_publishers("/task/instruction") != 1):
        raise RuntimeError("直播域内桥接或控制发布者数量不符合预期")
    args = SimpleNamespace(ckpt=CKPTS["equal"], device="cuda", no_vla=False, agri_observations=False,
                           topic="/cmd_vel", rate=10., cmd_rate=30., instruction="", goal=None,
                           vision_cte=False, row_follow=False, rule_v=.4,
                           row_gap=1.388, row_gain_y=1.5, row_gain_heading=1.,
                           stop_travel=0., cruise_v=0., max_v=.2, max_w=.4, lookahead=.7,
                           stop_dist=.5, stop_prob=.5, stop_hold=3, min_range=.35,
                           stale_s=2., smooth=.6, dry_run=False, verbose=False)
    policy = LoggedPolicy(args)
    assert policy.use_goal is False and policy.config["arch"] == "geomfusion"
    ex.add_node(policy)
    if not wait(ex, lambda: policy.latest_image is not None and policy.latest_odom is not None
                and policy.latest_scan is not None, 12):
        raise RuntimeError("模型相机或雷达输入未就绪")
    loaded = "equal"
    for case, task_name, split, spawn, arm in plans:
        name = f"{case}_{arm}"
        cap = .40
        if arm != loaded:
            state = torch.load(CKPTS[arm], map_location="cpu", weights_only=True)
            policy.model.load_state_dict(state["state_dict"])
            loaded = arm
        task = dict(tasks[task_name], instruction=instruction, spawn=spawn)
        stop(policy)
        if judge.count_publishers("/cmd_vel") != 1:
            raise RuntimeError("检测到其他控车发布者")
        spawn = task["spawn"]
        from std_msgs.msg import Float64MultiArray
        before = judge.sim_now()
        judge.reset_pose_pub.publish(Float64MultiArray(data=spawn))
        def spawned():
            t, x, y, yaw, v, w = judge.odom
            return (t >= before + .8 and math.dist((x, y), spawn[:2]) < .03
                    and abs(math.remainder(yaw - spawn[2], math.tau)) < .04 and abs(v) < .04
                    and judge.physics.count(SCENE_ID, t) is not None)
        if not wait(ex, spawned, 15):
            raise RuntimeError("未能稳定重置到通道入口")
        out = OUT / name
        out.mkdir()
        (out / "task.json").write_text(json.dumps(task, indent=2) + "\n")
        args.max_v = cap
        judge.traj = []
        judge.min_scan = float("inf")
        score = TaskScore(task)
        judge.run_score = score
        t0 = judge.sim_now()
        contact_start = judge.physics.count(SCENE_ID, t0)
        deadline = time.monotonic() + 450
        max_sim = 100
        lock_pose = None
        entered = False
        end = "wall_timeout"
        print(f"开始 {name} 仿真闭环，速度上限 {cap:.2f} m/s，起点 {spawn}", flush=True)
        last_report = -10
        with ((out / "predictions.jsonl").open("x", buffering=1) as log,
              (out / "tracking.jsonl").open("x", buffering=1) as track):
            policy.track_log = track
            policy.log = log
            policy.set_instruction(task["instruction"])
            while time.monotonic() < deadline and rclpy.ok():
                ex.spin_once(timeout_sec=.04)
                t, x, y, yaw, v, w = judge.odom
                s = t - t0
                dist = math.dist((x, y), score.center)
                entered = entered or dist <= score.radius
                contact = judge.physics.count(SCENE_ID, t)
                if contact is not None and contact != contact_start:
                    end = "physx_contact"
                    break
                if judge.count_publishers("/cmd_vel") != 1:
                    end = "publisher_conflict"
                    break
                if policy._front_min_range() < args.min_range:
                    end = "lidar_safety_stop"
                    break
                if policy.reached and lock_pose is None:
                    lock_pose = [s, x, y, v, dist]
                    print(f"模型触发 Stop，距地头目标 {dist:.2f} m", flush=True)
                if lock_pose is not None and s - lock_pose[0] >= 1.6:
                    end = "model_stop"
                    break
                if s >= last_report + 10:
                    print(f"sim {s:.1f}s x={x:.2f} y={y:.2f} v={v:.2f} stop={policy.stop_prob:.3f}", flush=True)
                    last_report = s
                if s >= max_sim:
                    end = "sim_timeout"
                    break
                if policy.latest_image_wall and time.time() - policy.latest_image_wall > 8:
                    end = "sensor_timeout"
                    break
            policy.log = None
            policy.track_log = None
        stop(policy)
        judge.run_score = None
        trace = np.asarray(judge.traj, dtype=np.float64)
        if trace.size == 0:
            raise RuntimeError("未录到里程计")
        last = trace[-1]
        x0 = spawn[0]
        cy = score.center[1]
        contact = judge.physics.count(SCENE_ID, judge.sim_now())
        first_predictions = [json.loads(row) for row in (out / "predictions.jsonl").read_text().splitlines()]
        moving = trace[:, 4] > .10
        result = {
            "checkpoint": CKPTS[arm], "scene_id": SCENE_ID, "instruction": task["instruction"],
            "run": name, "case": case, "split": split, "arm": arm,
            "task": task_name, "spawn": spawn, "max_v_mps": cap, "termination": end, "reference_length_m": math.dist(task["centerline"][0], score.center),
            "entered_goal_region": entered, "settled_at_goal": bool(score.success),
            "lock_before_entry": lock_pose is not None and lock_pose[4] > score.radius and not entered,
            "left_goal_after_entry": entered and math.dist(last[1:3], score.center) > score.radius,
            "goal_radius_m": score.radius, "goal_yaw_limit_deg": math.degrees(score.heading_limit),
            "success": bool(entered and score.success and end == "model_stop" and contact == contact_start),
            "duration_sim_s": float(last[0] - t0), "first_stop": lock_pose,
            "farthest_advance_m": float(np.max(trace[:, 1]) - x0),
            "final_pose": last[1:4].tolist(), "final_distance_m": math.dist(last[1:3], score.center),
            "speed_max_mps": float(np.max(trace[:, 4])),
            "speed_moving_median_mps": float(np.median(trace[moving, 4])) if moving.any() else None,
            "cte_mean_abs_m": float(np.mean(np.abs(trace[:, 2] - cy))),
            "cte_max_abs_m": float(np.max(np.abs(trace[:, 2] - cy))),
            "min_lidar_m": judge.min_scan if math.isfinite(judge.min_scan) else None,
            "physx_obstacle_contact": contact != contact_start if contact is not None else None,
            "prediction_frames": len(first_predictions),
            "peak_stop": max((r["stop_probability"] for r in first_predictions), default=None),
            "fallbacks": {"goal_coordinates": False, "row_follow": False, "speed_override": False,
                          "fixed_distance_stop": False},
        }
        with (out / "odometry.csv").open("x") as handle:
            np.savetxt(handle, trace, header="time,x,y,yaw,v,w", comments="", delimiter=",")
        (out / "summary.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
        tracking = [json.loads(row) for row in (out / "tracking.jsonl").read_text().splitlines()]
        if tracking:
            values = np.array([r["prediction_time_s"] for r in tracking])
            result["tracking_time_p05_p50_p95_s"] = np.quantile(values, [.05, .5, .95]).tolist()
            result["max_abs_yaw_deg"] = float(np.degrees(np.abs(trace[:, 3])).max())
        (out / "summary.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
        results.append(result)
        (OUT / "summary.json").write_text(json.dumps(results, indent=2, allow_nan=False) + "\n")
        print(json.dumps(result, ensure_ascii=False, allow_nan=False), flush=True)
        if cap != .60:
            print("本回合已结束，8 秒后启动下一次验收", flush=True)
            wait(ex, lambda: False, 8)
finally:
    if policy is not None and rclpy.ok():
        stop(policy)
        policy.destroy_node()
    judge.destroy_node()
    ex.shutdown()
    if rclpy.ok():
        rclpy.shutdown()
