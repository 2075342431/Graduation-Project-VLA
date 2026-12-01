"""Isolated orchard rollout with lossless observations and optional live expert handoff."""

import argparse
import json
import math
import os
import time
from pathlib import Path
from types import SimpleNamespace

import h5py
import numpy as np
import rclpy
import torch
from geometry_msgs.msg import Twist
from PIL import Image

from capture_field_diagnostics import Capture, pose, stamp
from fit_orchard_stop_pilot import PROMPTS, observation, side
from orchard_condition_head import Head, tensors
from vla.backbones.qwen3vl import Qwen3VLBackbone
from vla_policy_qwen import QwenPolicy, waypoint_lookahead


class Recorder:
    def __init__(self, file):
        self.file = file
        self.count = 0

    def add(self, image, ranges, metadata):
        if not self.count:
            for name, array in (("rgb", image), ("scan", ranges)):
                self.file.create_dataset(name, shape=(0, *array.shape), maxshape=(None, *array.shape),
                                         chunks=(1, *array.shape), dtype=array.dtype, compression="lzf")
            self.file.create_dataset("ticks", shape=(0,), maxshape=(None,), dtype=h5py.string_dtype())
        for key, value in (("rgb", image), ("scan", ranges),
                           ("ticks", json.dumps(metadata, ensure_ascii=False, allow_nan=False))):
            data = self.file[key]
            data.resize(self.count+1, axis=0)
            data[self.count] = value
        self.count += 1


def expert_command(state, goal, previous, braking):
    """Geometric teacher for this isolated diagnostic, using the verified target circle."""
    x, y, yaw = state
    dx, dy = goal[0]-x, goal[1]-y
    distance = math.hypot(dx, dy)
    if braking or distance < 0.35:
        return (0.0, 0.0), True
    alpha = math.remainder(math.atan2(dy, dx)-yaw, math.tau)
    desired_v = 0.24 * max(0.45, 1.0-abs(alpha))
    desired_w = np.clip(2*desired_v*math.sin(alpha)/max(distance, 0.30), -0.28, 0.28)
    return (float(np.clip(desired_v, previous[0]-.025, previous[0]+.025)),
            float(np.clip(desired_w, previous[1]-.06, previous[1]+.06))), False


def speed(odom):
    t = odom.twist.twist
    return t.linear.x, t.linear.y, t.angular.z


def trial(node, model, backbone, group, task, other, phase, path, *,
          bypass_stop_slowdown=False, oracle_latch=False, eval_tail_s=1.3):
    if phase != "eval" and (bypass_stop_slowdown or oracle_latch):
        raise ValueError("停车干预只用于评测，不参与示范采集")
    if not math.isfinite(eval_tail_s) or eval_tail_s < 1.3 or eval_tail_s > 4.0:
        raise ValueError("停车评测记录窗口须为 1.3 至 4.0 秒")
    if phase != "eval" and eval_tail_s != 1.3:
        raise ValueError("只在评测阶段允许延长记录窗口")
    if node.count_publishers("/cmd_vel"):
        raise RuntimeError("已有 /cmd_vel 发布者")
    node.place(task["spawn"])
    pub = node.create_publisher(Twist, "/cmd_vel", 10)

    def publish(command):
        msg = Twist()
        msg.linear.x, msg.angular.z = map(float, command)
        pub.publish(msg)

    start = stamp(node.odom)
    after = start
    deadline = time.monotonic() + 160
    task_side = side(task["name"])
    cond = torch.tensor([task_side], device="cuda")
    goal = task["goal"][:2]
    radius = task["stop_zone"]["radius"]
    policy_args = SimpleNamespace(lookahead=0.7, max_v=0.27, max_w=0.32)
    previous = (0.0, 0.0)
    history = []
    owner = "policy"
    handoff = None
    brake_at = None
    end_at = None
    stop_reason = "timeout"
    stop_count = 0
    closest = float("inf")
    target = None
    try:
        with h5py.File(path, "x") as archive:
            archive.attrs["task"] = task["name"]
            archive.attrs["phase"] = phase
            archive.attrs["instruction"] = PROMPTS[task_side]
            archive.attrs["task_config"] = json.dumps(task)
            archive.attrs["other_task_config"] = json.dumps(other)
            archive.attrs["bypass_stop_slowdown"] = bypass_stop_slowdown
            archive.attrs["oracle_latch"] = oracle_latch
            archive.attrs["eval_tail_s"] = eval_tail_s
            recorder = Recorder(archive)
            while time.monotonic() < deadline and stamp(node.odom)-start < 25:
                try:
                    rgb, scan, odom = node.capture(after)
                except RuntimeError:
                    stop_reason = "sensor_timeout"
                    break
                if node.count_publishers("/cmd_vel") != 1:
                    stop_reason = "publisher_conflict"
                    break
                rgb_t, scan_t, odom_t = stamp(rgb), stamp(scan), stamp(odom)
                after = max(rgb_t, scan_t)
                sim = odom_t-start
                p = pose(odom)
                motion = speed(odom)
                ranges = np.asarray(scan.ranges, dtype=np.float32)
                angles = scan.angle_min + scan.angle_increment*np.arange(len(ranges))
                valid = np.isfinite(ranges) & (ranges > 0)
                front = ranges[valid & (np.abs(angles) <= math.radians(25))]
                front_min = float(front.min()) if len(front) else None
                image = np.frombuffer(rgb.data, dtype=np.uint8).reshape(rgb.height, rgb.step)
                image = image[:, :rgb.width*3].reshape(rgb.height, rgb.width, 3)
                wps = logit = probability = target = track_index = track_arc = None
                used_probability = model_would_lock = oracle_would_lock = None
                compute_start = time.monotonic()
                if end_at is None and (not valid.any() or (front_min is not None and front_min < .38)):
                    owner, stop_reason, end_at = "safety", "safety_scan", sim
                if end_at is None and phase in ("pre", "entry", "outbound") and owner == "policy":
                    distance = math.dist(p[:2], goal)
                    closest = min(closest, distance)
                    switch = {"pre": distance <= .54, "entry": distance <= radius,
                              "outbound": closest < .17 and .22 <= distance < radius}[phase]
                    if switch and history:
                        handoff = len(history)
                        owner = "expert"
                if end_at is not None:
                    cmd = (0.0, 0.0)
                elif owner == "expert":
                    cmd, braking = expert_command(p, goal, previous, brake_at is not None)
                    if braking and brake_at is None:
                        brake_at = sim
                    if brake_at is not None and sim-brake_at >= 6.3:
                        end_at, stop_reason = sim, "expert_stop"
                else:
                    with torch.inference_mode():
                        features = observation(backbone, Image.fromarray(image), ranges, motion[0])
                        result = model(*tensors([features], cond, group))[0]
                        wps, logit = result[:20].reshape(10, 2).cpu().numpy(), float(result[20])
                        probability = float(result[20].sigmoid())
                    if not np.isfinite(wps).all() or not math.isfinite(logit):
                        stop_reason = "invalid_model_output"
                        break
                    target, track_index, track_arc = waypoint_lookahead(wps, policy_args.lookahead)
                    used_probability = 0.0 if bypass_stop_slowdown else probability
                    tracker = SimpleNamespace(wps=wps, stop_prob=used_probability, use_goal=False,
                                              _goal_dist=lambda: None, args=policy_args)
                    stop_count = stop_count+1 if probability >= .5 and sim >= .5 else 0
                    model_would_lock = stop_count >= 3
                    oracle_would_lock = (sim >= .5 and math.dist(p[:2], goal) < .35) if oracle_latch else None
                    should_lock = oracle_would_lock if oracle_latch else model_would_lock
                    hard_trigger = {"hard_pre": 1, "hard": 3}.get(phase)
                    if (hard_trigger is not None and stop_count >= hard_trigger and history
                            and math.dist(p[:2], goal) > radius + .03):
                        handoff, owner = len(history), "expert"
                        cmd, braking = expert_command(p, goal, previous, False)
                        if braking:
                            brake_at = sim
                    elif should_lock:
                        end_at, stop_reason = sim, "oracle_stop" if oracle_latch else "model_stop"
                        cmd = (0.0, 0.0)
                    else:
                        cmd = QwenPolicy._waypoint_cmd(tracker)
                    if sim >= 20 and end_at is None:
                        end_at, stop_reason = sim, "timeout"
                        cmd = (0.0, 0.0)
                now = time.monotonic()
                metadata = {
                    "sim_s": sim, "odom_stamp": odom_t, "rgb_stamp": rgb_t, "scan_stamp": scan_t,
                    "compute_wall_s": now-compute_start, "command_wall_stamp": now, "owner": owner,
                    "pose_xy_yaw": p, "vx_vy_w": motion, "cmd_v_w": list(map(float, cmd)),
                    "waypoints_xy": wps.tolist() if wps is not None else None,
                    "lookahead_xy": target.tolist() if target is not None else None,
                    "lookahead_index": float(track_index) if track_index is not None else None,
                    "lookahead_arc_m": track_arc,
                    "lookahead_time_s": .5 * track_index if track_index is not None else None,
                    "stop_logit": logit, "stop_probability": probability, "front_min_m": front_min,
                    "stop_probability_used_for_speed": used_probability,
                    "model_would_lock": model_would_lock, "oracle_would_lock": oracle_would_lock,
                    "consecutive_stop_predictions": stop_count if probability is not None else None,
                    "scan_angle_min": scan.angle_min, "scan_angle_increment": scan.angle_increment,
                    "scan_range_min": scan.range_min, "scan_range_max": scan.range_max,
                    "expert_brake": owner == "expert" and brake_at is not None,
                    "stop_reason": stop_reason if end_at is not None else None,
                }
                publish(cmd)
                recorder.add(image, ranges, metadata)
                history.append(metadata)
                previous = cmd
                if end_at is not None and sim-end_at >= (0.0 if stop_reason == "expert_stop" else eval_tail_s):
                    break
            if not history:
                raise RuntimeError("未采到控制记录")
            final = history[-1]
            tail = [r for r in history if r["sim_s"] >= final["sim_s"]-1.0]
            correct = math.dist(final["pose_xy_yaw"][:2], goal)
            wrong = math.dist(final["pose_xy_yaw"][:2], other["goal"][:2])
            settled = (final["sim_s"]-tail[0]["sim_s"] >= .85
                       and all(math.hypot(*r["vx_vy_w"][:2]) < .05 and abs(r["vx_vy_w"][2]) < .08
                               and math.dist(r["pose_xy_yaw"][:2], goal) < radius for r in tail))
            meta = {"task": task["name"], "phase": phase, "frames": len(history), "handoff_index": handoff,
                    "stop_reason": stop_reason, "settled_correct_1s": settled,
                    "entered_correct": any(math.dist(r["pose_xy_yaw"][:2], goal) < radius for r in history),
                    "final_distance_m": correct, "final_wrong_distance_m": wrong,
                    "previous_policy": history[handoff-1] if handoff is not None else None,
                    "first_expert": history[handoff] if handoff is not None else None,
                    "next_motion": history[handoff+1]["vx_vy_w"] if handoff is not None and handoff+1 < len(history) else None}
            if bypass_stop_slowdown or oracle_latch:
                meta["diagnostic_intervention"] = {"bypass_stop_slowdown": bypass_stop_slowdown,
                                                   "oracle_latch": oracle_latch}
            if handoff is not None:
                a, b = history[handoff-1:handoff+1]
                meta["handoff_gap_sim_s"] = b["sim_s"]-a["sim_s"]
                meta["handoff_gap_wall_s"] = b["command_wall_stamp"]-a["command_wall_stamp"]
                meta["handoff_speed_jump_m_s"] = abs(b["vx_vy_w"][0]-a["vx_vy_w"][0])
                meta["quality_ok"] = (meta["handoff_gap_sim_s"] < .5 and meta["handoff_speed_jump_m_s"] < .08
                                      and a["cmd_v_w"][0] > 0 and b["vx_vy_w"][0] > .05 and settled
                                      and stop_reason == "expert_stop")
            archive.attrs["summary"] = json.dumps(meta, allow_nan=False)
        with path.with_suffix(".json").open("x") as output:
            json.dump(meta, output, indent=2, ensure_ascii=False, allow_nan=False)
        print(task["name"], phase, {k: v for k, v in meta.items() if k not in
                                 ("previous_policy", "first_expert")}, flush=True)
        return meta
    finally:
        publish((0, 0))
        node.destroy_publisher(pub)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--tasks", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--runs", nargs="+", required=True, help="任务名:pre/entry/outbound/hard/hard_pre/eval")
    parser.add_argument("--require-handoff", action="store_true")
    args = parser.parse_args()
    if os.environ.get("ROS_DOMAIN_ID") != "153":
        raise SystemExit("仅支持隔离仿真域 153")
    args.out.mkdir(parents=True, exist_ok=True)
    tasks = json.loads(args.tasks.read_text())["tasks"]
    saved = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    model = Head().cuda().eval()
    model.load_state_dict(saved["state_dict"])
    backbone = Qwen3VLBackbone()
    rclpy.init()
    node = Capture()
    try:
        node.wait_for(lambda: node.odom is not None and node.scan is not None and node.rgb
                      and node.reset.get_subscription_count() == 1, timeout=120)
        if any(node.count_publishers(topic) != 1 for topic in ("/odom", "/scan", "/camera/color/image_raw")):
            raise RuntimeError("预期单个仿真桥接")
        for run in args.runs:
            name, phase = run.rsplit(":", 1)
            if phase not in ("pre", "entry", "outbound", "hard", "hard_pre", "eval"):
                raise ValueError(phase)
            task = next(t for t in tasks if t["name"] == name)
            other = next(t for t in tasks if side(t["name"]) != side(name))
            result = trial(node, model, backbone, saved["group"], task, other, phase,
                           args.out / f"{name}_{phase}.h5")
            if args.require_handoff and not result.get("quality_ok"):
                raise RuntimeError(f"{name} {phase} 未通过接管门槛")
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
