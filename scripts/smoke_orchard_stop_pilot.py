"""One isolated Isaac rollout of the orchard diagnostic head."""

import argparse
import json
import math
import os
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import rclpy
import torch
from geometry_msgs.msg import Twist
from PIL import Image

from capture_field_diagnostics import Capture, pose, stamp
from fit_orchard_stop_pilot import observation, side, tracked_point
from orchard_condition_head import Head, tensors
from vla.backbones.qwen3vl import Qwen3VLBackbone
from vla_policy_qwen import QwenPolicy


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--tasks", type=Path, required=True)
    parser.add_argument("--task", required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if os.environ.get("ROS_DOMAIN_ID") != "152":
        raise SystemExit("仅在独立仿真域 152 运行")
    tasks = json.loads(args.tasks.read_text())["tasks"]
    task = next(x for x in tasks if x["name"] == args.task)
    other = next(x for x in tasks if side(x["name"]) != side(task["name"]))
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    model = Head().cuda().eval()
    model.load_state_dict(checkpoint["state_dict"])
    backbone = Qwen3VLBackbone()
    rclpy.init()
    node = Capture()
    publisher = None

    def send(v=0.0, w=0.0):
        command = Twist()
        command.linear.x, command.angular.z = float(v), float(w)
        publisher.publish(command)

    try:
        node.wait_for(lambda: node.odom is not None and node.scan is not None and node.rgb
                      and node.reset.get_subscription_count() == 1, timeout=120)
        if (node.count_publishers("/cmd_vel") or
                any(node.count_publishers(topic) != 1 for topic in ("/odom", "/scan", "/camera/color/image_raw"))):
            raise RuntimeError("控制域存在其他控制源或桥接")
        node.place(task["spawn"])
        publisher = node.create_publisher(Twist, "/cmd_vel", 10)
        start = stamp(node.odom)
        wall_start = time.monotonic()
        fresh_from = start
        stop_count = 0
        stop_reason = "timeout"
        controls = 0
        trace_file = args.out.with_suffix(".jsonl")
        with trace_file.open("x") as trace:
            while time.monotonic() - wall_start < 125 and stamp(node.odom) - start < 20:
                try:
                    rgb, scan, odom = node.capture(fresh_from)
                except RuntimeError:
                    stop_reason = "sensor_timeout"
                    break
                fresh_from = max(stamp(rgb), stamp(scan))
                px = np.frombuffer(rgb.data, dtype=np.uint8).reshape(rgb.height, rgb.step)
                frame = Image.fromarray(px[:, :rgb.width * 3].reshape(rgb.height, rgb.width, 3))
                ranges = np.asarray(scan.ranges, dtype=np.float32)
                angles = scan.angle_min + scan.angle_increment * np.arange(len(ranges))
                valid = np.isfinite(ranges) & (ranges > 0)
                front = ranges[valid & (np.abs(angles) <= math.radians(25))]
                front_distance = float(front.min()) if front.size else None
                with torch.inference_mode():
                    features = observation(backbone, frame, ranges, odom.twist.twist.linear.x)
                    out = model(*tensors([features], torch.tensor([side(task["name"])], device="cuda"),
                                         checkpoint["group"]))[0]
                    wp = out[:20].reshape(10, 2).cpu().numpy()
                    stop = float(out[20].sigmoid())
                if not np.isfinite(wp).all() or not math.isfinite(stop):
                    stop_reason = "invalid_model_output"
                    break
                target, index = tracked_point(wp)
                tracker = SimpleNamespace(wps=wp, stop_prob=stop, use_goal=False, _goal_dist=lambda: None,
                                          args=SimpleNamespace(lookahead=0.7, max_v=0.27, max_w=0.32))
                stop_count = stop_count + 1 if stop >= 0.5 and stamp(odom)-start >= 0.5 else 0
                reason = None
                if not valid.any() or (front_distance is not None and front_distance < 0.38):
                    reason = "safety_scan"
                elif stop_count >= 3:
                    reason = "model_stop"
                v, w = (0, 0) if reason else QwenPolicy._waypoint_cmd(tracker)
                trace.write(json.dumps({"sim_s": stamp(odom)-start, "pose_xy_yaw": pose(odom),
                                        "actual_v_w": [odom.twist.twist.linear.x, odom.twist.twist.angular.z],
                                        "waypoints_xy": wp.tolist(), "lookahead_xy": target.tolist(),
                                        "lookahead_nominal_index": float(index), "stop_probability": stop,
                                        "cmd_v_w": [float(v), float(w)], "stop_reason": reason,
                                        "front_min_m": front_distance}) + "\n")
                trace.flush()
                send(v, w)
                controls += 1
                if reason:
                    stop_reason = reason
                    break
            end = stamp(node.odom)
            settle_start = time.monotonic()
            settled_samples = []
            while stamp(node.odom) - end < 1.3 and time.monotonic() - settle_start < 12:
                send()
                rclpy.spin_once(node, timeout_sec=0.1)
                twist = node.odom.twist.twist
                state = {"phase": "settling", "sim_s": stamp(node.odom)-start,
                         "pose_xy_yaw": pose(node.odom), "actual_v_w": [twist.linear.x, twist.angular.z],
                         "cmd_v_w": [0, 0]}
                settled_samples.append(state)
                trace.write(json.dumps(state) + "\n")
        final = pose(node.odom)
        correct = math.dist(final[:2], task["goal"][:2])
        wrong = math.dist(final[:2], other["goal"][:2])
        last_time = stamp(node.odom) - start
        tail = [s for s in settled_samples if s["sim_s"] >= last_time-1.0]
        settled = (bool(tail) and last_time-tail[0]["sim_s"] >= 0.9
                   and all(abs(s["actual_v_w"][0]) < 0.05 and abs(s["actual_v_w"][1]) < 0.08 for s in tail))
        with args.out.open("x") as file:
            json.dump({"task": args.task, "group": checkpoint["group"], "control_steps": controls,
                       "stop_reason": stop_reason, "final_xy_yaw": final, "settled": settled,
                       "distance_to_correct_m": correct, "distance_to_wrong_m": wrong,
                       "correct_zone": correct < task["stop_zone"]["radius"],
                       "wrong_zone": wrong < other["stop_zone"]["radius"], "trace": str(trace_file)}, file, indent=2)
    finally:
        if publisher is not None:
            send()
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
