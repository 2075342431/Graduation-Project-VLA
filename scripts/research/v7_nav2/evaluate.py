"""用 V7 任务的起点和终点验证 Nav2 规划以及独立停车验收。"""

import argparse
import json
import math
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import rclpy
from action_msgs.msg import GoalStatus
from geometry_msgs.msg import PoseWithCovarianceStamped
from lifecycle_msgs.msg import State
from lifecycle_msgs.srv import GetState
from nav_msgs.msg import Path as NavPath
from nav2_msgs.action import NavigateToPose

ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT)]

from collect_episodes import Collector, STATUS_NAMES, stamp_s, yaw_from_quat
from episode_start import EpisodeStart
from vla.task_protocol import ParkingHold

FIXTURE = ROOT / "configs/tasks/research/v7_a_supply_park_v1.json"


def set_pose(pose, xyz):
    x, y, yaw = xyz
    pose.position.x = x
    pose.position.y = y
    pose.orientation.z = math.sin(yaw / 2)
    pose.orientation.w = math.cos(yaw / 2)


def run(node, task, out, *, navigation=None, vision=None):
    start, goal = task["spawn"], task["goal"]
    map_start = navigation["spawn_map"] if navigation is not None else start
    map_goal = navigation["goal_map"] if navigation is not None else goal
    criteria = task["acceptance"]
    hold = ParkingHold(goal[:2], goal[2], criteria["goal_radius_m"],
                       math.radians(criteria["yaw_deg"]), criteria["stop_speed_mps"],
                       criteria["stop_yaw_rate_rad_s"], criteria["hold_s"])
    plans = []
    localization = []
    node.create_subscription(NavPath, "/plan", lambda message: plans.append({
        "stamp": stamp_s(message), "frame": message.header.frame_id,
        "path": [[p.pose.position.x, p.pose.position.y] for p in message.poses],
    }) if message.poses else None, 10)

    def localized(message):
        pose = message.pose.pose
        localization.append((stamp_s(message), pose.position.x, pose.position.y, yaw_from_quat(pose.orientation)))

    node.create_subscription(PoseWithCovarianceStamped, "/amcl_pose", localized, 10)
    reason = EpisodeStart(node).confirm(task, start, lambda: node.latest_odom)
    if reason:
        raise RuntimeError(reason)
    initial = PoseWithCovarianceStamped()
    initial.header.frame_id = "map"
    set_pose(initial.pose.pose, map_start)
    initial.pose.covariance[0] = initial.pose.covariance[7] = 0.025
    initial.pose.covariance[35] = 0.012
    for _ in range(4):
        initial.header.stamp = node.get_clock().now().to_msg()
        node.pose_pub.publish(initial)
        if node.spin_until(lambda: bool(localization) and math.dist(localization[-1][1:3], map_start[:2]) < 0.4,
                           1.5, wall_guard=8):
            break
    else:
        raise RuntimeError("AMCL 未从任务起点完成初始化")
    state = node.create_client(GetState, "/bt_navigator/get_state")
    if not state.wait_for_service(timeout_sec=10):
        raise RuntimeError("Nav2 生命周期查询不可用")
    deadline = time.monotonic() + 45
    while time.monotonic() < deadline:
        active = state.call_async(GetState.Request())
        if node.spin_until(active.done, 2, wall_guard=5):
            if active.result().current_state.id == State.PRIMARY_STATE_ACTIVE:
                break
        node.spin_until(lambda: False, 0.25, wall_guard=1)
    else:
        raise RuntimeError("Nav2 生命周期仍未激活")
    if not node.action_cli.wait_for_server(timeout_sec=10):
        raise RuntimeError("NavigateToPose 服务不可用")

    def contacts():
        return node.physics.count(task["scene_id"], node.sim_now())

    if not node.spin_until(lambda: contacts() is not None, 2, wall_guard=8):
        raise RuntimeError("桥接接触遥测缺失，或场景与任务不匹配")
    before = contacts()
    node.start(task, goal[:2])
    if not node.spin_until(lambda: len(node.rec.t) >= 3, 4, wall_guard=15):
        raise RuntimeError("未采集到起点相机帧")

    request = NavigateToPose.Goal()
    request.pose.header.frame_id = "map"
    request.pose.header.stamp = node.get_clock().now().to_msg()
    set_pose(request.pose.pose, map_goal)
    began = node.sim_now()
    plans.clear()
    sent = node.action_cli.send_goal_async(request)
    if not node.spin_until(sent.done, 8, wall_guard=20):
        raise RuntimeError("NavigateToPose 发送超时")
    handle = sent.result()
    if not handle.accepted:
        raise RuntimeError("NavigateToPose 拒绝目标")
    pending = handle.get_result_async()
    contact = False

    def observe():
        if vision is not None:
            vision.observe(node.rec, localization[-1] if localization else None)

    def finished():
        nonlocal contact
        observe()
        counter = contacts()
        contact |= counter is not None and counter != before
        return contact or pending.done()

    complete = False
    try:
        complete = node.spin_until(finished, task["timeout_sim"], wall_guard=620)
    finally:
        if not pending.done() and (not complete or contact):
            cancel = handle.cancel_goal_async()
            node.spin_until(cancel.done, 4, wall_guard=20)
    code = pending.result().status if pending.done() else None
    nav_status = STATUS_NAMES.get(code, "timeout" if not complete else f"status_{code}")
    motion_time = node.sim_now() - began
    def observe_while_stopped():
        observe()
        return False

    node.spin_until(observe_while_stopped, 2.5, wall_guard=20)
    after = contacts()
    contact |= after is not None and after != before

    odom = node.rec.odom
    for sample in odom:
        hold.update(sample)
    _, x, y, yaw, speed, yaw_rate = odom[-1]
    error = math.dist((x, y), goal[:2])
    heading_error = math.degrees(abs(math.remainder(yaw - goal[2], math.tau)))
    reached = error <= criteria["goal_radius_m"] and heading_error <= criteria["yaw_deg"]
    stopped = hold.duration >= criteria["hold_s"]
    planned = bool(plans) and all(plan["frame"] == "map" for plan in plans)
    acceptable = code == GoalStatus.STATUS_SUCCEEDED and reached and stopped and not contact and after is not None
    navigation_success = acceptable and planned
    status = "succeeded" if navigation_success else nav_status if code != GoalStatus.STATUS_SUCCEEDED else "park_check_failed"
    if contact:
        status = "obstacle_contact"
    elif not complete:
        status = "timeout"
    ranges = np.asarray(node.rec.scan)
    valid_ranges = ranges[np.isfinite(ranges) & (ranges > 0)]
    success = navigation_success
    metrics = {
        "scene_id": task["scene_id"], "base_layout_id": task["base_layout_id"],
        "parking_zone_id": task["parking_zone_id"],
        "nav2_status": nav_status, "reached": reached, "stopped": stopped, "success": success,
        "status": status, "planner_messages": len(plans), "navigation_sim_s": motion_time,
        "odom_path_m": sum(math.dist(a[1:3], b[1:3]) for a, b in zip(odom, odom[1:])),
        "final_pose": [x, y, yaw], "final_dist": error, "final_heading_error_deg": heading_error,
        "final_linear_mps": speed, "final_angular_rad_s": yaw_rate, "park_hold_s": hold.duration,
        "obstacle_contact": contact if after is not None or contact else None,
        "min_lidar_m": float(valid_ranges.min()) if valid_ranges.size else None,
        "cte_mean_abs": None,
    }
    if localization:
        metrics["last_amcl_pose"] = list(localization[-1][1:])
        truth_time = np.array([row[0] for row in odom])
        errors = []
        for stamp, mx, my, _ in localization:
            ix = int(np.abs(truth_time - stamp).argmin())
            if abs(truth_time[ix] - stamp) <= 0.10:
                errors.append(math.dist((mx, my), odom[ix][1:3]))
        if errors:
            metrics.update(amcl_paired_samples=len(errors), amcl_median_error_m=float(np.median(errors)),
                           amcl_max_error_m=max(errors), last_amcl_error_m=errors[-1])
    if vision is not None:
        visual = vision.summary()
        confirmed_at = visual["confirmed_at_sim_s"]
        during_navigation = confirmed_at is not None and began <= confirmed_at <= began + motion_time
        visual["confirmed_during_navigation"] = during_navigation
        success = navigation_success and during_navigation
        if navigation_success and not success:
            status = "visual_unconfirmed" if confirmed_at is None else "visual_confirmed_after_arrival"
        metrics.update(
            success=success, status=status, navigation_success=navigation_success,
            visual_confirmation=visual, goal_map=list(map_goal),
        )
    task["agri_score"] = metrics
    node.stop(success, status)
    (out / "nav2_metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    (out / "nav2_plans.json").write_text(json.dumps(plans) + "\n", encoding="utf-8")
    (out / "amcl_trace.json").write_text(json.dumps(localization) + "\n", encoding="utf-8")
    print(json.dumps(metrics, indent=2), flush=True)
    return 0 if success else 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    config = json.loads(FIXTURE.read_text(encoding="utf-8"))
    task, = config["tasks"]
    task.pop("centerline")
    opts = SimpleNamespace(out=str(args.out / "collection"), fps=4, no_scan=False, depth=False)
    rclpy.init(args=["--ros-args", "-p", "use_sim_time:=true"])
    node = Collector(opts)
    node.destroy_publisher(node.cmd_pub)
    try:
        if not node.spin_until(lambda: node.latest_odom is not None, 8, wall_guard=30):
            raise RuntimeError("未收到 V7 桥接 /odom")
        return run(node, task, args.out)
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    raise SystemExit(main())
