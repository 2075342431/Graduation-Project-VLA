"""Run the gated V7 irrigation inspection, followed by supply-shed parking."""

import argparse
import json
import math
from pathlib import Path
import sys
from types import SimpleNamespace

import h5py
import numpy as np

from planning import AGENT_CONFIG, DEFAULT_MEMORY, ROOT, SPEC, load_memory, plan_request


def write(path, content):
    path.write_text(json.dumps(content, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def register(pose, surveyed):
    world, mapped = surveyed
    nearest = np.linalg.norm(world[:, :2] - pose[:2], axis=1).argsort()[:10]
    delta = mapped[nearest] - world[nearest]
    delta[:, 2] = (delta[:, 2] + np.pi) % (2 * np.pi) - np.pi
    return (np.asarray(pose) + np.median(delta, axis=0)).tolist()


class Evidence:
    def __init__(self, matcher, criteria, active):
        self.matcher = matcher
        self.criteria = criteria
        self.active = active
        self.records = []
        self.first_gate = {}
        self.last_frame = -1
        self.streaks = {}

    def switch(self, active):
        self.active = active
        self.streaks.clear()

    def update(self, record, localization):
        from vision import matches_target

        frame = len(record.t) - 1
        if frame <= self.last_frame:
            return []
        self.last_frame = frame
        stamp = record.t[frame]
        row = {"frame": frame, "time_s": stamp, "phase": self.active}
        if localization is None or abs(stamp - localization[0]) > self.criteria["max_localization_age_s"]:
            self.streaks.clear()
            self.records.append({**row, "reason": "amcl_stale"})
            return []
        scores = self.matcher.scores(record.rgb_jpeg[frame].tobytes(), localization[1:])
        hits = []
        for label in ("irrigation", "supply"):
            if not matches_target(scores, label, self.matcher.threshold, self.criteria):
                self.streaks.pop(label, None)
                continue
            prior, count = self.streaks.get(label, (float("-inf"), 0))
            count = count + 1 if stamp - prior <= self.criteria["max_frame_gap_s"] else 1
            self.streaks[label] = (stamp, count)
            key = self.active, label
            if count >= self.criteria["required_consecutive_frames"] and key not in self.first_gate:
                self.first_gate[key] = stamp
                hits.append((label, stamp, frame))
        self.records.append({
            **row, "amcl_pose": list(localization[1:]), "scores": scores,
            "top": max(scores, key=lambda name: scores[name]["cosine"]),
            "streaks": {key: value[1] for key, value in self.streaks.items()},
        })
        return hits


class Mission:
    def __init__(self, node, out, spec, evidence, park_task, navigation, scene):
        from geometry_msgs.msg import PoseWithCovarianceStamped
        from nav_msgs.msg import Path as NavPath
        from std_srvs.srv import Empty
        from research.v7_nav2.evaluate import stamp_s, yaw_from_quat

        self.node, self.out, self.spec, self.evidence = node, out, spec, evidence
        self.park_task, self.navigation, self.scene = park_task, navigation, scene
        self.events, self.legs, self.plans, self.localization = [], [], [], []
        self.phase = "inspection"
        self.active_leg = None
        self.contact_baseline = None
        self.nomotion = node.create_client(Empty, "/request_nomotion_update")

        def localized(message):
            pose = message.pose.pose
            self.localization.append((stamp_s(message), pose.position.x, pose.position.y, yaw_from_quat(pose.orientation)))

        def got_plan(message):
            if self.active_leg and message.poses:
                self.plans.append({
                    "leg": self.active_leg, "time_s": stamp_s(message), "frame": message.header.frame_id,
                    "path": [[point.pose.position.x, point.pose.position.y] for point in message.poses],
                })

        node.create_subscription(PoseWithCovarianceStamped, "/amcl_pose", localized, 10)
        node.create_subscription(NavPath, "/plan", got_plan, 10)

    def emit(self, kind, **details):
        event = {"event": kind, "time_s": self.node.sim_now(), "phase": self.phase, **details}
        self.events.append(event)
        print(json.dumps(event, ensure_ascii=False), flush=True)

    def observe(self):
        for label, stamp, frame in self.evidence.update(
            self.node.rec, self.localization[-1] if self.localization else None,
        ):
            self.emit("visual_confirmed", landmark=label, frame_time_s=stamp, frame=frame,
                      active=(label == ("irrigation" if self.phase == "inspection" else "supply")))

    def contact_count(self):
        return self.node.physics.count(self.spec["scene_id"], self.node.sim_now())

    def init_at(self, start, map_start, task):
        from geometry_msgs.msg import PoseWithCovarianceStamped
        from research.v7_nav2.evaluate import EpisodeStart, set_pose

        node = self.node
        if not node.spin_until(lambda: node.latest_odom is not None, 8, wall_guard=32):
            raise RuntimeError("桥接里程计不可用")
        reason = EpisodeStart(node).confirm(task, start, lambda: node.latest_odom)
        if reason:
            raise RuntimeError(reason)
        initial = PoseWithCovarianceStamped()
        initial.header.frame_id = "map"
        set_pose(initial.pose.pose, map_start)
        initial.pose.covariance[0] = initial.pose.covariance[7] = 0.025
        initial.pose.covariance[35] = 0.012
        self.localization.clear()
        for _ in range(5):
            initial.header.stamp = node.get_clock().now().to_msg()
            node.pose_pub.publish(initial)
            if node.spin_until(lambda: self.localization and math.dist(self.localization[-1][1:3], map_start[:2]) <= 0.40,
                               1.8, wall_guard=8):
                break
        else:
            raise RuntimeError("AMCL 未在任务起点初始化")
        if not node.action_cli.wait_for_server(timeout_sec=12):
            raise RuntimeError("NavigateToPose 不可用")
        if not node.spin_until(lambda: self.contact_count() is not None, 2, wall_guard=8):
            raise RuntimeError("缺少场景接触遥测")
        self.contact_baseline = self.contact_count()
        node.start(task, self.park_task["goal"][:2])
        self.emit("mission_started", starting_pose=start)
        if not node.spin_until(lambda: len(node.rec.t) >= 2, 4, wall_guard=12):
            raise RuntimeError("起点未收到相机帧")

    def see_from_start(self):
        from std_srvs.srv import Empty

        last_call = float("-inf")

        def collect():
            nonlocal last_call
            now = self.node.sim_now()
            if now - last_call >= 0.48 and self.nomotion.service_is_ready():
                self.nomotion.call_async(Empty.Request())
                last_call = now
            self.observe()
            return False

        self.node.spin_until(collect, self.spec["preflight_camera_sim_s"], wall_guard=14)

    def drive(self, name, goal_map):
        from action_msgs.msg import GoalStatus
        from nav2_msgs.action import NavigateToPose
        from research.v7_nav2.evaluate import STATUS_NAMES, set_pose

        node = self.node
        request = NavigateToPose.Goal()
        request.pose.header.frame_id = "map"
        request.pose.header.stamp = node.get_clock().now().to_msg()
        set_pose(request.pose.pose, goal_map)
        self.active_leg = name
        sent = node.action_cli.send_goal_async(request)
        self.emit("navigation_goal_sent", leg=name, goal_map=goal_map)
        if not node.spin_until(sent.done, 8, wall_guard=20):
            # Keep the goal in scope until a late response can be canceled.
            if node.spin_until(sent.done, 5, wall_guard=12) and sent.result().accepted:
                cancel = sent.result().cancel_goal_async()
                node.spin_until(cancel.done, 4, wall_guard=14)
            raise RuntimeError(f"{name} Nav2 发送超时")
        handle = sent.result()
        if not handle.accepted:
            self.emit("navigation_goal_rejected", leg=name)
            self.active_leg = None
            return False
        pending = handle.get_result_async()

        def finished():
            self.observe()
            return pending.done() or self.contact_count() != self.contact_baseline

        completed = False
        try:
            completed = node.spin_until(finished, self.spec["leg_timeout_sim_s"], wall_guard=470)
        finally:
            if not pending.done():
                cancel = handle.cancel_goal_async()
                node.spin_until(cancel.done, 4, wall_guard=14)
            self.active_leg = None
        code = pending.result().status if pending.done() else None
        status = STATUS_NAMES.get(code, "timeout" if not completed else "interrupted")
        ok = code == GoalStatus.STATUS_SUCCEEDED and self.contact_count() == self.contact_baseline
        self.legs.append({"name": name, "phase": self.phase, "status": status, "result_sim_s": node.sim_now()})
        self.emit("navigation_goal_finished", leg=name, status=status)
        return ok

    def perform(self, start, map_start, stages, task, early_required):
        from research.v7_nav2.evaluate import ParkingHold

        node = self.node
        self.init_at(start, map_start, task)
        self.see_from_start()
        irrigation, supply = stages
        inspect_ok = self.drive("irrigation_approach", irrigation["approach_map"])
        if inspect_ok:
            inspect_ok = self.drive("irrigation_passage", irrigation["goal_map"])
        first_verified = self.evidence.first_gate.get(("inspection", "irrigation"))
        visit = node.latest_odom
        pass_error = math.dist(visit[1:3], irrigation["goal_world"][:2])
        passed_landmark = visit[2] >= irrigation["pass_y_min"] and pass_error <= irrigation["goal_radius_m"]
        first_finished = inspect_ok and first_verified is not None and passed_landmark
        parked_navigation = False
        if first_finished:
            self.emit("inspection_completed", world_pose=list(visit[1:4]), pass_error_m=pass_error)
            self.phase = "parking"
            self.evidence.switch(self.phase)
            self.emit("parking_phase_armed")
            if self.drive("supply_approach", supply["approach_map"]):
                parked_navigation = self.drive("supply_park", self.navigation["goal_map"])
        else:
            self.emit("inspection_blocked", verified=first_verified is not None, passed=passed_landmark)
        ended = node.sim_now()

        def observe_stationary():
            self.observe()
            return False

        node.spin_until(observe_stationary, 2.55, wall_guard=18)
        criteria = self.park_task["acceptance"]
        goal = self.park_task["goal"]
        hold = ParkingHold(goal[:2], goal[2], criteria["goal_radius_m"],
                           math.radians(criteria["yaw_deg"]), criteria["stop_speed_mps"],
                           criteria["stop_yaw_rate_rad_s"], criteria["hold_s"])
        for sample in node.rec.odom:
            hold.update(sample)
        last = node.rec.odom[-1]
        error = math.dist(last[1:3], goal[:2])
        yaw_error = math.degrees(abs(math.remainder(last[3] - goal[2], math.tau)))
        final_confirmed = self.evidence.first_gate.get(("parking", "supply"))
        early = self.evidence.first_gate.get(("inspection", "supply"))
        contact = self.contact_count() != self.contact_baseline
        guarded = sum(
            any(xmin < row[1] < xmax and ymin < row[2] < ymax
                for xmin, ymin, xmax, ymax in (item["bounds_xyxy"] for item in self.scene["crop_row_guards"]))
            for row in node.rec.odom
        )
        success = (
            first_finished and parked_navigation and final_confirmed is not None and final_confirmed <= ended
            and error <= criteria["goal_radius_m"] and yaw_error <= criteria["yaw_deg"]
            and hold.duration >= criteria["hold_s"] and not contact and guarded == 0
            and (not early_required or early is not None)
        )
        status = "succeeded" if success else "sequence_check_failed"
        self.emit("mission_finished", status=status)
        results = {
            "success": success, "status": status, "scene_id": self.spec["scene_id"],
            "sim_start_s": node.rec.t[0], "elapsed_sim_s": node.sim_now() - node.rec.t[0],
            "early_supply_confirmed_at_sim_s": early, "irrigation_confirmed_at_sim_s": first_verified,
            "irrigation_passed": first_finished, "supply_confirmed_at_sim_s": final_confirmed,
            "irrigation_final_distance_m": pass_error,
            "final_distance_m": error, "final_heading_error_deg": yaw_error, "park_hold_s": hold.duration,
            "obstacle_contact": contact, "guard_center_samples": guarded,
            "end_world": list(last[1:4]), "visual_frames": len(self.evidence.records),
            "path_length_m": sum(math.dist(a[1:3], b[1:3]) for a, b in zip(node.rec.odom, node.rec.odom[1:])),
            "nav_legs": self.legs,
        }
        task["agri_score"] = results
        node.stop(success, status)
        write(self.out / "sequence_metrics.json", results)
        return 0 if success else 1

    def persist_diagnostics(self):
        write(self.out / "events.json", self.events)
        write(self.out / "plans.json", self.plans)
        write(self.out / "amcl_trace.json", self.localization)
        write(self.out / "visual_trace.json", self.evidence.records)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    req = cli.add_mutually_exclusive_group(required=True)
    req.add_argument("--fixed", action="store_true")
    req.add_argument("--instruction")
    cli.add_argument("--start", choices=["south_headland", "shed_visible"], default="south_headland")
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--plan-only", action="store_true")
    cli.add_argument("--device", default="cuda:0")
    args = cli.parse_args()
    spec = json.loads(SPEC.read_text())
    catalog = json.loads(AGENT_CONFIG.read_text())
    scene = json.loads((ROOT / spec["scene_dir"] / "metadata.json").read_text())
    navigation = json.loads((ROOT / spec["navigation"]).read_text())
    if not spec["scene_id"] == scene["scene_id"] == catalog["scene_id"] == navigation["scene_id"]:
        raise ValueError("顺序夹具、地标目录和导航地图的场景版本不一致")
    documents, words, frames = load_memory(DEFAULT_MEMORY, catalog)
    plan = plan_request(args.instruction, spec, catalog, documents, words)
    args.out.mkdir(parents=True, exist_ok=False)
    write(args.out / "agent_plan.json", plan)
    print(json.dumps(plan, ensure_ascii=False), flush=True)
    if args.plan_only or plan["status"] != "ready":
        return 0 if args.plan_only else 2

    sys.path[:0] = [str(ROOT / "scripts"), str(ROOT)]
    import rclpy
    from research.v7_nav2.evaluate import Collector, FIXTURE
    from vision import FrameMatcher

    park_task, = json.loads(FIXTURE.read_text())["tasks"]
    with h5py.File(navigation["reference_archive"]) as archived:
        surveyed = archived["sim_odom_pose_xy_yaw_audit"][:], archived["base_pose_map_xy_yaw"][:]
    start = spec["starts"][args.start]
    stages = [{**stage, "approach_map": register(stage["approach_world"], surveyed)} for stage in spec["actions"]]
    stages[0]["goal_map"] = register(stages[0]["goal_world"], surveyed)
    write(args.out / "mapped_route.json", {"start": start, "start_map": register(start, surveyed), "stages": stages,
                                            "park_goal_map": navigation["goal_map"]})
    task = {
        **park_task, "name": "v7_a_ordered_inspection_v1", "task_type": "ordered_inspection",
        "scene_id": spec["scene_id"], "spawn": start,
        "instruction": args.instruction or "先确认经过红色灌溉罐，再到蓝顶物资棚旁停稳。",
    }
    task.pop("centerline")
    matcher = FrameMatcher(DEFAULT_MEMORY, frames, args.device)
    evidence = Evidence(matcher, catalog["visual_confirmation"], "inspection")
    rclpy.init(args=["--ros-args", "-p", "use_sim_time:=true"])
    node = Collector(SimpleNamespace(out=str(args.out / "collection"), fps=4, no_scan=False, depth=False))
    node.destroy_publisher(node.cmd_pub)
    mission = Mission(node, args.out, spec, evidence, park_task, navigation, scene)
    try:
        return mission.perform(start, register(start, surveyed), stages, task, args.start == "shed_visible")
    finally:
        mission.persist_diagnostics()
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    raise SystemExit(main())
