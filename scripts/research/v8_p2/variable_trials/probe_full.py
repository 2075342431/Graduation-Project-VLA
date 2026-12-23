"""Record an expert or VLA full patrol with independent physical/coverage checks."""

import argparse, os
from cognitive import Planner
from scripts.research.v8_p2.proposals import propose
import json
import math
from pathlib import Path
import sys
import time
from types import SimpleNamespace

import numpy as np
import rclpy
from geometry_msgs.msg import PoseStamped, Twist
from std_msgs.msg import String
from std_srvs.srv import Trigger
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import LaserScan

from mission import DESTINATION, EXIT_Y, INSTRUCTION, ORDERS, PARK, SPAWN, Route

ROOT = Path.cwd()
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT)]

from collect_episodes import Collector
from episode_start import EpisodeStart, POLICY_IDLE, POLICY_SAFETY_STOP
from configs.step2_config import SCAN_OFFSET
from scripts.research.v8_topology.north_turn import NorthTurn, TurnExecution
from scripts.research.v8_topology.north_turn_input import PolicyTrace, laser_clearance
from scripts.research.v7_sequence.coverage import ExitGate, Passage
from scripts.research.v8_headland.patrol import TwoRowPatrol
from vla.task_protocol import ParkingHold
from scripts.research.v8_p2.live import HeadlandMemory, LiveMemory, Session
from scripts.research.v8_p2.mission_review import MissionReview
from scripts.research.v8_p2.safety_gate import SafetyGate

SCENE = Path("/workspace/nav-platform/data/qa/v8_a_thin_row_barrier_i5wzchtm/thin_rail_scene")


class PatrolEvidence(TwoRowPatrol):
    def __init__(self, route, half_width):
        self.passages = [Passage(number, *route.rows[number], half_width=half_width)
                         for number in route.numbers]
        self.image_index = 0


def expert_command(route, odom, scan, index, speed):
    msg = Twist()
    if scan is None or odom[0] - scan[0] > .45:
        return msg
    mid = len(scan[1]) // 2
    front = [r for r in scan[1][mid-14:mid+15] if math.isfinite(r) and r > .07]
    goal_distance = math.dist(odom[1:3], PARK[:2])
    if (front and min(front) < .31) or goal_distance < .255:
        return msg
    x, y = route.sample(route.arc[index] + .64)
    dx, dy = x - odom[1], y - odom[2]
    cross = -math.sin(odom[3]) * dx + math.cos(odom[3]) * dy
    curvature = 2 * cross / max(dx * dx + dy * dy, .01)
    msg.linear.x = min(speed, max(.10, .58 * (goal_distance - .16)))
    msg.angular.z = float(np.clip(msg.linear.x * curvature, -.50, .50))
    return msg


def run(node, route, scene, args):
    PARK,DESTINATION,INSTRUCTION=route.park,route.dest,route.spec["text"]
    odom, contact = None, None
    index, phase = 0, 0
    safety, pending = None, None
    last_command = 0.
    last_station_update = 0.
    previous_stamp = None
    active = False
    status = "timeout"
    source, phases, goals = [], [], []
    evidence = PatrolEvidence(route, args.coverage_half_width)
    gate = ExitGate((SPAWN[0], EXIT_Y), SPAWN[2], half_width=2.0)
    hold = ParkingHold(PARK[:2], PARK[2], .37, math.radians(15), .055, .10, 1.)
    policy = args.driver != "expert"
    live = LiveMemory(args.p2_memory) if args.p2_memory else None
    memory = Session(live, "assist", scene["scene_id"]) if live else None
    history = Path(__file__).parent / "full_02/metrics.json"
    cloud_bank = (live if live else SimpleNamespace(bank=HeadlandMemory(args.p2_cloud_bank))) if args.p2_cloud_bank else None
    review = MissionReview(cloud_bank, args.out, json.loads(history.read_text())["episode"]) if cloud_bank else None
    planner = Planner(args.out) if review else None
    initial_key="via"+str(route.transit) if route.transit else "direct"
    routes = {initial_key:route}
    if not args.instruction and args.out.name.endswith("_fork"):
        routes["via4"]=Route(scene,args.order,json.loads(args.colliders.read_text()),args.checkpoint_info,transit=4)
    geo_used = False
    safety_gate = SafetyGate()
    gate_state = safety_gate.state
    last_gate_hold = None
    last_gate_reason = None
    short_goal = False
    gate_goal = False
    row1_entry = None
    current_goal = None
    goal_section = None
    experience_events = []
    goal_pub = node.create_publisher(PoseStamped, "/vla/goal", 10)
    turn_index = next(i for i, edge in enumerate(route.segments) if edge.name == route.selected_branch)
    turn_edge = route.segments[turn_index]
    correction = None
    if args.correction_trace and route.dest.endswith("NorthBarn"):
        if not policy:
            raise ValueError("turn correction requires the VLA policy")
        correction = TurnExecution(NorthTurn(
            route.points[turn_edge.start:turn_edge.end + 16], lambda points: route.clearance.nearest(points)[0]))
    trace = PolicyTrace(args.correction_trace) if correction else None
    idle_client = node.create_client(Trigger, POLICY_IDLE) if correction else None
    latest_scan = None
    idle_request = None
    stopped_since = None
    pause_injected = False
    recoveries = 0
    correction_events = []
    last_reason = None
    turn_start = None
    turn_controlled = False

    def on_scan(msg):
        nonlocal latest_scan, gate_state
        latest_scan = msg
        now = node.sim_now()
        if now is not None:
            gate_state = safety_gate.update(msg, now)

    # The protective stop must exist even when the upper VLM path is disabled.
    node.create_subscription(LaserScan, "/scan", on_scan, qos_profile_sensor_data)

    def record_turn(stamp, kind, **details):
        event = {"sim_s": stamp, "elapsed_s": stamp - start, "type": kind, **details}
        correction_events.append(event)
        if planner and active and phase==turn_index and (kind=="verify_stopped" or
                (kind=="cloud_response" and details.get("advised_hold"))):
            planner.accept(stamp-start,False,False)
            ask("protective_stop" if kind=="verify_stopped" else "evidence_conflict",stamp,phase+1)
        print(json.dumps(event), flush=True)

    def receive_cmd(msg):
        nonlocal pending, last_command
        pending, last_command = msg, time.monotonic()

    def receive_stop(msg):
        nonlocal safety
        if active:
            safety = msg.data

    def publish_goal(pose, section):
        nonlocal current_goal, goal_section
        current_goal, goal_section = pose, section
        goals.append({"sim_s": odom[0], "phase": section, "goal": list(pose)})
        msg = PoseStamped()
        msg.header.frame_id = "odom"
        msg.pose.position.x, msg.pose.position.y = pose[:2]
        msg.pose.orientation.z, msg.pose.orientation.w = math.sin(pose[2] / 2), math.cos(pose[2] / 2)
        goal_pub.publish(msg)

    def guarded_turn():
        nonlocal idle_request, stopped_since, pause_injected, recoveries, safety, last_reason, turn_controlled
        state = node.latest_odom
        if not state:
            return Twist()
        stamp, x, y, yaw, v, w = state
        turn_controlled = True
        pose = (x, y, yaw)
        if abs(v) <= .035 and abs(w) <= .08:
            if stopped_since is None:
                stopped_since = stamp
        else:
            stopped_since = None
        dw = stamp - stopped_since if stopped_since is not None else 0.
        local = laser_clearance(latest_scan, pose, stamp, SCAN_OFFSET[:2])
        contacts = node.physics.count(scene["scene_id"], stamp)
        if contacts != contact:
            return Twist()
        station = route.arc[index]
        if (args.pause_turn_at is not None and not pause_injected
                and station - route.arc[turn_edge.start] >= args.pause_turn_at):
            pause_injected = True
            correction.protection_stop()
            record_turn(stamp, "procedure_pause", pose=list(pose))
        if safety and not correction.protected and idle_request is None:
            correction.protection_stop()
            record_turn(stamp, "rear_or_front_protection", pose=list(pose))
        nominal = route.subgoal(station)
        wall = time.monotonic()
        fresh = pending if pending is not None and wall - last_command < .45 else None
        candidate = trace.read(wall, (fresh.linear.x, fresh.angular.z) if fresh else None)
        ack = bool(idle_request is not None and idle_request.done()
                   and idle_request.result() is not None and idle_request.result().success)
        if ack and correction.protected and review:
            rejoin = correction.turn.forward_goal(pose, rejoin=True, stopped_s=dw,
                                                  live_clearance=local, attempted=correction.attempts)
            if rejoin is not None:
                ack = review.ready(node, stamp, pose, rejoin, record_turn, {
                    "task": INSTRUCTION, "phase": turn_edge.name,
                    "required_rows_covered": all(evidence.covered(p) for p in evidence.passages),
                    "reason": "north_turn_protection", "candidate_relative_bearing_deg":
                        math.degrees(math.remainder(math.atan2(rejoin.pose[1]-y,rejoin.pose[0]-x)-yaw,math.tau)),
                })
        decision = correction.step(pose, stamp, wall, nominal, candidate, local,
                                   contact_clear=contacts == contact, stopped_s=dw, idle_ack=ack)
        if decision.reason != last_reason and decision.reason in (
                "local_evidence_missing", "stale_prediction", "waiting_for_verified_rejoin", "predicted_obstacle",
                "corridor_protection", "no_verified_forward_goal"):
            record_turn(stamp, decision.reason, pose=list(pose))
        last_reason = decision.reason
        if decision.request_idle:
            if recoveries < 2 and idle_client.service_is_ready():
                idle_request = idle_client.call_async(Trigger.Request())
                record_turn(stamp, "verify_stopped", pose=list(pose), stopped_s=dw)
        if decision.goal is not None:
            if decision.reason == "upper_layer_rejoin":
                if review:
                    review.consume(stamp, record_turn, decision.goal)
                recoveries += 1
                idle_request = None
                safety = None
                node.instruction_pub.publish(String(data=task["instruction"]))
            record_turn(stamp, decision.reason, pose=list(pose), goal=list(decision.goal),
                        predicted_deviation_m=decision.predicted_deviation_m)
            publish_goal(decision.goal, turn_edge.name)
        if decision.allow_motion and fresh is not None:
            return fresh
        return Twist()

    def relay():
        nonlocal gate_state
        nonlocal last_gate_hold, last_gate_reason
        if not active:
            msg = Twist()
        elif correction and phase == turn_index:
            msg = guarded_turn()
        elif safety:
            msg = Twist()
        elif policy:
            msg = pending if pending is not None and time.monotonic() - last_command < .45 else Twist()
        else:
            msg = expert_command(route, odom, node.rec.latest_scan, index, args.speed)
        if active and gate_state is not None and gate_state.hold != last_gate_hold:
            record_turn(node.sim_now(), "local_safety_hold" if gate_state.hold else "local_safety_release",
                        reason=gate_state.reason, min_range_m=gate_state.min_range_m,
                        scan_age_s=gate_state.age_s, safety_owner="local_scan")
            last_gate_hold = gate_state.hold
        if gate_state is not None and gate_state.reason != last_gate_reason:
            last_gate_reason = gate_state.reason
        if active:
            gate_state = safety_gate.update(latest_scan,node.sim_now())
            msg = safety_gate.filter(msg)
        node.cmd_pub.publish(msg)

    node.create_subscription(Twist, "/v8/headland_policy_cmd", receive_cmd, 10)
    node.create_subscription(String, POLICY_SAFETY_STOP, receive_stop, 10)
    node.create_timer(.05, relay)
    if not node.spin_until(lambda: node.latest_odom is not None and
                           (not policy or goal_pub.get_subscription_count() == 1), 8, wall_guard=45):
        raise RuntimeError("missing simulator or policy")
    if len(node.get_publishers_info_by_topic("/cmd_vel")) != 1:
        raise RuntimeError("probe must own sole cmd_vel publisher")
    spawn = (SPAWN[0] + args.offset, SPAWN[1], SPAWN[2] + math.radians(args.yaw_deg))
    if args.turn_start:
        spawn = tuple(args.turn_start)
        phase, index = turn_index, turn_edge.start
    task = {"name": f"v8_a_full_patrol_{route.order}", "scene": "orchard",
            "scene_id": scene["scene_id"], "task_type": "full_orchard_patrol",
            "destination_prim": DESTINATION,
            "spawn": spawn, "goal": PARK, "instruction": args.driving_prompt or INSTRUCTION,
            "layout_id": scene["base_layout_id"], "lighting_id": scene["lighting_id"],
            "split": "development" if policy else "train"}
    reason = EpisodeStart(node).confirm(task, spawn, lambda: node.latest_odom)
    if reason:
        raise RuntimeError(reason)
    if not node.spin_until(lambda: node.physics.count(scene["scene_id"], node.sim_now()) is not None,
                           3, wall_guard=15):
        raise RuntimeError("missing contact telemetry")
    contact = node.physics.count(scene["scene_id"], node.sim_now())
    odom = node.latest_odom
    start = odom[0]
    last_station_update = start
    node.start(task, PARK[:2])
    active = True

    def ask(trigger,stamp,next_phase):
        if not planner:return
        hits=[dict(keyframe=e["keyframe"],goal=e["goal"]) for e in correction_events if e["type"]=="memory_goal_applied"]
        feedback=[e["type"] for e in correction_events[-5:]]
        if review.verdict:feedback.append(review.verdict)
        feedback.extend([e["result"] for e in correction_events if e["type"]=="cloud_response"][-1:])
        if memory:
            hits.extend([{"frame":e.get("id"),"reason":e.get("reason")} for e in memory.events[-2:]])
        progress=dict(next=next_phase,phase=route.segments[phase].name,
                      coverage=evidence.metrics(),feedback=feedback,
                      route_phase=[seg.name for seg in route.segments])
        planner.request(trigger,route.spec,odom[1:4],progress,
                        routes if phase==3 else {chosen:route},hits,stamp-start)

    chosen=initial_key
    def check():
        nonlocal route, correction, turn_edge, geo_used, chosen
        nonlocal short_goal
        nonlocal odom, previous_stamp, index, phase, status, last_station_update, gate_goal, row1_entry, turn_start
        odom = node.latest_odom
        stamp, x, y, yaw = odom[:4]
        if stamp == previous_stamp:
            return False
        previous_stamp = stamp
        gate.add_pose(x, y, yaw)
        rx, sy = route.rows[route.numbers[0]][0]
        if (gate.crossed and row1_entry is None and sy <= y <= sy + .45
                and abs(x - rx) <= .45 and abs(math.remainder(yaw - SPAWN[2], math.tau)) <= math.radians(20)):
            row1_entry = [stamp, x, y, yaw]
        evidence.observe(node.rec, odom)
        if gate_goal:
            hold.update(odom)
        lo, hi = max(0, index - 12), min(len(route.points), index + 35)
        distance = np.linalg.norm(route.points[lo:hi] - [x, y], axis=1)
        nearest = lo + int(np.argmin(distance))
        if route.arc[nearest] - route.arc[index] >= .05:
            last_station_update = stamp
        index = max(index, nearest)
        segment = route.segments[phase]
        turn_complete = False
        if correction and phase == turn_index:
            remaining = route.arc[turn_edge.end] - route.arc[index]
            exit_pose = route.points[turn_edge.end]
            exit_heading = math.atan2(*(exit_pose-route.points[turn_edge.end-4])[::-1])
            close = math.dist((x, y), exit_pose) <= .55 and remaining <= .28
            aligned = abs(math.remainder(yaw-exit_heading, math.tau)) <= math.radians(15.)
            scan = laser_clearance(latest_scan, (x, y, yaw), stamp, SCAN_OFFSET[:2]) if close and aligned else None
            if scan is not None:
                connector = np.linspace((x, y), exit_pose, 12)
                verified = min(scan(connector), route.clearance.nearest(connector)[0]) >= .60
                turn_complete = verified and node.physics.count(scene["scene_id"], stamp) == contact
                if turn_complete:
                    record_turn(stamp, "turn_exit_verified", pose=[x,y,yaw], remaining_m=remaining)
        finish_turn = args.turn_start and phase == turn_index and turn_complete
        reached_segment_end = turn_complete if correction and phase == turn_index else index >= segment.end
        if reached_segment_end and phase < len(route.segments) - 1 and not finish_turn:
            if segment.row is not None and not evidence.covered(evidence.passages[route.numbers.index(segment.row)]):
                status = "partial_coverage"
            else:
                if planner:
                    choice=planner.accept(stamp-start,all(evidence.covered(p) for p in evidence.passages))
                    if phase==3 and len(routes)>1:
                        available=[key for key in routes if key not in planner.blocked]
                        if not available:
                            status="no_route"
                            return True
                        chosen=choice if choice in available else available[0]
                        route=routes[chosen]
                        current_goal_reset = chosen!="via3"
                        if current_goal_reset:
                            publish_goal(route.subgoal(route.arc[index]),route.segments[phase+1].name)
                        turn_edge=route.segments[turn_index]
                        correction=TurnExecution(NorthTurn(route.points[turn_edge.start:turn_edge.end+16],
                            lambda points: route.clearance.nearest(points)[0]))
                        record_turn(stamp,"route_selected",route_id=chosen,blocked=list(planner.blocked),
                                    source="deepseek" if choice==chosen else "local")
                    record_turn(stamp,"skill_handoff",source="deepseek" if choice==chosen else "local",
                                skill=route.segments[phase+1].name)
                phase += 1
                segment = route.segments[phase]
        if not phases or segment.name != phases[-1]["phase"]:
            event = {"phase": segment.name, "elapsed_s": stamp - start, "sim_s": stamp,
                     "pose": [x, y, yaw], "controller": args.driver}
            phases.append(event)
            if planner and phase==5 and planner.blocked:
                planner.blocked=()
                record_turn(stamp,"route_reopened",edge="via3",source="injected_map",committed=chosen)
            if planner and phase<len(route.segments)-1:
                if phase==3 and args.out.name=="B_fork":
                    planner.blocked=("via3",)
                    record_turn(stamp,"route_blocked",edge="via3",source="injected_map")
                ask("route_blocked" if phase==3 and planner.blocked else
                    "subgoal_done" if phase else "new_instruction",stamp,phase+1)
            print(json.dumps(event), flush=True)
            if phase == turn_index:
                turn_start = stamp
        if not source or stamp - source[-1][0] > .5:
            source.append([stamp, x, y, yaw, float(route.arc[index]), phase])
        contact_now = node.physics.count(scene["scene_id"], node.sim_now())
        if contact_now is None:
            status = "missing_contact_data"
        elif contact_now != contact:
            status = "contact_guard"
        elif float(distance.min()) > .82 and (not correction or phase != turn_index):
            status = "corridor_guard"
        elif correction and phase == turn_index and float(distance.min()) > correction.turn.rejoin_limit_m:
            status = "corridor_guard"
        elif safety and (not correction or phase != turn_index):
            status = "policy_safety_stop"
        elif route.in_west_corridor(x, y):
            status = "excluded_west_corridor"
        elif finish_turn:
            status = "turn_passed"
        elif phase > 1 and row1_entry is None and not args.turn_start:
            status = "wrong_row1_entry"
        elif phase >= len(route.segments) - 2 and not gate_goal and not args.turn_start:
            gate_goal = gate.crossed and row1_entry is not None and all(evidence.covered(p) for p in evidence.passages)
            if not gate_goal:
                status = "partial_coverage"
        if status != "timeout":
            return True
        if gate_goal and phase == len(route.segments) - 1 and hold.duration >= 1.:
            status = "succeeded"
        elif stamp - last_station_update > 12.:
            status = "stalled"
        elif correction and phase == turn_index:
            pass  # The turn relay issues the verified local target.
        else:
            if (not geo_used and args.out.name.endswith("_geo") and segment.name=="row_3_transit"
                and route.arc[segment.end]-route.arc[index]>3. and current_goal and latest_scan is not None
                and not gate_state.hold):
                plan=propose((x,y,yaw),current_goal,route.points,route.arc,np.asarray(latest_scan.ranges),route.clearance)
                if "goal" in plan:
                    geo_used=short_goal=True
                    record_turn(stamp,"geometry_goal_applied",goal=plan["goal"],original_goal=current_goal)
                    publish_goal(tuple(plan["goal"]),segment.name)
                    return False
            suggestion = None
            if memory and segment.name.endswith("_transit") and route.arc[segment.end]-route.arc[index] > 3.:
                suggestion = memory.tick(node, odom, current_goal, PARK, route.points, route.arc, route.clearance)
            if suggestion is not None:
                record_turn(stamp, "memory_goal_applied", goal=list(suggestion), keyframe=memory.events[-1]["id"],
                            original_goal=current_goal)
                short_goal = True
                publish_goal(suggestion, segment.name)
                return False
            if current_goal is not None and (current_goal == PARK or
                    math.dist((x,y),current_goal[:2]) >= (.45 if short_goal else 1.2)):
                return False
            short_goal = False
            station = route.arc[index]
            # Final docking becomes actionable only when the measured coverage is complete.
            candidate = route.subgoal(station)
            if candidate != PARK or gate_goal:
                publish_goal(candidate, segment.name)
        return status != "timeout"

    budget = 110. if args.turn_start else float(route.arc[-1]) / .28 + 35.
    try:
        node.spin_until(check, budget, wall_guard=max(840., budget * 2.4))
    finally:
        active = False
        if rclpy.ok():
            node.cmd_pub.publish(Twist())
    elapsed = node.sim_now() - start
    if planner:
        planner.pool.shutdown()
        planner.accept(elapsed,False,False)
    if review:
        review.close()
    if memory:
        memory.close()
        live.pool.shutdown()
    if status == "timeout" and elapsed < budget - .2:
        status = "wall_timeout"
    node.spin_until(lambda: False, 1.25, wall_guard=12)
    last = node.latest_odom
    result = {"route": route.describe(), "driver": args.driver, "status": status,
              "scene_id": scene["scene_id"], "spawn": spawn, "goal": PARK,
              "active_sim_s": elapsed, "coverage": evidence.metrics(),
              "coverage_half_width_m": args.coverage_half_width,
              "slow_decisions": [json.loads(l) for l in planner.file.read_text().splitlines()] if planner and planner.file.exists() else [],
              "transit_route": chosen,
              "memory_events": memory.events if memory else [],
              "correction_events": correction_events, "turn_only": bool(args.turn_start),
              "north_turn_entered": turn_controlled,
              "north_turn_elapsed_s": None if turn_start is None else (start + elapsed - turn_start),
              "exit_verified": gate.crossed, "row1_south_entry": row1_entry,
              "destination_prim": DESTINATION, "parking_gate": gate_goal,
              "final_pose": list(last[1:4]), "stop_hold_s": hold.duration,
              "final_distance_m": math.dist(last[1:3], PARK[:2]),
              "final_heading_error_deg": abs(math.degrees(math.remainder(last[3] - PARK[2], math.tau))),
              "obstacle_contact": node.physics.count(scene["scene_id"], node.sim_now()) != contact,
              "camera_frames": len(node.rec.t), "phase_transitions": phases, "goal_events": goals,
              "safety": safety, "last_progress_m": float(route.arc[index]), "trajectory": source,
              "odometry_reference": "simulator_world", "initial_sim_s": start,
              "resolved_task": route.spec, "user_instruction": INSTRUCTION, "policy_instruction": task["instruction"]}
    observed_gap, observed_nearest = route.clearance.nearest([row[1:3] for row in source])
    result.update(observed_clearance_m=observed_gap, observed_nearest=observed_nearest)
    run_id = args.out.name
    for current, following in zip(phases, phases[1:]):
        edge = next(item for item in result["route"]["segments"] if item["name"] == current["phase"])
        experience_events.append((edge["name"], "traversed", {
            "length_m": edge["length_m"], "sim_duration_s": following["sim_s"] - current["sim_s"],
            "entry_pose": current["pose"], "exit_pose": following["pose"], "run": run_id,
        }))
    finished = phases[-1]["phase"] if phases else route.segments[0].name
    if status == "succeeded":
        edge = result["route"]["segments"][-1]
        experience_events.append((finished, "traversed", {
            "length_m": edge["length_m"], "sim_duration_s": elapsed - phases[-1]["elapsed_s"],
            "entry_pose": phases[-1]["pose"], "exit_pose": result["final_pose"], "run": run_id,
        }))
    elif status in ("corridor_guard", "stalled", "policy_safety_stop", "contact_guard"):
        experience_events.append((finished, "policy_failure", {
            "status": status, "pose": result["final_pose"], "sim_duration_s": elapsed,
            "obstacle_contact": result["obstacle_contact"], "run": run_id,
        }))
    experience_events.append((finished, "verification", {
        "status": status, "covered_rows": [int(row) for row, info in result["coverage"].items() if info["covered"]],
        "obstacle_contact": result["obstacle_contact"], "parking_passed": status == "succeeded",
        "final_distance_m": result["final_distance_m"], "run": run_id,
    }))
    task["agri_score"] = result
    result["episode"] = node.stop(status == "succeeded", status)
    result["experience_events"] = []
    if policy:
        for sequence, (edge, kind, detail) in enumerate(experience_events, 1):
            detail["episode"] = str(result["episode"])
            route.ledger.record(run_id, sequence, edge, kind, detail)
            result["experience_events"].append({"edge": edge, "kind": kind, **detail})
    result["experience_after"] = route.ledger.history()
    args.out.joinpath("metrics.json").write_text(json.dumps(result, indent=2, ensure_ascii=False))
    print(json.dumps({k: result[k] for k in ("status", "final_pose", "active_sim_s",
                                            "camera_frames", "stop_hold_s", "episode")}), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--colliders", type=Path, required=True)
    parser.add_argument("--instruction")
    parser.add_argument("--order", choices=ORDERS)
    parser.add_argument("--driver", choices=["expert", "policy"], default="expert")
    parser.add_argument("--offset", type=float, default=0.)
    parser.add_argument("--yaw-deg", type=float, default=0.)
    parser.add_argument("--speed", type=float, default=.48, choices=[.42, .48])
    parser.add_argument("--survey", action="store_true")
    parser.add_argument("--checkpoint-info", type=Path)
    parser.add_argument("--driving-prompt")
    parser.add_argument("--coverage-half-width", type=float, default=.62)
    parser.add_argument("--correction-trace", type=Path)
    parser.add_argument("--p2-memory", type=Path)
    parser.add_argument("--p2-cloud-bank", type=Path)
    parser.add_argument("--turn-start", type=float, nargs=3)
    parser.add_argument("--pause-turn-at", type=float)
    args = parser.parse_args()
    scene = json.loads(SCENE.joinpath("metadata.json").read_text())
    colliders = json.loads(args.colliders.read_text())
    if args.survey:
        result = [Route(scene, order, colliders).describe() for order in ORDERS]
        args.out.write_text(json.dumps(result, indent=2))
        return
    if (args.turn_start or args.pause_turn_at is not None) and not args.correction_trace:
        parser.error("turn diagnostics require correction and the VLA prediction trace")
    if not .60 <= args.coverage_half_width <= .82:
        parser.error("coverage half width outside verified corridor")
    if not args.order or abs(args.offset) > .28 or abs(args.yaw_deg) > 6:
        parser.error("the order and an in-envelope garage start are required")
    from instruction import resolve
    spec=resolve(args.instruction) if args.instruction else None
    route = Route(scene, args.order, colliders, args.checkpoint_info,specification=spec)
    (args.out/"resolved.json").write_text(json.dumps(route.spec,ensure_ascii=False))
    rclpy.init()
    node = Collector(SimpleNamespace(out=args.out, depth=False, fps=4, no_scan=False))
    try:
        run(node, route, scene, args)
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
