"""Build and score a versioned acquisition plan for the refined orchard."""

import hashlib
import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path

import h5py
import numpy as np

from vla.data.artifacts import file_sha256 as fingerprint
from vla.task_protocol import REFINED_V2, BranchProgress, ParkingHold


def load_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def json_bytes(value):
    return (json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False) + "\n").encode()


@dataclass(frozen=True)
class CollectionSlot:
    key: str
    kind: str
    task: dict
    split: str
    speed: float
    lateral: float = 0.0
    yaw: float = 0.0
    branch_entry: tuple = ()
    trunk_xy: tuple = ()


def split_for(lanes, holdout):
    return "test" if holdout in lanes else "train"


class OrchardPlan:
    def __init__(self, config_path, workspace):
        self.config = load_json(config_path)
        cfg = self.config
        self.scene_dir = Path(workspace) / cfg["scene_dir"]
        self.metadata = load_json(self.scene_dir / "metadata.json")
        self.document = load_json(self.scene_dir / "tasks.json")
        if (cfg["schema_version"], cfg["name"]) not in ((1, "refined_orchard_v1"), (2, REFINED_V2)) or any(
            cfg[key] != source[key]
            for key in ("scene_id", "base_layout_id")
            for source in (self.metadata, self.document)
        ):
            raise ValueError("基线协议与生成场景 ID 不一致")
        if cfg["T3"]["landmark_reference"] != "parking_pose" or cfg["T4"]["enabled"]:
            raise ValueError("当前协议支持树旁参考位姿，T4 需要独立障碍场景协议")
        self.slots = {slot.key: slot for slot in self.build_slots()}
        self.revision = hashlib.sha256(json_bytes({
            "config": cfg, "slots": [asdict(slot) for slot in self.slots.values()],
        })).hexdigest()

    def build_slots(self):
        cfg = self.config
        holdout = cfg["holdout_lane"]
        nav = self.metadata["navigation"]
        lanes = {lane["id"]: lane for lane in nav["lanes"]}
        tasks = {task["name"]: task for task in nav["tasks"]}
        plants = {p["id"]: p for p in self.metadata["plant_instances"]}
        for condition in cfg["T1"]["conditions"]:
            for lane_id in condition.get("lanes", lanes):
                acceptance = {key: cfg["T1"][key] for key in ("goal_radius_m", "yaw_deg", "safety_front_m")}
                task = dict(tasks[f"{lane_id}_follow"], instruction="沿通道前进到尽头，到地头停下",
                            acceptance=acceptance)
                split = split_for((lane_id,), holdout)
                if lane_id == "lane_02" and condition["name"] == "right_offset":
                    split = "val"
                yield CollectionSlot(f"T1/{lane_id}/{condition['name']}", "T1", task, split,
                                     condition["speed"], condition["lateral"], condition["yaw"])
        for link in nav["headland_connections"]:
            origin, destination = link["from_lane"], link["to_lane"]
            original = tasks[link["id"]]
            for source, target, reverse in ((origin, destination, False), (destination, origin, True)):
                side = "右" if reverse else "左"
                task = dict(original, name=f"{source}_to_{target}_headland", lane_id=source,
                            instruction=f"到前方地头路口{side}转，进入相邻通道继续行驶")
                if reverse:
                    task.update(centerline=original["centerline"][::-1],
                                spawn=[*original["goal"][:2], 0.0],
                                goal=[*original["spawn"][:2], math.pi])
                yield CollectionSlot(f"T2/{source}/{target}", "T2", task, split_for((source, target), holdout),
                                     cfg["T2"]["speed"], branch_entry=tuple(lanes[target]["exit"][:2]))
        ordinal = cfg["T3"]["ordinal"]
        acceptance = {key: cfg["T3"][key] for key in
                      ("goal_radius_m", "hold_s", "yaw_deg", "stop_speed_mps", "stop_yaw_rate_rad_s")}
        for lane_id in lanes:
            for side, label in (("left", "左"), ("right", "右")):
                native = tasks[f"{lane_id}_stop_{side}_{ordinal:02d}"]
                task = dict(native, instruction=f"停在{label}侧第{ordinal}棵树旁", acceptance=acceptance)
                yield CollectionSlot(f"T3/{lane_id}/{side}_{ordinal:02d}", "T3", task,
                                     split_for((lane_id,), holdout), cfg["T3"]["speed"],
                                     trunk_xy=tuple(plants[native["plant_id"]]["position"][:2]))

    def collection_documents(self, slots, evaluate=False):
        tasks = {slot.task["name"]: slot.task for slot in slots}
        if self.config["name"] == REFINED_V2:
            tasks = {slot.task["name"]: dict(slot.task, task_protocol=REFINED_V2, baseline_task=slot.kind)
                     for slot in slots}
        if evaluate:
            for slot in slots:
                if slot.kind == "T2":
                    profile = self.config["T2"]
                    tasks[slot.task["name"]] = dict(tasks[slot.task["name"]], acceptance={"branch": {
                        "entry_xy": list(slot.branch_entry), "center_band_m": profile["branch_center_band_m"],
                        "min_progress_m": profile["min_branch_progress_m"],
                    }})
        nav = self.metadata["navigation"]
        merged = {task["name"]: task for task in nav["tasks"]}
        merged.update(tasks)
        metadata = dict(self.metadata, navigation=dict(nav, tasks=list(merged.values())))
        return dict(self.document, tasks=list(tasks.values())), metadata

    def matching_slot(self, source):
        with h5py.File(source, "r") as file:
            a = file.attrs
            if self.config["name"] == REFINED_V2 and a.get("task_protocol") != REFINED_V2:
                return None
            if (a.get("scene_id"), a.get("base_layout_id")) != (
                self.config["scene_id"], self.config["base_layout_id"],
            ):
                return None
            actual = tuple(float(a.get(key, float("nan"))) for key in
                           ("target_speed", "lateral_offset", "yaw_offset"))
            goal = np.asarray(a.get("goal_global", ()), dtype=np.float64)
            matches = [slot for slot in self.slots.values() if a.get("task_name") == slot.task["name"]
                       and a.get("task_type") == slot.task["task_type"]
                       and goal.shape == (2,) and np.allclose(goal, slot.task["goal"][:2], rtol=0, atol=1e-6)
                       and np.allclose((slot.speed, slot.lateral, slot.yaw), actual, rtol=0, atol=1e-5)]
            if len(matches) > 1:
                raise ValueError(f"采集条件映射歧义 {source}")
            return matches[0] if matches else None

    def audit(self, source, slot):
        task = slot.task
        with h5py.File(source, "r") as file:
            a = file.attrs
            t = file["t"][:]
            odom = file["odom"][:]
            score = json.loads(a.get("agri_score", "{}"))
            frames = len(t)
            if (frames < 2 or len(file["rgb_jpeg"]) != frames or file["scan"].shape != (frames, 360)
                    or file["cmd_at_img"].shape != (frames, 2) or len(file["odom_at_img"]) != frames
                    or odom.ndim != 2 or odom.shape[1] != 6 or len(odom) < 2
                    or not np.isfinite(t).all() or not np.isfinite(odom).all()
                    or np.any(np.diff(t) <= 0) or np.any(np.diff(odom[:, 0]) < 0)):
                raise ValueError(f"观测或里程计时序不完整 {source}")
            if self.config["name"] == REFINED_V2 and slot.kind == "T2":
                cutoff = float(a.get("supervision_end_sim", float("nan")))
                if not (len(t) and t[0] < cutoff <= odom[-1, 0]):
                    raise ValueError(f"缺少 T2 录制截止时间 {source}")
            metrics = {
                "frames": frames, "duration_sim_s": float(t[-1] - t[0]),
                "recorded_instruction": str(a.get("instruction", "")),
                "collector_success": bool(a.get("success", 0)),
                "status": str(a.get("status", "")),
                "physx_obstacle_contact": score.get("obstacle_contact"),
                "start_pose": odom[0, 1:4].tolist(), "final_pose": odom[-1, 1:4].tolist(),
            }
        clean = (metrics["collector_success"] and metrics["status"] == "succeeded"
                 and metrics["physx_obstacle_contact"] is False)
        goal = np.asarray(task["goal"])
        position = odom[:, 1:3]
        errors = np.linalg.norm(position - goal[:2], axis=1)
        yaw = np.abs(np.remainder(odom[:, 3] - goal[2] + math.pi, math.tau) - math.pi)
        metrics.update(final_distance_m=float(errors[-1]), final_yaw_error_deg=math.degrees(yaw[-1]))
        if slot.kind == "T1":
            cfg = self.config["T1"]
            accepted = clean and errors[-1] <= cfg["goal_radius_m"] and yaw[-1] <= math.radians(cfg["yaw_deg"])
        elif slot.kind == "T2":
            cfg = self.config["T2"]
            x, y = slot.branch_entry
            if self.config["name"] == REFINED_V2:
                branch = BranchProgress((x, y), cfg["branch_center_band_m"], goal[2])
                for row in odom:
                    branch.update(row)
                metrics.update(branch_entry_xy=[x, y], branch_progress_m=branch.progress)
                return bool(clean and branch.progress >= cfg["min_branch_progress_m"]), metrics
            returned = np.maximum.accumulate(position[:, 0] > x)
            in_branch = returned & (np.abs(position[:, 1] - y) <= cfg["branch_center_band_m"]) & (yaw <= math.pi / 2)
            progress = float((x - position[in_branch, 0]).max(initial=0.0))
            metrics.update(branch_entry_xy=[x, y], branch_progress_m=progress)
            accepted = clean and progress >= cfg["min_branch_progress_m"]
        else:
            cfg = self.config["T3"]
            if self.config["name"] == REFINED_V2:
                hold = ParkingHold(goal[:2], goal[2], cfg["goal_radius_m"], math.radians(cfg["yaw_deg"]),
                                   cfg["stop_speed_mps"], cfg["stop_yaw_rate_rad_s"], cfg["hold_s"])
                for row in odom:
                    hold.update(row)
                metrics.update(stationary_correct_s=hold.duration,
                               first_parked_sim=hold.first_success,
                               final_trunk_distance_m=math.dist(position[-1], slot.trunk_xy),
                               plant_id=task["plant_id"])
                return bool(clean and not score.get("wrong_object", False) and hold.duration >= cfg["hold_s"]), metrics
            speeds = np.abs(odom[:, 4])
            dt = np.diff(odom[:, 0])
            measured = np.zeros(len(dt))
            np.divide(np.linalg.norm(np.diff(position, axis=0), axis=1), dt, out=measured, where=dt > 0)
            speeds[1:] = np.maximum(speeds[1:], measured)
            inside = ((errors <= cfg["goal_radius_m"]) & (yaw <= math.radians(cfg["yaw_deg"]))
                      & (speeds <= cfg["stop_speed_mps"]) & (np.abs(odom[:, 5]) <= cfg["stop_yaw_rate_rad_s"]))
            inside[1:] &= dt <= 0.25
            last_bad = np.flatnonzero(~inside)
            start = int(last_bad[-1] + 1) if last_bad.size else 0
            held = float(odom[-1, 0] - odom[start, 0]) if start < len(odom) else 0.0
            metrics.update(stationary_correct_s=held,
                           final_trunk_distance_m=math.dist(position[-1], slot.trunk_xy),
                           plant_id=task["plant_id"])
            accepted = clean and not score.get("wrong_object", False) and held >= cfg["hold_s"]
        return bool(accepted), metrics
