"""现有专家和 VLA 评测共用的 AgriGen 任务适配与评分。"""

import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from vla.task_protocol import REFINED_V2, BranchProgress, ParkingHold


def agri_tasks(path, document):
    if "agri_scene_schema" not in document:
        return None
    if document["agri_scene_schema"] != 1 or document.get("metadata") != "metadata.json":
        raise ValueError(f"{path}: 未知 AgriGen 任务格式")
    metadata_path = Path(path).resolve().with_name("metadata.json")
    scene = json.loads(metadata_path.read_text(encoding="utf-8"))
    if (document["scene_id"], document["base_layout_id"]) != (scene["scene_id"], scene["base_layout_id"]):
        raise ValueError(f"{path}: 任务与场景 ID 不匹配")
    navigation = scene["navigation"]
    expected = {task["name"]: task for task in navigation["tasks"]}
    zones = {zone["id"]: zone for zone in navigation["parking_zones"]}
    tasks = []
    seen = set()
    for task in document["tasks"]:
        name = task["name"]
        if name in seen or expected.get(name) != task:
            raise ValueError(f"{path}: 任务 {name} 重复或与场景真值不匹配")
        seen.add(name)
        result = dict(task, scene=scene["scene_type"], scene_id=scene["scene_id"],
                      base_layout_id=scene["base_layout_id"], layout_id=scene["base_layout_id"],
                      layout_json=str(metadata_path), layout_seed=scene["seed"],
                      lighting_id=scene["lighting_id"])
        if task.get("parking_zone_id"):
            zone = zones[task["parking_zone_id"]]
            result["stop_zone"] = zone
            result["other_zones"] = [z for z in zones.values()
                                     if z["lane_id"] == zone["lane_id"] and z["id"] != zone["id"]]
        tasks.append(result)
    return tasks


class PhysicsMonitor:
    """记录桥接累计的 PhysX 车体与作物/垄接触次数。"""

    def __init__(self):
        self.sample = None

    def receive(self, message):
        self.sample = json.loads(message.data)

    def count(self, scene_id, stamp):
        sample = self.sample
        if sample and sample["scene_id"] == scene_id and abs(sample["stamp"] - stamp) <= 0.25:
            return sample["obstacle_contacts"]
        return None


class TaskScore:
    def __init__(self, task):
        self.task = task
        self.zone = task.get("stop_zone")
        acceptance = task.get("acceptance", {})
        self.radius = acceptance.get("goal_radius_m", self.zone["radius"] if self.zone else 0.4)
        self.hold_s = acceptance.get("hold_s", self.zone["hold_s"] if self.zone else 1.0)
        self.speed_limit = acceptance.get("stop_speed_mps", self.zone["stop_speed_mps"] if self.zone else 0.05)
        self.goal_yaw = task["goal"][2] if "yaw_deg" in acceptance else None
        self.heading_limit = math.radians(acceptance.get("yaw_deg", 180))
        self.yaw_rate_limit = acceptance.get("stop_yaw_rate_rad_s", math.inf)
        self.branch = acceptance.get("branch")
        self.seen_headland = False
        self.branch_progress = 0.0
        self.center = self.zone["center"] if self.zone else task["goal"][:2]
        self.hold_start = {}
        self.stopped_plant_id = None
        self.last_odom = None
        self.success = False
        self.error = math.inf
        self.parking = None
        self.progress = None
        if task.get("task_protocol") == REFINED_V2:
            if task.get("baseline_task") == "T3":
                # The protocol targets the parking reference pose stored in goal.
                self.center = task["goal"][:2]
                self.parking = ParkingHold(self.center, self.goal_yaw, self.radius, self.heading_limit,
                                           self.speed_limit, self.yaw_rate_limit, self.hold_s)
            if self.branch:
                self.progress = BranchProgress(self.branch["entry_xy"], self.branch["center_band_m"],
                                               task["goal"][2])

    def update(self, odom):
        stamp, x, y, yaw, speed, yaw_rate = odom
        if self.last_odom and stamp == self.last_odom[0]:
            return self.success
        xy = (x, y)
        measured_speed = abs(speed)
        if self.last_odom:
            dt = stamp - self.last_odom[0]
            if 0 < dt <= 0.25:
                measured_speed = max(measured_speed, math.dist(xy, self.last_odom[1:3]) / dt)
            else:
                self.hold_start.clear()
        self.last_odom = odom
        self.error = math.dist(xy, self.center)
        if self.parking is not None:
            self.parking.update(odom)
            if self.parking.first_success is not None:
                self.success = True
                self.stopped_plant_id = self.task.get("plant_id")
                return True
        if self.progress is not None:
            self.progress.update(odom)
            self.branch_progress = self.progress.progress
            self.success = self.branch_progress >= self.branch["min_progress_m"]
            return self.success
        if self.branch:
            entry_x, entry_y = self.branch["entry_xy"]
            self.seen_headland |= x > entry_x
            heading = abs(math.remainder(yaw - self.task["goal"][2], math.tau))
            if self.seen_headland and abs(y - entry_y) <= self.branch["center_band_m"] and heading <= math.pi / 2:
                self.branch_progress = max(self.branch_progress, entry_x - x)
            self.success = self.branch_progress >= self.branch["min_progress_m"]
            return self.success
        zones = [] if self.parking is not None else [(None, self.error, self.radius)]
        zones.extend((z["plant_id"], math.dist(xy, z["center"]), z["radius"])
                     for z in self.task.get("other_zones", ()))
        aligned = self.goal_yaw is None or abs(math.remainder(yaw - self.goal_yaw, math.tau)) <= self.heading_limit
        for plant_id, distance, radius in zones:
            if (measured_speed <= self.speed_limit and distance <= radius and abs(yaw_rate) <= self.yaw_rate_limit
                    and (plant_id is not None or aligned)):
                start = self.hold_start.setdefault(plant_id, stamp)
                if stamp - start >= self.hold_s:
                    if plant_id is None:
                        self.success = True
                        self.stopped_plant_id = self.task.get("plant_id")
                    elif not self.success:
                        self.stopped_plant_id = plant_id
            else:
                self.hold_start.pop(plant_id, None)
        return self.success
