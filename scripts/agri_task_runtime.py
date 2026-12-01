"""现有专家和 VLA 评测共用的 AgriGen 任务适配与评分。"""

import json
import math
from pathlib import Path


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
        self.radius = self.zone["radius"] if self.zone else 0.4
        self.hold_s = self.zone["hold_s"] if self.zone else 1.0
        self.speed_limit = self.zone["stop_speed_mps"] if self.zone else 0.05
        self.center = self.zone["center"] if self.zone else task["goal"][:2]
        self.hold_start = {}
        self.stopped_plant_id = None
        self.last_odom = None
        self.success = False
        self.error = math.inf

    def update(self, odom):
        stamp, x, y, _, speed, _ = odom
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
        zones = [(None, self.error, self.radius)]
        zones.extend((z["plant_id"], math.dist(xy, z["center"]), z["radius"])
                     for z in self.task.get("other_zones", ()))
        for plant_id, distance, radius in zones:
            if measured_speed <= self.speed_limit and distance <= radius:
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
