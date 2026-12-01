"""导航通道、目标区和专家参考路径。"""

import math

from .geometry import RowPath, offset


def lane_paths(rows, nav):
    if nav["mode"] == "manual":
        return [(RowPath(lane["id"], tuple(map(tuple, lane["centerline"]))), None)
                for lane in nav["lanes"]]
    if len(rows) < 2:
        raise ValueError("navigation.auto: 至少需要两条作物行")
    lanes = []
    for i, (a, b) in enumerate(zip(rows, rows[1:]), start=1):
        ident = f"lane_{i:02d}"
        if a.arc:
            center, radius, start, angle = a.arc
            path = RowPath.circle(ident, center, (radius + b.arc[1]) / 2, start, angle)
        else:
            points = tuple(((p[0] + q[0]) / 2, (p[1] + q[1]) / 2) for p, q in zip(a.points, b.points))
            path = RowPath(ident, points)
        lanes.append((path, {a.id, b.id}))
    return lanes


def pose(path, distance):
    point, tangent = path.pose(distance)
    return [*point, math.atan2(tangent[1], tangent[0])]


def expert_approach(path, distance, lateral, approach_length):
    start = distance - approach_length
    steps = max(2, math.ceil(approach_length / 0.15))
    prefix = [point for point, s in zip(path.points, path.lengths)
              if s * path.length / path.lengths[-1] < start - 1e-8]
    limits = [start + approach_length * i / steps for i in range(steps + 1)]
    for s in limits:
        p, tangent = path.pose(s)
        f = (s - start) / approach_length
        prefix.append(offset(p, tangent, left=lateral * f * f * (3 - 2 * f)))
    return prefix


def nearby_plants(path, plants, row_ids):
    candidates = {1: [], -1: []}
    for plant in plants:
        if row_ids is not None and plant["row_id"] not in row_ids:
            continue
        dist, along, side = path.locate(plant["position"][:2])
        # 投影落在端点外的植株不属于这段行驶路径。
        if abs(side) < 1e-7 or dist > abs(side) + 0.10:
            continue
        candidates[1 if side > 0 else -1].append((dist, along, plant))
    for side, records in candidates.items():
        if not records:
            continue
        if row_ids is None:
            closest = min(records, key=lambda item: item[0])[2]["row_id"]
            records = [item for item in records if item[2]["row_id"] == closest]
        for ordinal, (distance, along, plant) in enumerate(sorted(records, key=lambda x: x[1]), 1):
            yield side, ordinal, distance, along, plant


def make_navigation(rows, plants, nav):
    lanes, zones, tasks = [], [], []
    for path, row_ids in lane_paths(rows, nav):
        entry, exit = pose(path, 0), pose(path, path.length)
        lane = {"id": path.id, "centerline": path.points, "entry": entry, "exit": exit}
        lane["adjacent_row_ids"] = sorted(row_ids or [])
        lanes.append(lane)
        tasks.append({"name": f"{path.id}_follow", "task_type": "follow_lane", "lane_id": path.id,
                      "spawn": entry, "goal": exit, "centerline": path.points,
                      "instruction": "Follow the lane to its end.",
                      "instruction_zh": "沿通道行驶至出口。",
                      "timeout_sim": max(30, path.length / 0.2 + 10)})
        if not nav["parking"]:
            continue
        for side, ordinal, distance, along, plant in nearby_plants(path, plants, row_ids):
            if along < nav["approach_length"] + 1e-6:
                continue
            lateral = side * min(nav["parking_offset"], distance)
            reference = expert_approach(path, along, lateral, nav["approach_length"])
            position = reference[-1]
            yaw = pose(path, along)[2]
            region_id = f"zone_{path.id}_{plant['id']}"
            zone = {"id": region_id, "lane_id": path.id, "plant_id": plant["id"],
                    "center": position, "radius": nav["parking_radius"],
                    "hold_s": nav["stop_hold_s"], "stop_speed_mps": nav["stop_speed_mps"],
                    "side": "left" if side > 0 else "right", "ordinal": ordinal}
            zones.append(zone)
            crop = plant["crop_type"].replace("_", " ")
            crop_zh = {"apple_tree": "苹果树", "cabbage": "卷心菜", "tomato": "番茄"}.get(plant["crop_type"], crop)
            side_zh = "左" if side > 0 else "右"
            tasks.append({
                "name": f"{path.id}_stop_{zone['side']}_{ordinal:02d}", "task_type": "stop_at_crop",
                "lane_id": path.id, "plant_id": plant["id"], "parking_zone_id": region_id,
                "target": plant["id"], "spawn": entry, "goal": [*position, yaw], "centerline": reference,
                "instruction": f"Stop beside {crop} number {ordinal} on the {zone['side']}.",
                "instruction_zh": f"停在{side_zh}侧第 {ordinal} 株{crop_zh}旁。",
                "timeout_sim": max(30, along / 0.2 + 10),
            })
    return {"settings": nav, "lanes": lanes, "parking_zones": zones, "tasks": tasks,
            "spawn": lanes[0]["entry"]}
