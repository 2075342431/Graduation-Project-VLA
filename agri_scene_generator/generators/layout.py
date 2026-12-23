"""把配置解析成可导出与可验证的场景数据。"""

import hashlib
import json
import math
import random

from .geometry import RowPath, offset
from .facilities import build_beds, growing_area
from .navigation import make_navigation
from .orchard import add_headland_connections, orchard_environment
from .surface import build_surface


def digest(value):
    data = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(data.encode()).hexdigest()[:20]


def build_rows(layout):
    kind = layout["type"]
    if kind == "custom":
        return [RowPath(row["id"], tuple(map(tuple, row["points"]))) for row in layout["rows"]]
    ids = [f"row_{i:02d}" for i in range(1, layout["row_count"] + 1)]
    if kind == "arc":
        angle = layout["arc_length"] / layout["radius"]
        return [RowPath.circle(name, tuple(layout["center"]),
                               layout["radius"] + i * layout["row_spacing"],
                               math.radians(layout["start_angle_deg"]), angle)
                for i, name in enumerate(ids)]
    angle = math.radians(layout["heading_deg"])
    tangent = math.cos(angle), math.sin(angle)
    spacing = layout.get("row_spacing", layout["ridge_width"] + layout.get("aisle_width", 0.0))
    starts = [offset(layout["origin"], tangent, left=i * spacing) for i in range(len(ids))]
    return [RowPath(name, (start, offset(start, tangent, forward=layout["length"])))
            for name, start in zip(ids, starts)]


def build_ridges(rows, layout):
    width, height = layout.get("ridge_width", 0), layout.get("ridge_height", 0)
    if not width:
        return []
    ridges = []
    for row in rows:
        (x0, y0), (x1, y1) = row.points
        ridges.append({"id": f"ridge_{row.id}", "row_id": row.id, "shape": "box",
                       "center": [(x0 + x1) / 2, (y0 + y1) / 2, height / 2],
                       "size": [row.length, width, height], "yaw": math.atan2(y1 - y0, x1 - x0)})
    return ridges


def plant_rows(rows, config, assets):
    vegetation = config["vegetation"]
    variants = list(assets["plants"])
    spacing = vegetation["plant_spacing"]
    jitter = vegetation["position_jitter"]
    bed = config.get("beds")
    ground = bed["height"] if bed else config["layout"].get("ridge_height", 0)
    ridge_half_width = (bed["width"] * bed["top_fraction"] if bed else config["layout"].get("ridge_width", 0)) / 2
    plants, obstacles = [], []
    for row in rows:
        count = vegetation["plants_per_row"] or math.floor((row.length + 1e-8) / spacing) + 1
        remaining = row.length - (count - 1) * spacing
        if remaining < -1e-8:
            raise ValueError(f"{row.id}: 行长 {row.length:.3f} m，{count} 株按 {spacing:g} m 株距"
                             f"需要 {(count - 1) * spacing:.3f} m")
        for i in range(count):
            ident = f"{row.id}_plant_{i + 1:03d}"
            # 每个槽位独立取样。提高缺株率只删除植株，保留下来的姿态与资产保持一致。
            rng = random.Random(f"{config['seed']}:{ident}")
            if rng.random() < vegetation["missing_rate"]:
                continue
            along = max(0.0, remaining / 2) + i * spacing
            p, tangent = row.pose(along)
            forward, lateral = rng.uniform(-jitter, jitter), rng.uniform(-jitter, jitter)
            if ridge_half_width:
                # 严格容纳整行株距时，首尾株可能落在垄端。抖动约束在种植面内。
                forward = min(row.length - along, max(-along, forward))
                lateral = min(ridge_half_width, max(-ridge_half_width, lateral))
            x, y = offset(p, tangent, forward, lateral)
            scale = rng.uniform(*vegetation["scale_range"])
            yaw = rng.uniform(*vegetation["yaw_range_deg"])
            if "orchard" in config:
                yaw += math.degrees(math.atan2(tangent[1], tangent[0]))
            variant = rng.choice(variants)
            asset = assets["plants"][variant]
            z = ground + asset["ground_offset"] * scale
            collision = asset["collision"]
            obstacle = {
                "id": f"collision_{ident}", "plant_id": ident, "row_id": row.id,
                "shape": "cylinder", "center": [x, y, ground + scale * collision["height"] / 2.0],
                "radius": scale * collision["radius"], "height": scale * collision["height"],
                "clearance_radius": scale * asset["clearance_radius"],
            }
            plants.append({
                "id": ident, "row_id": row.id, "slot": i + 1, "row_arclength": along,
                "crop_type": vegetation["crop_type"], "variant_id": variant,
                "position": [x, y, z], "yaw_deg": yaw, "scale": scale,
                "visual_radius": scale * asset["geometry"]["canopy_radius"],
                "visual_height": scale * asset["geometry"]["height"],
                "obstacle_id": obstacle["id"],
            })
            obstacles.append(obstacle)
    return plants, obstacles


def build_scene(config, assets):
    rows = build_rows(config["layout"])
    plants, obstacles = plant_rows(rows, config, assets)
    obstacles.extend(build_ridges(rows, config["layout"]))
    orchard, agriculture = None, None
    if config.get("beds"):
        beds = build_beds(rows, config["beds"])
        agriculture, barriers = growing_area(rows, beds, config)
        obstacles.extend(beds + barriers)
    if "orchard" in config:
        orchard, poles = orchard_environment(rows, config)
        obstacles.extend(poles)
    # 基础布局由空间分布定义。光照、贴图和作物外观可在测试集中作配对变体。
    crop_rows = [{"id": row.id, "points": row.points, "length": row.length} for row in rows]
    layout_facts = {
        "rows": [row.points for row in rows],
        "plants_xy": [plant["position"][:2] for plant in plants],
        "terrain": [config["terrain"][key] for key in ("length", "width")],
        "ridges": [o for o in obstacles if o["shape"] == "box"],
    }
    if orchard:
        layout_facts.update(headlands=orchard["headlands"], facilities=poles)
    if agriculture:
        layout_facts.update(beds=beds, barriers=barriers, service_areas=agriculture.get("service_areas", []))
    layout_id = "layout_" + digest(layout_facts)
    scene = {
        "schema_version": 1, "scene_id": "agri_" + digest([config, assets]),
        "base_layout_id": layout_id, "scene_type": config["scene_type"], "seed": config["seed"],
        "coordinates": {"units": "m", "up_axis": "Z", "origin": "terrain_lower_left",
                        "handedness": "right", "heading": "CCW from +X"},
        "terrain": config["terrain"], "assets": assets,
        "lighting_id": config["lighting"]["preset"], "crop_rows": crop_rows,
        "plant_instances": plants, "obstacles": obstacles,
    }
    if orchard:
        scene["environment"] = orchard
    if "surface" in config:
        scene["surface"] = build_surface(config)
    if agriculture:
        scene["agriculture"] = agriculture
    if config.get("navigation") is not None:
        scene["navigation"] = make_navigation(rows, plants, config["navigation"])
        if orchard and config["navigation"]["mode"] == "auto":
            add_headland_connections(scene["navigation"], orchard)
        if agriculture and agriculture["kind"] == "greenhouse" and config["navigation"]["mode"] == "auto":
            add_greenhouse_entrance(scene["navigation"], agriculture)
    return scene


def add_greenhouse_entrance(nav, agriculture):
    x0, _, x1, _ = agriculture["bounds"]
    y = sum(agriculture["egress_y"]) / 2
    start = [x0 - .85, y, 0]
    goal = [x1 + .85, y, 0]
    points = [start[:2], goal[:2]]
    nav["tasks"].append({"name": "greenhouse_transit", "task_type": "follow_lane", "spawn": start,
                         "goal": goal, "centerline": points,
                         "instruction": "Enter the greenhouse along the central aisle and exit through the far door.",
                         "timeout_sim": max(90, (x1 - x0) / .26 + 20)})
    nav["entrances"] = [{"id": "greenhouse_central_aisle", "centerline": points}]
