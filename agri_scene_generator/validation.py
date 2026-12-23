"""检查布局、障碍净空与导航真值。"""

import itertools
import math

from .generators.geometry import (RowPath, bed_footprint, box_points, inside, obstacle_distance,
                                  point_in_box, point_in_polygon, polygon_edges, segment_distance, vector)


def inspect_scene(scene):
    issues = []

    def report(message, points, severity="error"):
        issues.append({"message": message, "points": [list(p[:2]) for p in points], "severity": severity})

    terrain = scene["terrain"]
    rows = [RowPath(row["id"], tuple(map(tuple, row["points"]))) for row in scene["crop_rows"]]
    plants = scene["plant_instances"]
    obstacles = scene["obstacles"]
    cylinders = [o for o in obstacles if o["shape"] == "cylinder"]
    plant_cylinders = [o for o in cylinders if "plant_id" in o]
    ridges = {o["row_id"]: o for o in obstacles if o["shape"] == "box" and "row_id" in o}
    beds = {o["row_id"]: o for o in obstacles if o["shape"] == "bed"}
    bed_tops = {ident: bed_footprint(bed, top=True) for ident, bed in beds.items()}
    clearances = scanned_obstacles(obstacles, clearance=True)
    for row in rows:
        outside = [p for p in row.points if not inside(p, terrain)]
        if outside:
            report(f"{row.id}: 作物行超出地面", outside)
        crossing = self_intersection(row.segments)
        if crossing:
            report(f"{row.id}: 作物行自相交", crossing)
    for first, second in itertools.combinations(rows, 2):
        crossing = next(((a, b, c, d) for a, b in first.segments for c, d in second.segments
                         if segment_distance(a, b, c, d) < 1e-8), None)
        if crossing is not None:
            report(f"{first.id} 与 {second.id}: 作物行相交", crossing)

    for plant, cylinder in zip(plants, plant_cylinders, strict=True):
        p = plant["position"]
        if not inside(p, terrain, cylinder["radius"]):
            report(f"{plant['id']}: 植株碰撞体超出地面", (p,))
        elif not inside(p, terrain, plant["visual_radius"]):
            report(f"{plant['id']}: 视觉外缘超出地面", (p,), "warning")
        ridge = ridges.get(plant["row_id"])
        if ridge is not None and not point_in_box(p, ridge):
            report(f"{plant['id']}: 植株中心超出所属种植垄 {ridge['id']}", (p,))
        if plant["row_id"] in bed_tops and not point_in_polygon(p, bed_tops[plant["row_id"]]):
            report(f"{plant['id']}: 植株不在所属种植床的平顶", (p,))
    for a, b in itertools.combinations(cylinders, 2):
        if math.dist(a["center"][:2], b["center"][:2]) < a["radius"] + b["radius"] - 1e-8:
            label = "植株" if "plant_id" in a and "plant_id" in b else "圆柱"
            report(f"{a.get('plant_id', a['id'])} 与 {b.get('plant_id', b['id'])}: {label}碰撞体重叠",
                   (a["center"], b["center"]))
    environment = scene.get("environment")
    if environment:
        for key in ("headlands", "tree_strips", "grass_alleys"):
            for index, points in enumerate(environment[key], 1):
                if not all(inside(p, terrain) for p in points):
                    report(f"{key}_{index}: 声明的地表区域超出地块", points)
        for obstacle in cylinders:
            if obstacle.get("kind") == "trellis_post" and not inside(
                    obstacle["center"], terrain, obstacle["radius"]):
                report(f"{obstacle['id']}: 棚架立柱越出地块", (obstacle["center"],))
        for line in environment["structures"]:
            if not all(inside(p, terrain, line["radius"]) for p in line["points"]):
                report(f"{line['id']}: 棚架拉线或滴灌线越出地块", line["points"])
    for ridge in ridges.values():
        corners = box_points(ridge)
        if not all(inside(p, terrain) for p in corners):
            report(f"{ridge['id']}: 种植垄超出地面", corners)
        for cylinder in cylinders:
            if cylinder["row_id"] == ridge["row_id"]:
                continue
            p = cylinder["center"][:2]
            if path_clearance((p, p), [(ridge, bounds(ridge))], cylinder["radius"], False) is not None:
                report(f"{ridge['id']} 与 {cylinder['plant_id']}: 种植垄碰到其他行植株", (p,))
    for a, b in itertools.combinations(ridges.values(), 2):
        corners = box_points(a)
        if path_clearance((*corners, corners[0]), [(b, bounds(b))], 1e-8, False) or point_in_box(
                b["center"], a):
            report(f"{a['id']} 与 {b['id']}: 种植垄重叠", (a["center"], b["center"]))
    footprints = {bed["id"]: bed_footprint(bed) for bed in beds.values()}
    for ident, polygon in footprints.items():
        if not all(inside(p, terrain) for p in polygon):
            report(f"{ident}: 种植床超出地面", polygon)
        if self_intersection(tuple(polygon_edges(polygon)), closed=True) is not None:
            report(f"{ident}: 种植床转角导致包络自交", polygon)
    for (a_id, a), (b_id, b) in itertools.combinations(footprints.items(), 2):
        a_x, a_y = zip(*a)
        b_x, b_y = zip(*b)
        if max(a_x) < min(b_x) or max(b_x) < min(a_x) or max(a_y) < min(b_y) or max(b_y) < min(a_y):
            continue
        if (point_in_polygon(a[0], b) or point_in_polygon(b[0], a)
                or any(segment_distance(p, q, r, s) < 1e-8
                       for p, q in polygon_edges(a) for r, s in polygon_edges(b))):
            report(f"{a_id} 与 {b_id}: 种植床重叠", (a[0], b[0]))
    agriculture = scene.get("agriculture", {})
    if agriculture.get("kind") == "greenhouse":
        x0, y0, x1, y1 = agriculture["bounds"]
        for ident, polygon in footprints.items():
            if not all(x0 + .09 <= x <= x1 - .09 and y0 + .09 <= y <= y1 - .09 for x, y in polygon):
                report(f"{ident}: 种植床超出温室内部净宽", polygon)
    for area in agriculture.get("service_areas", []):
        x0, y0, x1, y1 = area["bounds"]
        if not inside((x0, y0), terrain) or not inside((x1, y1), terrain):
            report(f"{area['kind']}: 田间作业区域超出地块", ((x0, y0), (x1, y1)))
        if area["kind"] == "farm_road":
            for ident, polygon in footprints.items():
                if min(p[1] for p in polygon) < y1 - 1e-8:
                    report(f"{ident}: 种植床占用田间道路", polygon)

    nav = scene.get("navigation")
    if nav:
        settings = nav["settings"]
        margin = settings["vehicle_radius"] + settings["safety_margin"]
        for lane in nav["lanes"]:
            check_path(lane["id"], lane["centerline"], terrain, clearances, margin, report)
            crossing = self_intersection(tuple(zip(lane["centerline"], lane["centerline"][1:])))
            if crossing:
                report(f"{lane['id']}: 导航中心线自相交", crossing)
        for link in nav.get("headland_connections", []):
            points = link["centerline"]
            check_path(link["id"], points, terrain, clearances, margin, report)
            dx, dy = environment["tangent"]
            projection = max((p[0] - environment["origin"][0]) * dx
                             + (p[1] - environment["origin"][1]) * dy for p in points)
            if projection + margin > environment["length"] + environment["settings"]["headland_depth"]:
                report(f"{link['id']}: 换行路径及车身超出声明的地头深度", points)
        for entrance in nav.get("entrances", []):
            check_path(entrance["id"], entrance["centerline"], terrain, clearances, margin, report)
        zones = {zone["id"]: zone for zone in nav["parking_zones"]}
        if settings["parking"] and not zones:
            report("navigation: 缺少能完成末段靠近的停车目标", (nav["spawn"],))
        for zone in zones.values():
            p = zone["center"]
            pad = margin + zone["radius"]
            blocked = path_clearance((p, p), clearances, pad)
            if not inside(p, terrain, pad) or blocked:
                reason = blocked[0]["id"] if blocked else "场景边界"
                report(f"{zone['id']}: 停靠区及车身净空与 {reason} 冲突", (p,))
        for a, b in itertools.combinations(zones.values(), 2):
            if (a["lane_id"] == b["lane_id"]
                    and math.dist(a["center"], b["center"]) <= a["radius"] + b["radius"]):
                report(f"{a['id']} 与 {b['id']}: 停靠区重叠", (a["center"], b["center"]))
        for task in nav["tasks"]:
            if task.get("parking_zone_id"):
                check_path(task["parking_zone_id"], task["centerline"], terrain, clearances, margin, report)
    return issues


def self_intersection(segments, closed=False):
    for i, (a, b) in enumerate(segments):
        if i + 1 < len(segments):
            _, c = segments[i + 1]
            ab, bc = vector(a, b), vector(b, c)
            if abs(ab[0] * bc[1] - ab[1] * bc[0]) < 1e-10 and sum(
                    x * y for x, y in zip(ab, bc)) < 0.0:
                return a, b, c
        end = -1 if closed and i == 0 else len(segments)
        for c, d in segments[i + 2:end]:
            if segment_distance(a, b, c, d) < 1e-8:
                return a, b, c, d
    return None


def bounds(obstacle, clearance=False):
    if obstacle["shape"] == "cylinder":
        x, y = obstacle["center"][:2]
        radius = obstacle["clearance_radius"] if clearance else obstacle["radius"]
        return x - radius, y - radius, x + radius, y + radius
    polygon = bed_footprint(obstacle) if obstacle["shape"] == "bed" else box_points(obstacle)
    xs, ys = zip(*polygon)
    return min(xs), min(ys), max(xs), max(ys)


def scanned_obstacles(obstacles, clearance=False):
    return [(o, bounds(o, clearance)) for o in obstacles]


def path_clearance(points, obstacles, minimum, clearance=True):
    for a, b in zip(points, points[1:]):
        a, b = tuple(a), tuple(b)
        x0, y0 = min(a[0], b[0]) - minimum, min(a[1], b[1]) - minimum
        x1, y1 = max(a[0], b[0]) + minimum, max(a[1], b[1]) + minimum
        # 点形停靠区也使用同一套障碍距离。
        for obstacle, (ox0, oy0, ox1, oy1) in obstacles:
            if ox0 > x1 or oy0 > y1 or ox1 < x0 or oy1 < y0:
                continue
            if obstacle_distance(a, b, obstacle, clearance) < minimum - 1e-9:
                return obstacle, a, b
    return None


def check_path(ident, points, terrain, obstacles, margin, report):
    outside = [p for p in points if not inside(p, terrain, margin)]
    if outside:
        report(f"{ident}: 车身净空超出地面", outside)
    blocked = path_clearance(points, obstacles, margin)
    if blocked:
        obstacle, a, b = blocked
        report(f"{ident}: 到 {obstacle['id']} 的净空小于 {margin:g} m", (a, b))
