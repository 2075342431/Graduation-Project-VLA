"""从树行推导果园地表分区、农业设施和地头换行。"""

import math
import random

from .geometry import RowPath, offset


def rectangle(origin, tangent, start, end, left, right):
    return [offset(origin, tangent, x, y)
            for x, y in ((start, left), (end, left), (end, right), (start, right))]


def orchard_environment(rows, config):
    settings = config["orchard"]
    origin, tangent = rows[0].pose(0)
    length = rows[0].length
    spacing = config["layout"]["row_spacing"]
    half_strip = settings["tree_strip_width"] / 2
    side = min(spacing / 2, 1.70)
    depth = settings["headland_depth"]
    last = (len(rows) - 1) * spacing
    strips = [rectangle(origin, tangent, 0, length, i * spacing - half_strip, i * spacing + half_strip)
              for i in range(len(rows))]
    alleys = [rectangle(origin, tangent, 0, length, i * spacing + half_strip, (i + 1) * spacing - half_strip)
              for i in range(len(rows) - 1)]
    headlands = [rectangle(origin, tangent, start, end, -side, last + side)
                 for start, end in ((-depth, 0), (length, length + depth))]

    poles, lines = [], []
    for row in rows:
        start, direction = row.pose(0)
        if trellis := settings["trellis"]:
            extension = trellis["end_extension"]
            lower, upper = -extension, length + extension
            count = math.ceil((upper - lower) / trellis["spacing"])
            for index in range(count + 1):
                distance = lower + index * (upper - lower) / count
                xy = offset(start, direction, distance, trellis["row_offset"])
                poles.append({"id": f"post_{row.id}_{index + 1:02d}", "kind": "trellis_post",
                              "shape": "cylinder", "row_id": row.id,
                              "center": [*xy, trellis["height"] / 2], "radius": trellis["radius"],
                              "height": trellis["height"], "clearance_radius": trellis["radius"]})
            for index, fraction in enumerate((.44, .66, .86), 1):
                z = fraction * trellis["height"]
                points = [[*offset(start, direction, x, trellis["row_offset"]), z] for x in (lower, upper)]
                lines.append({"id": f"wire_{row.id}_{index}", "kind": "trellis_wire",
                              "points": points, "radius": trellis.get("wire_radius", .010)})
        if irrigation := settings["irrigation"]:
            radius = irrigation["radius"]
            points = [[*offset(start, direction, x, irrigation["row_offset"]), radius + .008]
                      for x in (-.25, length + .25)]
            lines.append({"id": f"drip_{row.id}", "kind": "drip_line", "points": points, "radius": radius})

    # 外围植被是场外景观，与地图中的作业区分界。
    background = []
    margin = settings["surroundings_margin"]
    if margin >= 20:
        rng = random.Random(f"{config['seed']}:orchard_surroundings")
        bound_x, bound_y = config["terrain"]["length"], config["terrain"]["width"]
        for band, distance in enumerate((8.0, 12.5, 17.0)):
            for index in range(10):
                x = bound_x + distance + rng.uniform(-.6, .6)
                y = (index - 1) * (bound_y + 10) / 7 + rng.uniform(-.7, .7)
                y = min(bound_y + margin - 2, max(2 - margin, y))
                background.append({"id": f"neighbor_{band}_{index}", "position": [x, y, 0],
                                   "yaw_deg": rng.uniform(0, 360), "scale": rng.uniform(.87, 1.25)})
        for index in range(16):
            y = bound_y + 7.0 + rng.uniform(-.7, .7)
            x = -6 + index * ((bound_x + 17) / 15) + rng.uniform(-.5, .5)
            background.append({"id": f"boundary_{index}", "position": [x, y, 0],
                               "yaw_deg": rng.uniform(0, 360), "scale": rng.uniform(.72, 1.33)})
    return {"settings": settings, "origin": origin, "tangent": tangent, "length": length,
            "row_spacing": spacing, "row_count": len(rows), "headlands": headlands,
            "tree_strips": strips, "grass_alleys": alleys,
            "structures": lines, "background_trees": background}, poles


def add_headland_connections(nav, environment):
    lanes = nav["lanes"]
    if len(lanes) < 2:
        return
    links = []
    tangent = environment["tangent"]
    trellis = environment["settings"]["trellis"]
    extension = (trellis["end_extension"] if trellis else 0) + 1.25
    for a, b in zip(lanes, lanes[1:]):
        ident = f"{a['id']}_to_{b['id']}_headland"
        length = min(5.0, environment["length"] / 2)
        start = offset(a["exit"], tangent, -length)
        target = offset(b["exit"], tangent, -length)
        departure = offset(a["exit"], tangent, extension)
        arrival = offset(b["exit"], tangent, extension)
        radius = math.dist(departure, arrival) / 2
        # 对直行等距行，地头弧线以半个排距为半径。沿行离开末端后再起弧。
        center = ((departure[0] + arrival[0]) / 2, (departure[1] + arrival[1]) / 2)
        heading = math.atan2(tangent[1], tangent[0])
        arc = RowPath.circle(ident, center, radius, heading - math.pi / 2, math.pi)
        points = (start, *arc.points, target)
        link = {"id": ident, "from_lane": a["id"], "to_lane": b["id"], "centerline": points,
                "turn_radius": radius, "headland_index": 1}
        links.append(link)
        nav["tasks"].append({"name": ident, "task_type": "follow_headland", "lane_id": a["id"],
                             "connector_id": ident, "spawn": [*start, heading],
                             "goal": [*target, math.remainder(heading + math.pi, math.tau)],
                             "centerline": points, "instruction": "Turn at the headland into the next row.",
                             "instruction_zh": "从地头转入下一条作业通道。",
                             "timeout_sim": max(45, RowPath(ident, points).length / .2 + 12)})
    nav["headland_connections"] = links
