"""种植床截面、田间通道与温室构件的米制真值。"""

import math

from .geometry import offset, vector


def build_beds(rows, settings):
    beds = []
    for row in rows:
        directions = []
        for a, b in row.segments:
            dx, dy = vector(a, b)
            span = math.hypot(dx, dy)
            directions.append((dx / span, dy / span))
        sections = []
        for i, point in enumerate(row.points):
            pre, nex = directions[max(0, i - 1)], directions[min(i, len(directions) - 1)]
            tx, ty = pre[0] + nex[0], pre[1] + nex[1]
            span = math.hypot(tx, ty)
            if span < 1e-8:
                raise ValueError(f"{row.id}: 种植床路径不允许 180 度反折")
            tangent = tx / span, ty / span
            half_width = settings["width"] / (2 * max(.5, span / 2))
            sections.append([offset(point, tangent, left=half_width), offset(point, tangent, left=-half_width)])
        beds.append({"id": f"bed_{row.id}", "row_id": row.id, "shape": "bed",
                     "height": settings["height"], "top_fraction": settings["top_fraction"],
                     "sections": sections})
    return beds


def rod(ident, kind, a, b, radius):
    return {"id": ident, "kind": kind, "points": [list(a), list(b)], "radius": radius}


def growing_area(rows, beds, config):
    lines = []
    if config["beds"].get("irrigation", True):
        for row, bed in zip(rows, beds):
            for i, (a, b) in enumerate(zip(bed["sections"], bed["sections"][1:]), 1):
                points = [(left[0] * .67 + right[0] * .33, left[1] * .67 + right[1] * .33,
                           bed["height"] + .014) for left, right in (a, b)]
                lines.append(rod(f"drip_{row.id}_{i:03d}", "drip_line", *points, .011))
    if "greenhouse" in config:
        shell, walls = greenhouse_shell(config, lines)
        return shell, walls
    result = {"kind": "field", "structures": lines, "service_areas": []}
    if farm := config.get("farm"):
        points = [p for bed in beds for section in bed["sections"] for p in section]
        min_x, max_x = min(p[0] for p in points), max(p[0] for p in points)
        depth = farm["headland_depth"]
        width = config["terrain"]["width"]
        result["service_areas"] = [
            {"kind": "headland", "bounds": [min_x - depth, 0, min_x, width]},
            {"kind": "headland", "bounds": [max_x, 0, max_x + depth, width]},
            {"kind": "farm_road", "bounds": [0, 0, config["terrain"]["length"], farm["service_road_width"]]},
        ]
    return result, []


def greenhouse_shell(config, lines):
    settings = config["greenhouse"]
    x0 = y0 = settings["inset"]
    x1, y1 = (config["terrain"][k] - settings["inset"] for k in ("length", "width"))
    middle = (y0 + y1) / 2
    height, rise = settings["wall_height"], settings["roof_rise"]
    opening = settings["door_width"] / 2
    gap0, gap1 = middle - opening, middle + opening
    door = settings["door_height"]
    panels, walls = [], []

    def panel(ident, corners):
        panels.append({"id": ident, "points": corners})

    def barrier(ident, xa, ya, xb, yb):
        length = math.hypot(xb - xa, yb - ya)
        walls.append({"id": ident, "kind": "greenhouse_wall", "shape": "box",
                      "center": [(xa + xb) / 2, (ya + yb) / 2, height / 2],
                      "size": [length, .12, height], "yaw": math.atan2(yb - ya, xb - xa)})
        panel(ident, [[xa, ya, 0], [xb, yb, 0], [xb, yb, height], [xa, ya, height]])

    for side, y in enumerate((y0, y1)):
        barrier(f"long_wall_{side}", x0, y, x1, y)
    for side, x in enumerate((x0, x1)):
        barrier(f"front_{side}_left", x, y0, x, gap0)
        barrier(f"front_{side}_right", x, gap1, x, y1)
        panel(f"door_header_{side}", [[x, gap0, door], [x, gap1, door],
                                      [x, gap1, height], [x, gap0, height]])
        for j, y in enumerate((gap0, gap1)):
            lines.append(rod(f"jamb_{side}_{j}", "frame", (x, y, 0), (x, y, height), .049))
        lines.append(rod(f"lintel_{side}", "frame", (x, gap0, door), (x, gap1, door), .047))

    bays = math.ceil((x1 - x0) / settings["bay_spacing"])
    xs = [x0 + j * (x1 - x0) / bays for j in range(bays + 1)]
    arc = [(middle - (y1 - y0) / 2 * math.cos(i * math.pi / 12),
            height + rise * math.sin(i * math.pi / 12)) for i in range(13)]
    for i, x in enumerate(xs):
        for j, y in enumerate((y0, y1)):
            lines.append(rod(f"upright_{i}_{j}", "frame", (x, y, 0), (x, y, height), .048))
        for j, ((ya, za), (yb, zb)) in enumerate(zip(arc, arc[1:])):
            lines.append(rod(f"rib_{i}_{j}", "frame", (x, ya, za), (x, yb, zb), .033))
            if i in (0, bays):
                panel(f"gable_{i}_{j}", [[x, ya, height], [x, yb, height], [x, yb, zb], [x, ya, za]])
            if i < bays:
                panel(f"roof_{i}_{j}", [[x, ya, za], [xs[i + 1], ya, za],
                                       [xs[i + 1], yb, zb], [x, yb, zb]])
    for j, (y, z) in enumerate(arc[::3]):
        lines.append(rod(f"purlin_{j}", "frame", (x0, y, z), (x1, y, z), .029))
    shell = {"kind": "greenhouse", "bounds": [x0, y0, x1, y1], "panels": panels,
             "egress_y": [gap0, gap1], "roof_height": height + rise, "structures": lines}
    if fill := settings.get("diffuse_fill"):
        count = math.ceil((x1 - x0) / 7)
        unit = (x1 - x0) / count
        shell["diffuse_lighting"] = {"strength": fill, "width": unit * .74,
                                     "span": (y1 - y0) * .48,
                                     "centers": [[x0 + (k + .5) * unit, middle, height + rise * .48]
                                                 for k in range(count)]}
    return shell, walls
