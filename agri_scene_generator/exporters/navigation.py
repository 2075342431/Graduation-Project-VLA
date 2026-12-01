"""输出导航地图及供现有任务读取器消费的 JSON。"""

import math

from ..generators.geometry import point_in_polygon, polygon_edges, segment_distance
from ..validation import bounds


def intersects_cell(x, y, half, obstacle):
    dx, dy = x - obstacle["center"][0], y - obstacle["center"][1]
    if obstacle["shape"] == "cylinder":
        return math.hypot(max(abs(dx) - half, 0), max(abs(dy) - half, 0)) <= obstacle["radius"]
    c, s = math.cos(obstacle["yaw"]), math.sin(obstacle["yaw"])
    length, width = (n / 2 for n in obstacle["size"][:2])
    abs_cos, abs_sin = abs(c), abs(s)
    extent = half * (abs_cos + abs_sin)
    return (abs(dx) <= length * abs_cos + width * abs_sin + half
            and abs(dy) <= length * abs_sin + width * abs_cos + half
            and abs(dx * c + dy * s) <= length + extent
            and abs(-dx * s + dy * c) <= width + extent)


def bed_tiles(bed):
    for (a, b), (c, d) in zip(bed["sections"], bed["sections"][1:]):
        polygon = [a, c, d, b]
        px, py = zip(*polygon)
        yield polygon, (min(px), min(py), max(px), max(py))


def square_touches(x, y, radius, polygon):
    if point_in_polygon((x, y), polygon):
        return True
    square = [(x - radius, y - radius), (x + radius, y - radius),
              (x + radius, y + radius), (x - radius, y + radius)]
    if any(abs(x - px) <= radius and abs(y - py) <= radius for px, py in polygon):
        return True
    return any(segment_distance(a, b, p, q) < 1e-9
               for a, b in polygon_edges(polygon) for p, q in polygon_edges(square))


def rasterize(scene):
    terrain = scene["terrain"]
    resolution = scene["navigation"]["settings"]["map_resolution"]
    cols = math.ceil(terrain["length"] / resolution)
    rows = math.ceil(terrain["width"] / resolution)
    if rows * cols > 16_000_000:
        raise ValueError("navigation.map_resolution: 地图超过 1600 万格，请增大分辨率数值")
    pixels = bytearray([254]) * (cols * rows)
    for iy in range(rows):
        for ix in range(cols):
            if ((ix + 1) * resolution > terrain["length"] + 1e-8
                    or (iy + 1) * resolution > terrain["width"] + 1e-8):
                pixels[(rows - 1 - iy) * cols + ix] = 205
    half = resolution / 2
    for obstacle in scene["obstacles"]:
        tiles = bed_tiles(obstacle) if obstacle["shape"] == "bed" else [(None, bounds(obstacle))]
        for polygon, (x0, y0, x1, y1) in tiles:
            for iy in range(max(0, math.floor(y0 / resolution)), min(rows, math.floor(y1 / resolution) + 1)):
                for ix in range(max(0, math.floor(x0 / resolution)), min(cols, math.floor(x1 / resolution) + 1)):
                    x, y = (ix + 0.5) * resolution, (iy + 0.5) * resolution
                    occupied = square_touches(x, y, half, polygon) if polygon else intersects_cell(x, y, half, obstacle)
                    if occupied:
                        pixels[(rows - 1 - iy) * cols + ix] = 0
    pgm = f"P5\n{cols} {rows}\n255\n".encode() + pixels
    return pgm, {"image": "map.pgm", "resolution": resolution, "origin": [0.0, 0.0, 0.0],
                 "negate": 0, "occupied_thresh": 0.65, "free_thresh": 0.25, "mode": "trinary"}


def task_document(scene):
    nav = scene["navigation"]
    return {
        "agri_scene_schema": 1, "scene_id": scene["scene_id"],
        "base_layout_id": scene["base_layout_id"], "metadata": "metadata.json",
        "spawn": nav["spawn"], "tasks": nav["tasks"],
    }
