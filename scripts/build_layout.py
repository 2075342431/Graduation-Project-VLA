"""Build reproducible orchard / field-furrow layouts for VLA data collection.

Each layout is a single source of truth shared by the Isaac scene, the static
occupancy map used by Nav2, and the task JSON. Generated USDA files are thin
wrappers / procedural scenes; the layout JSON carries the ground-truth
centerlines, stop zones, tree/ridge positions and the lighting preset.

Examples:
    python scripts/build_layout.py --family orchard --seeds 0-5 --split train
    python scripts/build_layout.py --family field --seeds 0-5 --split train
    python scripts/build_layout.py --family orchard --seeds 60-64 --split val
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ORCHARD_USD = ROOT / "assets" / "orchard" / "orchard_nav.usda"
ORCHARD_TREE_PATH = "/World/Crops/AppleTree_01"
BASE_TREE_SCALE = 0.2615571682258393
BASE_TREE_Z = 0.0238705
ASSET_OFFSET = (-0.3807599896, 1.2641871655)  # trunk offset in tree-local metres


def parse_seeds(text: str) -> list[int]:
    seeds: list[int] = []
    for part in text.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            a, b = part.split("-", 1)
            seeds.extend(range(int(a), int(b) + 1))
        else:
            seeds.append(int(part))
    return seeds


def split_for_seed(seed: int) -> str:
    if seed < 60:
        return "train"
    if seed < 75:
        return "val"
    return "unseen_layout"


def lighting_for_seed(seed: int, split: str) -> str:
    if split != "train":
        return "noon"
    return ("noon", "overcast", "low_sun")[seed % 3]


def f(v: float) -> str:
    return f"{float(v):.6f}"


def vec3(v) -> str:
    return "(" + ", ".join(f(x) for x in v) + ")"


def write_orchard_usd(layout: dict, out_path: Path) -> None:
    rel_tree = Path(os.path.relpath(ORCHARD_USD, out_path.parent))
    ref_tree = f"@{rel_tree.as_posix()}@"
    ref = f"@{rel_tree.as_posix()}@<{ORCHARD_TREE_PATH}>"
    lines = [
        "#usda 1.0",
        "(",
        '    defaultPrim = "World"',
        "    metersPerUnit = 1",
        '    upAxis = "Z"',
        ")",
        "",
        'def Xform "World" (',
        f"    prepend references = {ref_tree}",
        ")",
        "{",
        f'    custom string layout:id = "{layout["layout_id"]}"',
        f'    custom string layout:family = "{layout["family"]}"',
        '    over "Crops"',
        "    {",
    ]
    for name in ("AppleTree_01", "AppleTree_02", "AppleTree_03"):
        lines.append(f'        over "{name}" (active = false) {{}}')
    lines += [
        "    }",
        '    def Xform "Layout"',
        "    {",
    ]
    for tree in layout["trees"]:
        s = tree["scale"]
        lines += [
            f'        def Xform "{tree["id"]}" (',
            f"            prepend references = {ref}",
            "        )",
            "        {",
            f"            double3 xformOp:translate = {vec3((tree['tree_x'], tree['tree_y'], BASE_TREE_Z))}",
            f"            double3 xformOp:scale = {vec3((s, s, s))}",
            '            uniform token[] xformOpOrder = ["xformOp:translate", "xformOp:scale"]',
            "        }",
        ]
    lines += [
        "    }",
        '    def Xform "Lights"',
        "    {",
        '        def DistantLight "Sun"',
        "        {",
        "            float inputs:intensity = 3200",
        "            float inputs:angle = 0.6",
        "            color3f inputs:color = (1, 0.98, 0.92)",
        "            double3 xformOp:rotateXYZ = (25, 0, 35)",
        '            uniform token[] xformOpOrder = ["xformOp:rotateXYZ"]',
        "        }",
        "    }",
        "}",
        "",
    ]
    out_path.write_text("\n".join(lines))


def make_orchard(seed: int, split: str, lighting: str) -> dict:
    rng = random.Random(seed)
    rows = rng.randint(2, 3)
    n_trees = rng.randint(4, 6)
    row_spacing = rng.uniform(2.8, 3.4)
    tree_spacing = rng.uniform(2.6, 3.4)
    first_tree_x = 3.0
    first_row_y = 2.0
    x_start = 1.0
    last_tree_x = first_tree_x + (n_trees - 1) * tree_spacing
    x_end = last_tree_x + 1.0

    trees = []
    row_ys = []
    for r in range(rows):
        row_y = first_row_y + r * row_spacing
        row_ys.append(row_y)
        for c in range(n_trees):
            trunk_x = first_tree_x + c * tree_spacing + rng.uniform(-0.05, 0.05)
            trunk_y = row_y + rng.uniform(-0.05, 0.05)
            tree_scale = BASE_TREE_SCALE * rng.uniform(0.92, 1.08)
            tree_x = trunk_x - tree_scale * ASSET_OFFSET[0]
            tree_y = trunk_y - tree_scale * ASSET_OFFSET[1]
            trees.append({
                "id": f"tree_r{r}_c{c}",
                "row": r,
                "col": c,
                "trunk_x": round(trunk_x, 4),
                "trunk_y": round(trunk_y, 4),
                "tree_x": round(tree_x, 5),
                "tree_y": round(tree_y, 5),
                "scale": round(tree_scale, 6),
                "radius": 0.10,
            })

    aisles = []
    for i in range(rows + 1):
        aisle_y = first_row_y + (i - 0.5) * row_spacing
        aisles.append({
            "id": f"aisle_{i}",
            "index": i,
            "x0": round(x_start, 4),
            "x1": round(x_end, 4),
            "y": round(aisle_y, 4),
            "width": round(row_spacing, 4),
            "row_left": i if i < rows else None,
            "row_right": i - 1 if i > 0 else None,
        })

    y_min = row_ys[0] - row_spacing * 1.2
    y_max = row_ys[-1] + row_spacing * 1.2
    zones = []
    for tree in trees:
        for aisle_idx, sign, side in ((tree["row"], -1.0, "left"),
                                      (tree["row"] + 1, +1.0, "right")):
            zones.append({
                "id": f"zone_{tree['id']}_{side}",
                "target": tree["id"],
                "side": side,
                "aisle": aisle_idx,
                "center": [round(tree["trunk_x"], 4),
                           round(tree["trunk_y"] + sign * 0.9, 4)],
                "radius": 0.7,
            })
    bounds = {
        "xmin": round(-2.0, 4), "xmax": round(x_end + 3.0, 4),
        "ymin": round(y_min, 4), "ymax": round(y_max, 4),
    }
    return {
        "layout_id": f"orchard_s{seed:03d}",
        "family": "orchard",
        "seed": seed,
        "split": split,
        "lighting_id": lighting,
        "spawn": [round(x_start, 4), round(aisles[0]["y"], 4), 0.0],
        "spawn_z": 0.31,
        "bounds": bounds,
        "params": {
            "rows": rows,
            "trees_per_row": n_trees,
            "row_spacing": round(row_spacing, 4),
            "tree_spacing": round(tree_spacing, 4),
            "first_tree_x": first_tree_x,
            "first_row_y": first_row_y,
            "stop_offset": 0.9,
        },
        "trees": trees,
        "aisles": aisles,
        "stop_zones": zones,
    }


def make_field(seed: int, split: str, lighting: str) -> dict:
    rng = random.Random(seed + 10000)
    n_ridges = rng.randint(6, 9)
    ridge_width = rng.uniform(0.55, 0.80)
    # 2.5–2.9 m 通行宽度：Ranger Mini（约 0.9 m 宽）居中时两侧各留 ~0.8 m，
    # 1.9 m 垄沟会让 4WS 底盘擦到垄体后被弹飞
    furrow_width = rng.uniform(2.50, 2.90)
    row_spacing = ridge_width + furrow_width
    ridge_length = rng.uniform(12.0, 18.0)
    x_start = 1.0
    ridge_x0 = 2.0
    ridge_x1 = ridge_x0 + ridge_length
    first_ridge_y = 2.0

    ridges = []
    ridge_ys = []
    for i in range(n_ridges):
        y = first_ridge_y + i * row_spacing
        ridge_ys.append(y)
        ridges.append({
            "id": f"ridge_{i}",
            "index": i,
            "x0": round(ridge_x0, 4),
            "x1": round(ridge_x1, 4),
            "y": round(y, 4),
            "width": round(ridge_width, 4),
            "height": round(rng.uniform(0.55, 0.85), 4),
        })

    furrows = []
    furrow_centers = []
    for i in range(n_ridges - 1):
        furrow_centers.append(ridge_ys[i] + row_spacing / 2.0)
        furrows.append({
            "id": f"furrow_{i}",
            "index": i,
            "x0": round(x_start, 4),
            "x1": round(ridge_x1, 4),
            "y": round(ridge_ys[i] + row_spacing / 2.0, 4),
            "width": round(furrow_width, 4),
            "ridge_left": i + 1,
            "ridge_right": i,
        })

    # 停靠点贴近垄体而不是垄沟中线：中线距垄边 furrow_width/2，车半宽 0.45，
    # 留 0.25 m 余量；左/右停靠点相距约 2×(半宽-0.70)，语言指令才有明确区分度
    zone_offset = furrow_width / 2.0 - 0.70
    zones = []
    for ridge in ridges:
        i = ridge["index"]
        if i > 0:
            zones.append({
                "id": f"zone_{ridge['id']}_left",
                "target": ridge["id"],
                "side": "left",
                "furrow": i - 1,
                "center": [round(ridge_x0 + 1.0, 4),
                           round(furrow_centers[i - 1] + zone_offset, 4)],
                "radius": 0.35,
            })
        if i < n_ridges - 1:
            zones.append({
                "id": f"zone_{ridge['id']}_right",
                "target": ridge["id"],
                "side": "right",
                "furrow": i,
                "center": [round(ridge_x0 + 1.0, 4),
                           round(furrow_centers[i] - zone_offset, 4)],
                "radius": 0.35,
            })
    y_min = ridge_ys[0] - row_spacing * 1.5
    y_max = ridge_ys[-1] + row_spacing * 1.5
    bounds = {
        "xmin": round(-2.0, 4), "xmax": round(ridge_x1 + 3.0, 4),
        "ymin": round(y_min, 4), "ymax": round(y_max, 4),
    }
    return {
        "layout_id": f"field_s{seed:03d}",
        "family": "field",
        "seed": seed,
        "split": split,
        "lighting_id": lighting,
        "spawn": [round(x_start, 4), round(furrows[0]["y"], 4), 0.0],
        "spawn_z": 0.31,
        "bounds": bounds,
        "params": {
            "ridges": n_ridges,
            "ridge_width": round(ridge_width, 4),
            "furrow_width": round(furrow_width, 4),
            "row_spacing": round(row_spacing, 4),
            "ridge_length": round(ridge_length, 4),
            "ridge_x0": ridge_x0,
            "ridge_x1": round(ridge_x1, 4),
            "first_ridge_y": first_ridge_y,
            "stop_offset_x": 1.0,
        },
        "ridges": ridges,
        "furrows": furrows,
        "stop_zones": zones,
    }


def write_field_usd(layout: dict, out_path: Path) -> None:
    b = layout["bounds"]
    width = b["xmax"] - b["xmin"] + 8.0
    length = b["ymax"] - b["ymin"] + 8.0
    cx = (b["xmin"] + b["xmax"]) / 2.0
    cy = (b["ymin"] + b["ymax"]) / 2.0
    lines = [
        "#usda 1.0",
        "(",
        '    defaultPrim = "World"',
        "    metersPerUnit = 1",
        '    upAxis = "Z"',
        ")",
        "",
        'def Xform "World"',
        "{",
        f'    custom string layout:id = "{layout["layout_id"]}"',
        f'    custom string layout:family = "{layout["family"]}"',
        '    def Scope "Materials"',
        "    {",
        '        def Material "Soil"',
        "        {",
        "            token outputs:surface.connect = </World/Materials/Soil/PreviewSurface.outputs:surface>",
        '            def Shader "PreviewSurface"',
        "            {",
        '                uniform token info:id = "UsdPreviewSurface"',
        "                color3f inputs:diffuseColor = (0.17, 0.10, 0.055)",
        "                float inputs:roughness = 0.95",
        "                float inputs:metallic = 0",
        "                token outputs:surface",
        "            }",
        "        }",
        '        def Material "Crop"',
        "        {",
        "            token outputs:surface.connect = </World/Materials/Crop/PreviewSurface.outputs:surface>",
        '            def Shader "PreviewSurface"',
        "            {",
        '                uniform token info:id = "UsdPreviewSurface"',
        "                color3f inputs:diffuseColor = (0.10, 0.32, 0.06)",
        "                float inputs:roughness = 0.8",
        "                float inputs:metallic = 0",
        "                token outputs:surface",
        "            }",
        "        }",
        '        def Material "Backdrop"',
        "        {",
        "            token outputs:surface.connect = </World/Materials/Backdrop/PreviewSurface.outputs:surface>",
        '            def Shader "PreviewSurface"',
        "            {",
        '                uniform token info:id = "UsdPreviewSurface"',
        "                color3f inputs:diffuseColor = (0.12, 0.20, 0.10)",
        "                float inputs:roughness = 1",
        "                float inputs:metallic = 0",
        "                token outputs:surface",
        "            }",
        "        }",
        "    }",
        # 地面只用视觉立方体，碰撞交给下面的三角面片：Cube 直接当碰撞体（大尺度非均匀
        # 缩放）时 PhysX 接触不稳定，Ranger 静止时也会下沉弹跳、轮速尖峰并逐渐漂移
        '    def Cube "Ground"',
        "    {",
        "        double size = 1",
        f"        double3 xformOp:translate = {vec3((cx, cy, -0.05))}",
        f"        double3 xformOp:scale = {vec3((width, length, 0.1))}",
        '        uniform token[] xformOpOrder = ["xformOp:translate", "xformOp:scale"]',
        "        rel material:binding = </World/Materials/Soil>",
        "    }",
        '    def Mesh "GroundCollider" (',
        '        prepend apiSchemas = ["PhysicsCollisionAPI", "PhysicsMeshCollisionAPI"]',
        "    )",
        "    {",
        "        int[] faceVertexCounts = [3, 3]",
        "        int[] faceVertexIndices = [0, 1, 2, 0, 2, 3]",
        f"        point3f[] points = ["
        f"{vec3((cx - width / 2.0, cy - length / 2.0, 0.0))}, "
        f"{vec3((cx + width / 2.0, cy - length / 2.0, 0.0))}, "
        f"{vec3((cx + width / 2.0, cy + length / 2.0, 0.0))}, "
        f"{vec3((cx - width / 2.0, cy + length / 2.0, 0.0))}]",
        '        uniform token physics:approximation = "none"',
        "        uniform bool doubleSided = 1",
        '        token visibility = "invisible"',
        "    }",
        '    def Xform "Ridges"',
        "    {",
    ]
    for ridge in layout["ridges"]:
        lines += [
            f'        def Cube "{ridge["id"]}"',
            "        {",
            "            double size = 1",
            f"            double3 xformOp:translate = {vec3((ridge['x0'] + (ridge['x1'] - ridge['x0']) / 2.0, ridge['y'], 0.09))}",
            f"            double3 xformOp:scale = {vec3((ridge['x1'] - ridge['x0'], ridge['width'], 0.18))}",
            '            uniform token[] xformOpOrder = ["xformOp:translate", "xformOp:scale"]',
            "            rel material:binding = </World/Materials/Soil>",
            "        }",
            f'        def Cube "{ridge["id"]}_collider" (',
            '            prepend apiSchemas = ["PhysicsCollisionAPI"]',
            "        )",
            "        {",
            "            double size = 1",
            f"            double3 xformOp:translate = {vec3((ridge['x0'] + (ridge['x1'] - ridge['x0']) / 2.0, ridge['y'], ridge['height'] / 2.0))}",
            f"            double3 xformOp:scale = {vec3((ridge['x1'] - ridge['x0'], ridge['width'], ridge['height']))}",
            '            uniform token[] xformOpOrder = ["xformOp:translate", "xformOp:scale"]',
            "            token visibility = \"invisible\"",
            "        }",
        ]
    lines += [
        "    }",
        '    def Xform "Crops"',
        "    {",
    ]
    rng = random.Random(layout["seed"] + 20000)
    for ridge in layout["ridges"]:
        x = ridge["x0"] + 0.25
        while x < ridge["x1"] - 0.20:
            py = ridge["y"] + rng.uniform(-ridge["width"] * 0.18, ridge["width"] * 0.18)
            h = ridge["height"] * rng.uniform(0.90, 1.10)
            r = rng.uniform(0.16, 0.23)
            name = f"plant_{ridge['index']}_{int(round(x * 100)):04d}"
            lines += [
                f'        def Cylinder "{name}_stem"',
                "        {",
                "            double radius = 0.025",
                f"            double height = {f(h)}",
                '            uniform token axis = "Z"',
                f"            double3 xformOp:translate = {vec3((x, py, h / 2.0))}",
                '            uniform token[] xformOpOrder = ["xformOp:translate"]',
                "            rel material:binding = </World/Materials/Crop>",
                "        }",
                f'        def Sphere "{name}_canopy"',
                "        {",
                f"            double radius = {f(r)}",
                f"            double3 xformOp:translate = {vec3((x, py, h + r * 0.45))}",
                '            uniform token[] xformOpOrder = ["xformOp:translate"]',
                "            rel material:binding = </World/Materials/Crop>",
                "        }",
            ]
            x += rng.uniform(0.40, 0.52)
    lines += [
        "    }",
        '    def Cube "Backdrop"',
        "    {",
        "        double size = 1",
        f"        double3 xformOp:translate = {vec3((cx, b['ymax'] + 2.5, 2.0))}",
        f"        double3 xformOp:scale = {vec3((width, 0.2, 4.0))}",
        '        uniform token[] xformOpOrder = ["xformOp:translate", "xformOp:scale"]',
        "        rel material:binding = </World/Materials/Backdrop>",
        "    }",
        '    def Xform "Lights"',
        "    {",
        '        def DomeLight "Dome"',
        "        {",
        "            float inputs:intensity = 250",
        "            color3f inputs:color = (1, 1, 1)",
        "        }",
        '        def DistantLight "Sun"',
        "        {",
        "            float inputs:intensity = 3200",
        "            float inputs:angle = 0.6",
        "            color3f inputs:color = (1, 0.98, 0.92)",
        "            double3 xformOp:rotateXYZ = (25, 0, 35)",
        '            uniform token[] xformOpOrder = ["xformOp:rotateXYZ"]',
        "        }",
        "    }",
        "}",
        "",
    ]
    out_path.write_text("\n".join(lines))


def rasterize(layout: dict, out_pgm: Path, out_yaml: Path, resolution: float = 0.05) -> None:
    b = layout["bounds"]
    w = int(math.ceil((b["xmax"] - b["xmin"]) / resolution))
    h = int(math.ceil((b["ymax"] - b["ymin"]) / resolution))
    grid = bytearray([254]) * (w * h)  # 254 free

    def cell_center(i, j):
        return b["xmin"] + (i + 0.5) * resolution, b["ymin"] + (j + 0.5) * resolution

    def fill_rect(x0, y0, x1, y1, value=0):
        i0 = max(0, int(math.floor((x0 - b["xmin"]) / resolution)))
        i1 = min(w - 1, int(math.floor((x1 - b["xmin"]) / resolution)))
        j0 = max(0, int(math.floor((y0 - b["ymin"]) / resolution)))
        j1 = min(h - 1, int(math.floor((y1 - b["ymin"]) / resolution)))
        for j in range(j0, j1 + 1):
            row = j * w
            for i in range(i0, i1 + 1):
                grid[row + i] = value

    def fill_circle(cx, cy, radius, value=0):
        i0 = max(0, int(math.floor((cx - radius - b["xmin"]) / resolution)))
        i1 = min(w - 1, int(math.floor((cx + radius - b["xmin"]) / resolution)))
        j0 = max(0, int(math.floor((cy - radius - b["ymin"]) / resolution)))
        j1 = min(h - 1, int(math.floor((cy + radius - b["ymin"]) / resolution)))
        r2 = radius * radius
        for j in range(j0, j1 + 1):
            cyc = b["ymin"] + (j + 0.5) * resolution
            row = j * w
            for i in range(i0, i1 + 1):
                cxc = b["xmin"] + (i + 0.5) * resolution
                if (cxc - cx) ** 2 + (cyc - cy) ** 2 <= r2:
                    grid[row + i] = value

    if layout["family"] == "orchard":
        for tree in layout["trees"]:
            fill_circle(tree["trunk_x"], tree["trunk_y"], 0.24, 0)
    else:
        for ridge in layout["ridges"]:
            fill_rect(ridge["x0"] - 0.10, ridge["y"] - ridge["width"] / 2.0 - 0.10,
                      ridge["x1"] + 0.10, ridge["y"] + ridge["width"] / 2.0 + 0.10, 0)

    # 0.5 m unknown border keeps Nav2 from planning outside the surveyed field.
    border = int(math.ceil(0.5 / resolution))
    for j in range(h):
        row = j * w
        for i in range(w):
            if i < border or j < border or i >= w - border or j >= h - border:
                grid[row + i] = 205

    header = f"P5\n{w} {h}\n255\n".encode()
    out_pgm.parent.mkdir(parents=True, exist_ok=True)
    with out_pgm.open("wb") as fh:
        fh.write(header)
        for j in range(h - 1, -1, -1):
            fh.write(grid[j * w:(j + 1) * w])

    yaml = [
        f"image: {out_pgm.resolve()}",
        f"resolution: {resolution}",
        f"origin: [{b['xmin']}, {b['ymin']}, 0.0]",
        "negate: 0",
        "occupied_thresh: 0.65",
        "free_thresh: 0.25",
        "mode: trinary",
        "",
    ]
    out_yaml.write_text("\n".join(yaml))


def build_one(family: str, seed: int, split: str, lighting: str, out_dir: Path,
              meta_dir: Path, map_dir: Path) -> dict:
    if family == "orchard":
        layout = make_orchard(seed, split, lighting)
        usd_path = out_dir / f"{layout['layout_id']}.usda"
        write_orchard_usd(layout, usd_path)
    elif family == "field":
        layout = make_field(seed, split, lighting)
        usd_path = out_dir / f"{layout['layout_id']}.usda"
        write_field_usd(layout, usd_path)
    else:
        raise SystemExit(f"unknown family {family}")

    map_base = map_dir / layout["layout_id"]
    rasterize(layout, map_base.with_suffix(".pgm"), map_base.with_suffix(".yaml"))
    layout["usd"] = str(usd_path.relative_to(ROOT))
    layout["map"] = str(map_base.relative_to(ROOT))
    layout["layout_json"] = str((meta_dir / f"{layout['layout_id']}.json").relative_to(ROOT))
    meta_dir.mkdir(parents=True, exist_ok=True)
    (meta_dir / f"{layout['layout_id']}.json").write_text(
        json.dumps(layout, indent=2, ensure_ascii=False))
    return layout


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--family", choices=["orchard", "field"], required=True)
    ap.add_argument("--seeds", default="0")
    ap.add_argument("--split", default="", help="train/val/unseen_layout；默认按 seed 推断")
    ap.add_argument("--lighting", default="", help="lighting preset；默认按 seed/split 选择")
    ap.add_argument("--out-dir", default="assets/generated")
    ap.add_argument("--meta-dir", default="configs/scenes")
    ap.add_argument("--map-dir", default="maps/generated")
    args = ap.parse_args()

    out_dir = ROOT / args.out_dir
    meta_dir = ROOT / args.meta_dir
    map_dir = ROOT / args.map_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    built = []
    for seed in parse_seeds(args.seeds):
        split = args.split or split_for_seed(seed)
        lighting = args.lighting or lighting_for_seed(seed, split)
        layout = build_one(args.family, seed, split, lighting, out_dir, meta_dir, map_dir)
        built.append(layout)
        print(f"{layout['layout_id']}: {layout['family']} {split} {lighting} "
              f"usd={layout['usd']} map={layout['map']}", flush=True)
    print(f"built {len(built)} layouts", flush=True)


if __name__ == "__main__":
    main()
