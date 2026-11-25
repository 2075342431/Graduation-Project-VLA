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

# ---- 官方植被资产（assets/mirror/NVIDIA/Assets/Vegetation）----
VEG_ROOT = ROOT / "assets" / "mirror" / "NVIDIA" / "Assets" / "Vegetation"
TEX_ROOT = ROOT / "assets" / "textures"
GROUND_Z = 0.003  # 视觉地面略高于碰撞面，避免 z-fighting
ORCHARD_GROUND_Z = -0.055  # 原始果园碰撞面在 z=-0.0585，视觉地面抬高 3.5 mm
GROUND_EXTENT = 240.0  # 碰撞地面；机器人活动范围远小于此
VISUAL_GROUND_EXTENT = 4000.0  # 视觉地面超出相机远裁剪面，地平线处看不到地面边缘
SKY_DOME_RADIUS = 89.0  # 小于相机远裁剪面 100 m，保证机器人相机也能看到天空


# 资产以 cm 为单位（metersPerUnit=0.01），引用到米制场景时 xform scale 需按包围盒换算。
# bounds.json 由 scripts/fetch_vegetation.sh 生成；这里是离线兜底值。
DEFAULT_VEG_BOUNDS = {
    "Switchgrass": {"category": "Shrub", "min": [-100.85, -102.24, -0.05], "max": [100.05, 100.45, 137.12], "size": [200.90, 202.68, 137.17]},
    "Grass_Short_A": {"category": "Shrub", "min": [-64.30, -64.97, -2.28], "max": [64.63, 64.42, 13.90], "size": [128.93, 129.39, 16.18]},
    "Grass_Short_C": {"category": "Shrub", "min": [-14.84, -15.22, -0.21], "max": [13.05, 15.22, 12.29], "size": [27.89, 30.44, 12.50]},
    "Grass_Trimmed_B": {"category": "Shrub", "min": [-30.0, -30.0, 0.0], "max": [30.0, 30.0, 12.0], "size": [60.0, 60.0, 12.0]},
    "Lupin": {"category": "Shrub", "min": [-78.90, -76.16, -22.95], "max": [86.08, 61.52, 114.11], "size": [164.98, 137.68, 137.06]},
    "Meadowlark": {"category": "Shrub", "min": [-38.36, -43.21, -0.59], "max": [55.83, 58.45, 91.08], "size": [94.19, 101.67, 91.67]},
    "Barberry": {"category": "Shrub", "min": [-50.34, -49.19, -6.00], "max": [50.34, 50.51, 113.65], "size": [100.67, 99.71, 119.66]},
    "Prairie_Dropseed": {"category": "Shrub", "min": [-104.87, -101.88, -29.07], "max": [99.97, 99.62, 149.86], "size": [204.84, 201.50, 178.93]},
    "Black_Oak": {"category": "Trees", "min": [-1163.42, -1160.97, 0.0], "max": [1378.98, 1245.72, 1973.89], "size": [2542.41, 2406.69, 1973.89]},
    "Red_Maple": {"category": "Trees", "min": [-633.67, -574.58, -70.41], "max": [601.76, 572.04, 1013.98], "size": [1235.43, 1146.62, 1084.39]},
}


def _load_veg_bounds() -> dict:
    path = VEG_ROOT / "bounds.json"
    if path.exists():
        try:
            return json.loads(path.read_text())
        except Exception:
            pass
    return DEFAULT_VEG_BOUNDS


VEG_BOUNDS = _load_veg_bounds()


def veg_path(name: str) -> Path:
    info = VEG_BOUNDS[name]
    path = VEG_ROOT / info["category"] / f"{name}.usd"
    if not path.exists():
        raise SystemExit(f"缺少植被资产 {path}；先运行 scripts/fetch_vegetation.sh")
    return path


def veg_ref(name: str, out_dir: Path) -> str:
    rel = os.path.relpath(veg_path(name), out_dir).replace(os.sep, "/")
    return f"@{rel}@"


def tex_rel(name: str, out_dir: Path) -> str:
    return os.path.relpath(TEX_ROOT / name, out_dir).replace(os.sep, "/")


def veg_block(name: str, ident: str, x: float, y: float, z: float,
              height: float, yaw_deg: float, out_dir: Path,
              width_factor: float = 1.0, indent: str = "        ") -> list[str]:
    """引用一株官方植被；按目标高度和包围盒最低点自动落地。"""
    info = VEG_BOUNDS[name]
    s = float(height) / float(info["size"][2])
    tz = float(z) - float(info["min"][2]) * s
    sx = s * float(width_factor)
    return [
        f'{indent}def Xform "{ident}" (',
        f"{indent}    prepend references = {veg_ref(name, out_dir)}",
        f"{indent}    instanceable = true",
        f"{indent})",
        f"{indent}{{",
        f"{indent}    double3 xformOp:translate = {vec3((x, y, tz))}",
        f"{indent}    float3 xformOp:rotateXYZ = (0, 0, {f(yaw_deg)})",
        f"{indent}    double3 xformOp:scale = {vec3((sx, sx, s))}",
        f'{indent}    uniform token[] xformOpOrder = ["xformOp:translate", "xformOp:rotateXYZ", "xformOp:scale"]',
        f"{indent}}}",
    ]


def material_block(name: str, basecolor: str, normal: str, roughness: str,
                   out_dir: Path) -> list[str]:
    base = tex_rel(basecolor, out_dir)
    nrm = tex_rel(normal, out_dir)
    rough = tex_rel(roughness, out_dir)
    mat = f"/World/Materials/{name}"
    return [
        f'        def Material "{name}"',
        "        {",
        f"            token outputs:surface.connect = <{mat}/PreviewSurface.outputs:surface>",
        "",
        '            def Shader "PreviewSurface"',
        "            {",
        '                uniform token info:id = "UsdPreviewSurface"',
        f"                color3f inputs:diffuseColor.connect = <{mat}/diffuseTex.outputs:rgb>",
        f"                float inputs:roughness.connect = <{mat}/roughnessTex.outputs:r>",
        f"                normal3f inputs:normal.connect = <{mat}/normalTex.outputs:rgb>",
        "                float inputs:metallic = 0",
        "                token outputs:surface",
        "            }",
        "",
        '            def Shader "stReader"',
        "            {",
        '                uniform token info:id = "UsdPrimvarReader_float2"',
        '                token inputs:varname = "st"',
        "                float2 outputs:result",
        "            }",
        "",
        '            def Shader "diffuseTex"',
        "            {",
        '                uniform token info:id = "UsdUVTexture"',
        f"                asset inputs:file = @{base}@",
        f"                float2 inputs:st.connect = <{mat}/stReader.outputs:result>",
        '                token inputs:wrapS = "repeat"',
        '                token inputs:wrapT = "repeat"',
        '                token inputs:sourceColorSpace = "sRGB"',
        "                float3 outputs:rgb",
        "            }",
        "",
        '            def Shader "normalTex"',
        "            {",
        '                uniform token info:id = "UsdUVTexture"',
        f"                asset inputs:file = @{nrm}@",
        f"                float2 inputs:st.connect = <{mat}/stReader.outputs:result>",
        '                token inputs:wrapS = "repeat"',
        '                token inputs:wrapT = "repeat"',
        '                token inputs:sourceColorSpace = "raw"',
        "                float3 outputs:rgb",
        "            }",
        "",
        '            def Shader "roughnessTex"',
        "            {",
        '                uniform token info:id = "UsdUVTexture"',
        f"                asset inputs:file = @{rough}@",
        f"                float2 inputs:st.connect = <{mat}/stReader.outputs:result>",
        '                token inputs:wrapS = "repeat"',
        '                token inputs:wrapT = "repeat"',
        '                token inputs:sourceColorSpace = "raw"',
        "                float outputs:r",
        "            }",
        "        }",
    ]


def sky_material_block(out_dir: Path) -> list[str]:
    """天空穹顶用自发光材质，避免被场景灯光二次照亮。"""
    sky = tex_rel("sky_latlong.png", out_dir)
    mat = "/World/Materials/Sky"
    return [
        '        def Material "Sky"',
        "        {",
        f"            token outputs:surface.connect = <{mat}/PreviewSurface.outputs:surface>",
        "",
        '            def Shader "PreviewSurface"',
        "            {",
        '                uniform token info:id = "UsdPreviewSurface"',
        "                color3f inputs:diffuseColor = (0, 0, 0)",
        f"                color3f inputs:emissiveColor.connect = <{mat}/emissiveTex.outputs:rgb>",
        "                float inputs:roughness = 1",
        "                float inputs:metallic = 0",
        "                token outputs:surface",
        "            }",
        "",
        '            def Shader "stReader"',
        "            {",
        '                uniform token info:id = "UsdPrimvarReader_float2"',
        '                token inputs:varname = "st"',
        "                float2 outputs:result",
        "            }",
        "",
        '            def Shader "emissiveTex"',
        "            {",
        '                uniform token info:id = "UsdUVTexture"',
        f"                asset inputs:file = @{sky}@",
        f"                float2 inputs:st.connect = <{mat}/stReader.outputs:result>",
        '                token inputs:wrapS = "repeat"',
        '                token inputs:wrapT = "clamp"',
        '                token inputs:sourceColorSpace = "sRGB"',
        "                float4 inputs:scale = (0.8, 0.8, 0.8, 1.0)",
        "                float3 outputs:rgb",
        "            }",
        "        }",
    ]


def sky_dome_block(cx: float, cy: float, radius: float = SKY_DOME_RADIUS,
                   n_lat: int = 32, n_lon: int = 64) -> list[str]:
    """经纬球天空穹顶，赤道位于 z=0，与地面地平线重合。"""
    points = [(cx, cy, radius)]
    for i in range(1, n_lat):
        theta = math.pi * i / n_lat
        z = radius * math.cos(theta)
        r = radius * math.sin(theta)
        for j in range(n_lon + 1):
            phi = 2.0 * math.pi * j / n_lon
            points.append((cx + r * math.cos(phi), cy + r * math.sin(phi), z))
    bottom_idx = len(points)
    points.append((cx, cy, -radius))

    st = [(0.5, 1.0)]
    for i in range(1, n_lat):
        v = 1.0 - i / n_lat
        for j in range(n_lon + 1):
            st.append((j / n_lon, v))
    st.append((0.5, 0.0))

    def ring(i: int, j: int) -> int:
        return 1 + (i - 1) * (n_lon + 1) + j

    counts: list[int] = []
    indices: list[int] = []
    for j in range(n_lon):
        counts.append(3)
        indices += [0, ring(1, j), ring(1, j + 1)]
    for i in range(1, n_lat - 1):
        for j in range(n_lon):
            counts.append(4)
            indices += [ring(i, j), ring(i, j + 1),
                        ring(i + 1, j + 1), ring(i + 1, j)]
    for j in range(n_lon):
        counts.append(3)
        indices += [bottom_idx, ring(n_lat - 1, j + 1), ring(n_lat - 1, j)]

    return [
        '    def Xform "Sky"',
        "    {",
        '        def Mesh "Dome"',
        "        {",
        f"            int[] faceVertexCounts = [{', '.join(str(c) for c in counts)}]",
        f"            int[] faceVertexIndices = [{', '.join(str(v) for v in indices)}]",
        f"            point3f[] points = [{', '.join(vec3(p) for p in points)}]",
        f"            texCoord2f[] primvars:st = [{', '.join(f'({f(u)}, {f(v)})' for u, v in st)}] (interpolation = \"vertex\")",
        "            uniform bool doubleSided = 1",
        '            uniform token subdivisionScheme = "none"',
        "            rel material:binding = </World/Materials/Sky>",
        "        }",
        "    }",
    ]


def ground_block(name: str, cx: float, cy: float, width: float, length: float,
                 tile: float, material: str, z: float = GROUND_Z) -> list[str]:
    x0, x1 = cx - width / 2.0, cx + width / 2.0
    y0, y1 = cy - length / 2.0, cy + length / 2.0
    tx, ty = width / tile, length / tile
    return [
        f'    def Mesh "{name}"',
        "    {",
        "        int[] faceVertexCounts = [4]",
        "        int[] faceVertexIndices = [0, 1, 2, 3]",
        f"        point3f[] points = [{vec3((x0, y0, z))}, {vec3((x1, y0, z))}, "
        f"{vec3((x1, y1, z))}, {vec3((x0, y1, z))}]",
        "        normal3f[] normals = [(0, 0, 1), (0, 0, 1), (0, 0, 1), (0, 0, 1)] (interpolation = \"vertex\")",
        f"        texCoord2f[] primvars:st = [(0, 0), ({f(tx)}, 0), ({f(tx)}, {f(ty)}), (0, {f(ty)})] (interpolation = \"vertex\")",
        "        uniform bool doubleSided = 0",
        '        uniform token subdivisionScheme = "none"',
        f"        rel material:binding = </World/Materials/{material}>",
        "    }",
    ]


def ridge_visual_height(ridge: dict) -> float:
    return min(0.24, max(0.14, float(ridge["width"]) * 0.30))


def ridge_mesh_block(ridge: dict, tile: float) -> list[str]:
    x0, x1 = float(ridge["x0"]), float(ridge["x1"])
    yc, w = float(ridge["y"]), float(ridge["width"])
    h = ridge_visual_height(ridge)
    n = 9
    angles = [math.pi * i / (n - 1) for i in range(n)]
    points, normals = [], []
    for x in (x0, x1):
        for th in angles:
            points.append((x, yc + (w / 2.0) * math.cos(th), GROUND_Z + h * math.sin(th)))
            ny, nz = h * math.cos(th), (w / 2.0) * math.sin(th)
            norm = math.hypot(ny, nz) or 1.0
            normals.append((0.0, ny / norm, nz / norm))
    faces = []
    for i in range(n - 1):
        faces.append([i, i + 1, n + i + 1, n + i])
    u1 = (x1 - x0) / tile
    v1 = max(0.5, (w / 2.0 + h) / tile)
    st = [(0.0, v1 * i / (n - 1)) for i in range(n)] + [(u1, v1 * i / (n - 1)) for i in range(n)]
    counts = ", ".join("4" for _ in faces)
    indices = ", ".join(str(v) for face in faces for v in face)
    return [
        f'        def Mesh "{ridge["id"]}_visual"',
        "        {",
        f"            int[] faceVertexCounts = [{counts}]",
        f"            int[] faceVertexIndices = [{indices}]",
        f"            point3f[] points = [{', '.join(vec3(p) for p in points)}]",
        f"            normal3f[] normals = [{', '.join(vec3(v) for v in normals)}] (interpolation = \"vertex\")",
        f"            texCoord2f[] primvars:st = [{', '.join(f'({f(u)}, {f(v)})' for u, v in st)}] (interpolation = \"vertex\")",
        "            uniform bool doubleSided = 1",
        '            uniform token subdivisionScheme = "none"',
        "            rel material:binding = </World/Materials/Soil>",
        "        }",
    ]


def sky_light_block(out_dir: Path) -> list[str]:
    sky = tex_rel("sky_latlong.png", out_dir)
    return [
        '    def Xform "Lights"',
        "    {",
        '        def DomeLight "Dome"',
        "        {",
        "            float inputs:intensity = 320",
        "            color3f inputs:color = (1, 1, 1)",
        f"            asset inputs:texture:file = @{sky}@",
        '            token inputs:texture:format = "latlong"',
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
    ]


def weighted_species(rng: random.Random, table: list[tuple]) -> tuple:
    total = sum(row[1] for row in table)
    pick = rng.random() * total
    acc = 0.0
    for row in table:
        acc += row[1]
        if pick <= acc:
            return row
    return table[-1]


def background_trees(layout: dict, out_dir: Path, rng: random.Random,
                     indent: str = "    ", ground_z: float = GROUND_Z) -> list[str]:
    """在场地外围放防风林/远景树，只做视觉，不参与地图与碰撞。"""
    b = layout["bounds"]
    positions: list[tuple[float, float]] = []
    # 车头方向 (+x) 的两排树带，遮住天空穹顶与地面的交线
    for off in (40.0, 52.0):
        y = b["ymin"] - 12.0
        while y <= b["ymax"] + 12.0:
            positions.append((b["xmax"] + off + rng.uniform(-4.0, 4.0),
                              y + rng.uniform(-2.0, 2.0)))
            y += rng.uniform(9.0, 14.0)
    # 两侧树带
    for off in (28.0, 40.0):
        for y_sign in (-1.0, 1.0):
            y = b["ymin" if y_sign < 0 else "ymax"] + y_sign * (off + rng.uniform(-3.0, 3.0))
            x = b["xmin"] - 8.0
            while x <= b["xmax"] + 8.0:
                positions.append((x + rng.uniform(-2.0, 2.0), y))
                x += rng.uniform(11.0, 16.0)
    # 场地后方一排稀疏树，从车后也能看到绿色边界
    x = b["xmin"] - 18.0
    while x <= b["xmax"] + 18.0:
        if rng.random() < 0.65:
            positions.append((x + rng.uniform(-2.0, 2.0),
                              b["ymin"] - rng.uniform(22.0, 34.0)))
        x += rng.uniform(12.0, 18.0)

    lines = [f'{indent}def Xform "BackgroundTrees"', f"{indent}{{"]
    for i, (px, py) in enumerate(positions):
        species = "Black_Oak" if i % 3 != 1 else "Red_Maple"
        height = rng.uniform(9.0, 14.0) if species == "Black_Oak" else rng.uniform(8.0, 12.0)
        lines += veg_block(species, f"tree_{i:03d}", px, py, ground_z, height,
                           rng.uniform(0.0, 360.0), out_dir, 1.0, indent + "    ")
    lines.append(f"{indent}}}")
    return lines


def distant_field_block(layout: dict, out_dir: Path, rng: random.Random) -> list[str]:
    """导航区外的远景作物，只做视觉，让场地看起来延伸出去。"""
    b = layout["bounds"]
    lines = ['    def Xform "DistantField"', "    {"]
    species = ("Switchgrass", "Prairie_Dropseed", "Meadowlark")
    x0 = b["xmax"] + 2.5
    x1 = b["xmax"] + 32.0
    row = 0
    y = b["ymin"]
    while y <= b["ymax"]:
        x = x0 + rng.uniform(0.0, 0.5)
        slot = 0
        while x <= x1:
            name = species[(row + slot) % len(species)]
            lines += veg_block(name, f"far_{row}_{slot:03d}", x,
                               y + rng.uniform(-0.25, 0.25), GROUND_Z,
                               rng.uniform(0.9, 1.35), rng.uniform(0.0, 360.0),
                               out_dir, rng.uniform(0.55, 0.72), "        ")
            slot += 1
            x += rng.uniform(0.9, 1.35)
        row += 1
        y += rng.uniform(2.8, 3.6)
    lines.append("    }")
    return lines


def perimeter_block(layout: dict, out_dir: Path, rng: random.Random) -> list[str]:
    """场地四周的草缘与邻近田块，避免作物像孤岛一样立在大片裸土上。"""
    b = layout["bounds"]
    lines = ['    def Xform "Perimeter"', "    {"]
    low = ("Grass_Short_A", "Grass_Trimmed_B", "Grass_Short_C")
    tall = ("Switchgrass", "Prairie_Dropseed", "Meadowlark")
    # 近处草缘：1.5~6 m，低矮杂草
    for side in ("ymin", "ymax"):
        y0 = b[side] + (-1.0 if side == "ymin" else 1.0) * rng.uniform(1.5, 2.5)
        x = b["xmin"] - 2.0
        i = 0
        while x <= b["xmax"] + 2.0:
            lines += veg_block(low[i % 3], f"edge_{side}_{i:03d}", x,
                               y0 + rng.uniform(-1.2, 1.2), GROUND_Z,
                               rng.uniform(0.20, 0.42), rng.uniform(0.0, 360.0),
                               out_dir, rng.uniform(0.45, 0.65), "        ")
            x += rng.uniform(1.5, 2.3)
            i += 1
    for side in ("xmin", "xmax"):
        x0 = b[side] + (-1.0 if side == "xmin" else 1.0) * rng.uniform(1.5, 2.5)
        y = b["ymin"] - 2.0
        i = 0
        while y <= b["ymax"] + 2.0:
            lines += veg_block(low[i % 3], f"edge_{side}_{i:03d}",
                               x0 + rng.uniform(-1.2, 1.2), y, GROUND_Z,
                               rng.uniform(0.20, 0.42), rng.uniform(0.0, 360.0),
                               out_dir, rng.uniform(0.45, 0.65), "        ")
            y += rng.uniform(1.5, 2.3)
            i += 1
    # 远处邻田：三条带状作物
    for k, off in enumerate((9.0, 16.0, 23.0)):
        for side in ("ymin", "ymax"):
            y0 = b[side] + (-1.0 if side == "ymin" else 1.0) * off
            x = b["xmin"] - 6.0
            i = 0
            while x <= b["xmax"] + 6.0:
                name = tall[(i + k) % 3]
                lines += veg_block(name, f"nb_{side}_{k}_{i:03d}", x,
                                   y0 + rng.uniform(-1.0, 1.0), GROUND_Z,
                                   rng.uniform(0.55, 0.85), rng.uniform(0.0, 360.0),
                                   out_dir, rng.uniform(0.50, 0.68), "        ")
                x += rng.uniform(1.1, 1.7)
                i += 1
    for k, off in enumerate((9.0, 16.0, 23.0)):
        x0 = b["xmin"] - off
        y = b["ymin"] - 6.0
        i = 0
        while y <= b["ymax"] + 6.0:
            name = tall[(i + k) % 3]
            lines += veg_block(name, f"nb_xmin_{k}_{i:03d}",
                               x0 + rng.uniform(-1.0, 1.0), y, GROUND_Z,
                               rng.uniform(0.55, 0.85), rng.uniform(0.0, 360.0),
                               out_dir, rng.uniform(0.50, 0.68), "        ")
            y += rng.uniform(1.1, 1.7)
            i += 1
    lines.append("    }")
    return lines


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
    b = layout["bounds"]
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
        'def Xform "World" (',
        f"    prepend references = {ref_tree}",
        ")",
        "{",
        f'    custom string layout:id = "{layout["layout_id"]}"',
        f'    custom string layout:family = "{layout["family"]}"',
        '    custom string visual:version = "nvidia-vegetation-v2"',
        '    over "Crops"',
        "    {",
    ]
    for name in ("AppleTree_01", "AppleTree_02", "AppleTree_03"):
        lines.append(f'        over "{name}" (active = false) {{}}')
    lines += [
        "    }",
        '    def Scope "Materials"',
        "    {",
    ]
    lines += material_block("Grass", "grass_basecolor.png", "grass_normal.png",
                            "grass_roughness.png", out_path.parent)
    lines += sky_material_block(out_path.parent)
    lines += [
        "    }",
    ]
    lines += ground_block("Ground", cx, cy, VISUAL_GROUND_EXTENT,
                          VISUAL_GROUND_EXTENT, 2.0, "Grass", z=ORCHARD_GROUND_Z)
    lines += [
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
    lines.append("    }")

    # 行间草皮：只放在通道两侧和极稀疏的中央矮草，保持行车走廊干净
    rng = random.Random(layout["seed"] + 40000)
    short = ("Grass_Short_A", "Grass_Short_C", "Grass_Trimmed_B")
    lines += ['    def Xform "GroundCover"', "    {"]
    idx = 0
    for aisle in layout["aisles"]:
        for sign in (-1.0, 1.0):
            y_edge = aisle["y"] + sign * (aisle["width"] / 2.0 - 0.55)
            x = aisle["x0"] + rng.uniform(0.4, 1.2)
            while x < aisle["x1"] - 0.4:
                species = short[rng.randrange(len(short))]
                lines += veg_block(species, f"grass_{idx:04d}", x,
                                   y_edge + rng.uniform(-0.20, 0.20), ORCHARD_GROUND_Z,
                                   rng.uniform(0.10, 0.22), rng.uniform(0.0, 360.0),
                                   out_path.parent, rng.uniform(0.75, 1.0), "        ")
                idx += 1
                x += rng.uniform(1.5, 2.8)
        x = aisle["x0"] + rng.uniform(3.0, 5.0)
        while x < aisle["x1"] - 0.8:
            if rng.random() < 0.55:
                lines += veg_block("Grass_Trimmed_B", f"grass_{idx:04d}", x,
                                   aisle["y"] + rng.uniform(-0.35, 0.35), ORCHARD_GROUND_Z,
                                   rng.uniform(0.06, 0.11), rng.uniform(0.0, 360.0),
                                   out_path.parent, 1.0, "        ")
                idx += 1
            x += rng.uniform(5.0, 8.0)
    lines.append("    }")

    # 果园外围的野花带和灌木篱
    lines += ['    def Xform "Wildflowers"', "    {"]
    for sign, x_base in ((-1.0, min(a["x0"] for a in layout["aisles"]) - 0.6),
                         (1.0, max(a["x1"] for a in layout["aisles"]) + 0.6)):
        y = b["ymin"] + 1.0
        idx = 0
        while y < b["ymax"] - 1.0:
            species = "Meadowlark" if idx % 2 == 0 else "Lupin"
            lines += veg_block(species, f"flower_{'w' if sign < 0 else 'e'}_{idx:03d}",
                               x_base + sign * rng.uniform(0.0, 1.4), y, ORCHARD_GROUND_Z,
                               rng.uniform(0.45, 0.75), rng.uniform(0.0, 360.0),
                               out_path.parent, rng.uniform(0.55, 0.75), "        ")
            idx += 1
            y += rng.uniform(2.0, 4.0)
    lines.append("    }")

    lines += ['    def Xform "Hedgerow"', "    {"]
    for side, y_base in (("s", b["ymin"] + 1.2), ("n", b["ymax"] - 1.2)):
        x = b["xmin"] + 1.0
        idx = 0
        while x < b["xmax"] - 1.0:
            lines += veg_block("Barberry", f"hedge_{side}_{idx:03d}", x, y_base, ORCHARD_GROUND_Z,
                               rng.uniform(0.8, 1.2), rng.uniform(0.0, 360.0),
                               out_path.parent, 0.8, "        ")
            idx += 1
            x += rng.uniform(5.0, 7.0)
    lines.append("    }")

    lines += background_trees(layout, out_path.parent,
                              random.Random(layout["seed"] + 41000),
                              ground_z=ORCHARD_GROUND_Z)
    lines += sky_dome_block(cx, cy)
    lines += sky_light_block(out_path.parent)
    lines += ["}", ""]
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


def make_field(seed: int, split: str, lighting: str, furrow_width=None) -> dict:
    rng = random.Random(seed + 10000)
    n_ridges = rng.randint(6, 9)
    ridge_width = rng.uniform(0.55, 0.80)
    # 2.5–2.9 m 通行宽度：Ranger Mini（约 0.9 m 宽）居中时两侧各留 ~0.8 m，
    # 1.9 m 垄沟会让 4WS 底盘擦到垄体后被弹飞
    if furrow_width is None:
        furrow_width = rng.uniform(2.50, 2.90)
    furrow_width = float(furrow_width)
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
        '    custom string visual:version = "nvidia-vegetation-v2"',
        '    def Scope "Materials"',
        "    {",
    ]
    lines += material_block("Soil", "soil_basecolor.png", "soil_normal.png",
                            "soil_roughness.png", out_path.parent)
    lines += sky_material_block(out_path.parent)
    lines += [
        "    }",
    ]
    lines += ground_block("Ground", cx, cy, VISUAL_GROUND_EXTENT,
                          VISUAL_GROUND_EXTENT, 8.0, "Soil")
    # 地面碰撞仍用独立三角面片：大尺寸非均匀缩放的 Cube 当碰撞体时 PhysX 接触不稳定，
    # Ranger 静止会下沉弹跳、轮速尖峰并逐渐漂移。
    lines += [
        '    def Mesh "GroundCollider" (',
        '        prepend apiSchemas = ["PhysicsCollisionAPI", "PhysicsMeshCollisionAPI"]',
        "    )",
        "    {",
        "        int[] faceVertexCounts = [3, 3]",
        "        int[] faceVertexIndices = [0, 1, 2, 0, 2, 3]",
        f"        point3f[] points = [{vec3((cx - GROUND_EXTENT / 2, cy - GROUND_EXTENT / 2, 0.0))}, "
        f"{vec3((cx + GROUND_EXTENT / 2, cy - GROUND_EXTENT / 2, 0.0))}, "
        f"{vec3((cx + GROUND_EXTENT / 2, cy + GROUND_EXTENT / 2, 0.0))}, "
        f"{vec3((cx - GROUND_EXTENT / 2, cy + GROUND_EXTENT / 2, 0.0))}]",
        '        uniform token physics:approximation = "none"',
        "        uniform bool doubleSided = 1",
        '        token visibility = "invisible"',
        "    }",
    ]
    lines += [
        '    def Xform "Ridges"',
        "    {",
    ]
    for ridge in layout["ridges"]:
        lines += ridge_mesh_block(ridge, 2.5)
        lines += [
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
    rng = random.Random(layout["seed"] + 30000)
    species_table = [
        ("Switchgrass", 0.36, (0.95, 1.30), (0.55, 0.70)),
        ("Meadowlark", 0.20, (0.65, 0.90), (0.70, 0.90)),
        ("Lupin", 0.14, (0.60, 0.80), (0.55, 0.70)),
        ("Prairie_Dropseed", 0.20, (1.05, 1.45), (0.55, 0.70)),
        ("Grass_Short_A", 0.10, (0.18, 0.28), (0.80, 1.0)),
    ]
    cover_species = ("Grass_Short_A", "Grass_Short_C", "Grass_Trimmed_B")
    for ridge in layout["ridges"]:
        h_vis = ridge_visual_height(ridge)
        half_w = ridge["width"] / 2.0
        slot = 0

        def ridge_surface(dy: float) -> float:
            return GROUND_Z + h_vis * math.sqrt(max(0.0, 1.0 - (dy / half_w) ** 2))

        x = ridge["x0"] + 0.25
        while x < ridge["x1"] - 0.20:
            if rng.random() < 0.05:
                x += rng.uniform(0.45, 0.75)
                continue
            for dy_frac in (-0.24, 0.24):
                if rng.random() < 0.10:
                    continue
                name, _, (hmin, hmax), (wmin, wmax) = weighted_species(rng, species_table)
                dy = dy_frac * ridge["width"] + rng.uniform(-0.04, 0.04)
                lines += veg_block(name, f"plant_{ridge['index']}_{slot:03d}",
                                   x + rng.uniform(-0.05, 0.05), ridge["y"] + dy,
                                   ridge_surface(dy) - 0.012,
                                   rng.uniform(hmin, hmax), rng.uniform(0.0, 360.0),
                                   out_path.parent, rng.uniform(wmin, wmax), "        ")
                slot += 1
            if rng.random() < 0.38:
                name, _, (hmin, hmax), (wmin, wmax) = weighted_species(rng, species_table)
                dy = rng.uniform(-0.08, 0.08) * ridge["width"]
                lines += veg_block(name, f"plant_{ridge['index']}_{slot:03d}",
                                   x + rng.uniform(-0.05, 0.05), ridge["y"] + dy,
                                   ridge_surface(dy) - 0.012,
                                   rng.uniform(hmin, hmax), rng.uniform(0.0, 360.0),
                                   out_path.parent, rng.uniform(wmin, wmax), "        ")
                slot += 1
            x += rng.uniform(0.40, 0.55)

        # 低矮覆盖填满垄面，避免大面积裸土
        x = ridge["x0"] + 0.20
        while x < ridge["x1"] - 0.20:
            species = cover_species[rng.randrange(len(cover_species))]
            dy = rng.uniform(-0.38, 0.38) * ridge["width"]
            lines += veg_block(species, f"cover_{ridge['index']}_{slot:03d}", x,
                               ridge["y"] + dy, ridge_surface(dy) - 0.005,
                               rng.uniform(0.10, 0.18), rng.uniform(0.0, 360.0),
                               out_path.parent, rng.uniform(0.75, 1.0), "        ")
            slot += 1
            x += rng.uniform(0.55, 0.80)
    lines += [
        "    }",
        '    def Xform "GroundCover"',
        "    {",
    ]
    short = ("Grass_Short_A", "Grass_Short_C", "Grass_Trimmed_B")
    idx = 0
    for furrow in layout["furrows"]:
        for sign in (-1.0, 1.0):
            y_edge = furrow["y"] + sign * (furrow["width"] / 2.0 - 0.22)
            x = furrow["x0"] + 0.5
            while x < furrow["x1"] - 0.5:
                species = short[rng.randrange(len(short))]
                lines += veg_block(species, f"edge_{idx:04d}", x,
                                   y_edge + rng.uniform(-0.08, 0.08), GROUND_Z,
                                   rng.uniform(0.14, 0.30), rng.uniform(0.0, 360.0),
                                   out_path.parent, rng.uniform(0.75, 1.0), "        ")
                idx += 1
                x += rng.uniform(0.9, 1.6)
    lines += [
        "    }",
        '    def Xform "Headland"',
        "    {",
    ]
    idx = 0
    for ridge in layout["ridges"]:
        x_far = ridge["x1"] + 0.8
        for row in range(2):
            lines += veg_block("Switchgrass" if row == 0 else "Meadowlark",
                               f"head_far_{ridge['index']}_{row}", x_far + rng.uniform(0.0, 1.0),
                               ridge["y"] + rng.uniform(-0.28, 0.28) * ridge["width"], GROUND_Z,
                               rng.uniform(0.60, 1.00), rng.uniform(0.0, 360.0),
                               out_path.parent, rng.uniform(0.55, 0.75), "        ")
        x_near = ridge["x0"] - rng.uniform(0.8, 1.6)
        lines += veg_block("Meadowlark", f"head_near_{ridge['index']}", x_near,
                           ridge["y"] + rng.uniform(-0.25, 0.25) * ridge["width"], GROUND_Z,
                           rng.uniform(0.55, 0.90), rng.uniform(0.0, 360.0),
                           out_path.parent, 0.7, "        ")
        idx += 2
    lines += [
        "    }",
    ]
    lines += distant_field_block(layout, out_path.parent, random.Random(layout["seed"] + 32000))
    lines += perimeter_block(layout, out_path.parent, random.Random(layout["seed"] + 33000))
    lines += [
        '    def Xform "Hedgerow"',
        "    {",
    ]
    for side, y_base in (("s", b["ymin"] + 1.2), ("n", b["ymax"] - 1.2)):
        x = b["xmin"] + 1.0
        i = 0
        while x < b["xmax"] - 1.0:
            lines += veg_block("Barberry", f"hedge_{side}_{i:03d}", x, y_base, GROUND_Z,
                               rng.uniform(0.8, 1.2), rng.uniform(0.0, 360.0),
                               out_path.parent, 0.8, "        ")
            i += 1
            x += rng.uniform(4.0, 6.0)
    lines += [
        "    }",
    ]
    lines += background_trees(layout, out_path.parent, random.Random(layout["seed"] + 31000))
    lines += sky_dome_block(cx, cy)
    lines += sky_light_block(out_path.parent)
    lines += ["}", ""]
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
              meta_dir: Path, map_dir: Path, furrow_width=None) -> dict:
    if family == "orchard":
        layout = make_orchard(seed, split, lighting)
        usd_path = out_dir / f"{layout['layout_id']}.usda"
        write_orchard_usd(layout, usd_path)
    elif family == "field":
        layout = make_field(seed, split, lighting, furrow_width=furrow_width)
        usd_path = out_dir / f"{layout['layout_id']}.usda"
        write_field_usd(layout, usd_path)
    else:
        raise SystemExit(f"unknown family {family}")

    map_base = map_dir / layout["layout_id"]
    rasterize(layout, map_base.with_suffix(".pgm"), map_base.with_suffix(".yaml"))
    layout["usd"] = str(usd_path.relative_to(ROOT))
    layout["map"] = str(map_base.relative_to(ROOT))
    layout["layout_json"] = str((meta_dir / f"{layout['layout_id']}.json").relative_to(ROOT))
    layout["visual"] = {
        "version": "nvidia-vegetation-v2",
        "ground": "grass" if family == "orchard" else "soil",
        "sky": "assets/textures/sky_latlong.png",
    }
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
    ap.add_argument("--furrow-width", type=float, default=None,
                    help="田间垄沟通行宽度覆盖（m）；用于生成不同垄距的变体")
    args = ap.parse_args()

    out_dir = ROOT / args.out_dir
    meta_dir = ROOT / args.meta_dir
    map_dir = ROOT / args.map_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    built = []
    for seed in parse_seeds(args.seeds):
        split = args.split or split_for_seed(seed)
        lighting = args.lighting or lighting_for_seed(seed, split)
        layout = build_one(args.family, seed, split, lighting, out_dir, meta_dir, map_dir,
                           furrow_width=args.furrow_width)
        built.append(layout)
        print(f"{layout['layout_id']}: {layout['family']} {split} {lighting} "
              f"usd={layout['usd']} map={layout['map']}", flush=True)
    print(f"built {len(built)} layouts", flush=True)


if __name__ == "__main__":
    main()
