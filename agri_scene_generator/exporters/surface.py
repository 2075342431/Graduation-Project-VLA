"""栅格化世界坐标的地表覆盖、轮迹及便携 PBR 资源。"""

import math
import random

import numpy as np
from PIL import Image
from pxr import Gf, Sdf, UsdGeom, UsdShade


def blend(value, width):
    t = np.clip(value / width, 0, 1)
    return t * t * (3 - 2 * t)


def sample(texture, x, y, scale):
    h, w = texture.shape[:2]
    tx = np.floor(x * scale * w).astype(np.int32) % w
    ty = np.floor(-y * scale * h).astype(np.int32) % h
    return texture[ty, tx]


def visual_mesh(stage, name, quads, uv_at, surface):
    mesh = UsdGeom.Mesh.Define(stage, name)
    points = [point for quad in quads for point in quad]
    mesh.CreatePointsAttr(points)
    mesh.CreateFaceVertexCountsAttr([4] * len(quads))
    mesh.CreateFaceVertexIndicesAttr(list(range(len(points))))
    mesh.CreateSubdivisionSchemeAttr("none")
    uv = UsdGeom.PrimvarsAPI(mesh).CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, "vertex")
    uv.Set([uv_at(x, y) for x, y, _ in points])
    UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(surface)


def far_elevation(x, y, width, depth, margin):
    x, y = x - width / 2, y - depth / 2
    beyond = max(abs(x) - width / 2, abs(y) - depth / 2) - margin
    t = min(1, max(0, beyond / 100))
    return t * t * (1.7 + 1.05 * math.sin(.033 * x + .027 * y) + .6 * math.sin(.085 * y))


def distant_ground(stage, scene, directory, material, margin):
    width, depth = scene["terrain"]["length"], scene["terrain"]["width"]
    reach = max(320.0, 4 * margin)
    rx, ry = width / 2 + reach, depth / 2 + reach
    ox, oy = width / 2, depth / 2
    name = "orchard_surroundings.png"
    x = np.linspace(-rx, rx, 1536, dtype=np.float32)[None, :]
    y = np.linspace(ry, -ry, 1536, dtype=np.float32)[:, None]
    edge = np.maximum(np.abs(x) - width / 2, np.abs(y) - depth / 2)
    cover = scene["assets"].get("surface_cover") or scene["assets"]["ground_cover"]
    with Image.open(directory / "assets" / cover["diffuse"]) as img:
        grass = np.asarray(img.convert("RGB"), dtype=np.float32)
    meadow = sample(grass, x + ox, y + oy, 1.05)
    field = (.5 + .5 * np.sin(.17 * x + .079 * y + .32 * np.sin(.05 * y)))
    patches = .67 * np.sin(.072 * x - .099 * y) + .33 * np.sin(.21 * x + .18 * y)
    far_color = (np.array([92, 91, 54], dtype=np.float32)
                 + field[..., None] * [14, 8, -4] + patches[..., None] * [10, 12, 4])
    transition = blend(edge - margin, max(18, min(45, margin)))[..., None]
    color = meadow * (1 - transition) + far_color * transition
    Image.fromarray(np.clip(color, 0, 255).astype(np.uint8)).save(directory / "assets" / name)

    def uv(px, py):
        return ((px + reach) / (2 * rx), (py + reach) / (2 * ry))

    def position(px, py):
        return px, py, far_elevation(px, py, width, depth, margin)

    def axes(size):
        inner = [-margin, size + margin]
        return ([-reach + i * (reach - margin) / 24 for i in range(24)]
                + inner + [size + margin + i * (reach - margin) / 24 for i in range(1, 25)])

    columns, rows = axes(width), axes(depth)
    quads = [(position(x0, y0), position(x1, y0), position(x1, y1), position(x0, y1))
             for x0, x1 in zip(columns, columns[1:]) for y0, y1 in zip(rows, rows[1:])
             if x1 <= -margin or x0 >= width + margin or y1 <= -margin or y0 >= depth + margin]
    definition = {"diffuse": name, "color": cover["color"]}
    visual_mesh(stage, "/World/DistantGround", quads, uv, material(stage, definition, "/World/FarMeadow"))


def path_distance(x, y, points):
    best = np.full((y.shape[0], x.shape[1]), np.inf, dtype=np.float32)
    for (x0, y0), (x1, y1) in zip(points, points[1:]):
        dx, dy = x1 - x0, y1 - y0
        t = np.clip(((x - x0) * dx + (y - y0) * dy) / (dx * dx + dy * dy), 0, 1)
        np.minimum(best, np.hypot(x - x0 - dx * t, y - y0 - dy * t), out=best)
    return best


def cover_weights(scene, x, y):
    surface = scene["surface"]
    settings = surface["settings"]
    width, depth = (scene["terrain"][key] for key in ("length", "width"))
    phase = random.Random(f"{scene['seed']}:surface").uniform(0, math.tau)
    edge_noise = .09 * np.sin(1.2 * x + 2.2 * y + phase) + .045 * np.sin(4.7 * x - 3.1 * y)
    broad = np.sin(.66 * x + .41 * y + phase) * np.sin(.17 * x - .19 * y - phase)
    edge = np.maximum(np.maximum(-x, x - width), np.maximum(-y, y - depth))
    grass = .86 * blend(edge + 1.25, 2.2)
    tracks = np.zeros_like(grass)
    if orchard := scene.get("environment"):
        dx, dy = orchard["tangent"]
        px, py = x - orchard["origin"][0], y - orchard["origin"][1]
        u, v = px * dx + py * dy, py * dx - px * dy
        last = (orchard["row_count"] - 1) * orchard["row_spacing"]
        nearest = np.clip(np.round(v / orchard["row_spacing"]), 0, orchard["row_count"] - 1)
        strip = np.abs(v - nearest * orchard["row_spacing"])
        planting = blend(u + .58, .8) * blend(orchard["length"] + .58 - u, .8)
        band = blend(v + .92, .7) * blend(last + .92 - v, .7)
        bare = (1 - blend(strip - orchard["settings"]["tree_strip_width"] / 2 + edge_noise, .27))
        grass = np.maximum(grass, planting * band * (1 - bare) * (settings["alley"] == "grass"))
        centers = np.abs((v % orchard["row_spacing"]) - orchard["row_spacing"] / 2)
        tracks = planting * band * (1 - blend(np.abs(centers - settings["track_half_gauge"]
                                                      + .3 * edge_noise), .24))
        if settings["alley"] == "compacted":
            tracks = np.maximum(tracks, .45 * planting * band)
    elif scene.get("agriculture", {}).get("kind") == "field":
        # 无论作物行直、弯或折，田间路的两道轮迹来自导航中心线。
        for lane in scene.get("navigation", {}).get("lanes", []):
            d = path_distance(x, y, lane["centerline"])
            tracks = np.maximum(tracks, 1 - blend(np.abs(d - settings["track_half_gauge"]), .22))

    context = settings.get("context")
    if context:
        field_cover = np.zeros_like(grass)
        for block in surface["context_blocks"]:
            x0, y0, x1, y1 = block["bounds"]
            interior = blend(np.minimum(np.minimum(x - x0, x1 - x), np.minimum(y - y0, y1 - y)), 1.35)
            d = np.minimum.reduce([np.abs(y - row) for row in block["row_ys"]])
            rows = blend(d + edge_noise - .48, .46)
            field_cover = np.maximum(field_cover, interior * (.13 + .83 * rows))
        road = blend(edge + .75, 1.6) * (1 - blend(edge - context["road_width"] + .65, 1.6))
        band = blend(edge - context["road_width"] + .75, 1.2)
        grass = (grass * (1 - band) + field_cover * band) * (1 - .96 * road)
        grass = np.maximum(grass, .83 * blend(edge - context["road_width"] - context["block_depth"], 4.5))
    grass = np.clip(grass * (.94 + .09 * broad) - tracks * settings["track_strength"] * .67, 0, 1)
    return grass, tracks * settings["track_strength"], broad


def bake(scene, directory, name, bbox, detailed):
    x0, y0, x1, y1 = bbox
    cap, density = (2560, 65) if detailed else (2048, 17)
    w, h = (min(cap, max(96, math.ceil(d * density))) for d in (x1 - x0, y1 - y0))
    x = np.linspace(x0, x1, w, dtype=np.float32)[None, :]
    y = np.linspace(y1, y0, h, dtype=np.float32)[:, None]
    grass, tracks, broad = cover_weights(scene, x, y)
    definitions = scene["assets"]["material"], scene["assets"]["surface_cover"]
    rx, ry = .79 * x - .613 * y, .613 * x + .79 * y

    def samples(entry, kind, texture_scale, fallback):
        if not entry.get(kind):
            return np.full((1, 1, 3), fallback, dtype=np.float32)
        with Image.open(directory / "assets" / entry[kind]) as img:
            source = np.asarray(img.convert("RGB"), dtype=np.float32)
        a = sample(source, x, y, texture_scale)
        if kind == "normal":
            return a
        b = sample(source, rx + 2, ry - 3, texture_scale * .61)
        mix = (.50 + .20 * broad)[..., None]
        return a * mix + b * (1 - mix)

    ink = grass[..., None]
    result = {"color": definitions[0]["color"], "clamp": True}
    channels = [("diffuse", 120)]
    if detailed:
        channels += [("roughness", 220), ("normal", (128, 128, 255))]
    for kind, fallback in channels:
        loam, turf = (samples(entry, kind, scale, fallback)
                      for entry, scale in zip(definitions, (.68, 1.35)))
        if kind == "diffuse":
            loam = loam * np.array([.96, .91, .86], dtype=np.float32)
            turf = turf * np.array([.72, 1.09, .62], dtype=np.float32)
        values = loam * (1 - ink) + turf * ink
        if kind == "diffuse":
            values *= (1 + .10 * broad + .16 * tracks)[..., None]
        elif kind == "roughness":
            values += 11 * tracks[..., None]
        else:
            values = values * .62 + np.array([128, 128, 255], dtype=np.float32) * .38
        pixels = np.clip(values, 0, 255).astype(np.uint8)
        file = f"{name}_{kind}.{'png' if kind == 'normal' else 'jpg'}"
        color = Image.fromarray(pixels[..., 0] if kind == "roughness" else pixels)
        color.save(directory / "assets" / file, **({"quality": 92} if kind != "normal" else {}))
        result[kind] = file
    return result


def ground_surface(stage, scene, directory, material):
    width, depth = (scene["terrain"][key] for key in ("length", "width"))
    margin = scene["surface"]["settings"]["margin"]
    skirt = min(margin, 4)

    def quad(x0, y0, x1, y1):
        return [(x0, y0, 0), (x1, y0, 0), (x1, y1, 0), (x0, y1, 0)]

    def patch(prim, name, rings, pad, detailed, shader):
        bbox = -pad, -pad, width + pad, depth + pad
        definition = bake(scene, directory, name, bbox, detailed)
        uv = lambda x, y: ((x + pad) / (width + 2 * pad), (y + pad) / (depth + 2 * pad))
        visual_mesh(stage, prim, rings, uv, material(stage, definition, shader))

    patch("/World/Ground", "surface_core", [quad(-skirt, -skirt, width + skirt, depth + skirt)],
          skirt, True, "/World/Soil")
    if margin > skirt:
        rings = [quad(-margin, -margin, width + margin, -skirt),
                 quad(-margin, depth + skirt, width + margin, depth + margin),
                 quad(-margin, -skirt, -skirt, depth + skirt),
                 quad(width + skirt, -skirt, width + margin, depth + skirt)]
        patch("/World/SurroundingGround", "surface_context", rings, margin, False, "/World/ContextGround")
        distant_ground(stage, scene, directory, material, margin)


def context_plants(stage, surface, reference):
    scope = "/World/VisualContext"
    UsdGeom.Scope.Define(stage, scope)
    instancer = UsdGeom.PointInstancer.Define(stage, f"{scope}/Crops")
    prototype = UsdGeom.Xform.Define(stage, f"{scope}/Crops/Prototypes/Crop")
    prototype.GetPrim().GetReferences().AddReference(*reference)
    all_plants = [p for block in surface["context_blocks"] for p in block["instances_xy_yaw_scale"]]
    instancer.CreatePrototypesRel().AddTarget(prototype.GetPath())
    instancer.CreateProtoIndicesAttr([0] * len(all_plants))
    instancer.CreatePositionsAttr([(x, y, 0) for x, y, yaw, scale in all_plants])
    instancer.CreateScalesAttr([(scale,) * 3 for x, y, yaw, scale in all_plants])
    instancer.CreateOrientationsAttr([Gf.Quath(math.cos(math.radians(yaw) / 2),
                                               Gf.Vec3h(0, 0, math.sin(math.radians(yaw) / 2)))
                                     for x, y, yaw, scale in all_plants])
