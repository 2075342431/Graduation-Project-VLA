"""果园的连续地表、设施与场外植被 USD。"""

import math
import random

import numpy as np
from PIL import Image
from pxr import Gf, UsdGeom, UsdShade

from ..generators.geometry import offset
from .surface import blend, distant_ground, far_elevation, sample, visual_mesh


def terrain_texture(scene, directory, skirt):
    width, depth = scene["terrain"]["length"], scene["terrain"]["width"]
    environment = scene["environment"]
    options = environment["settings"]
    ox, oy = environment["origin"]
    dx, dy = environment["tangent"]
    nx, ny = (min(2048, max(128, math.ceil((n + 2 * skirt) * 54))) for n in (width, depth))
    x = np.linspace(-skirt, width + skirt, nx, dtype=np.float32)[None, :]
    y = np.linspace(depth + skirt, -skirt, ny, dtype=np.float32)[:, None]
    u = (x - ox) * dx + (y - oy) * dy
    v = (y - oy) * dx - (x - ox) * dy
    spacing = environment["row_spacing"]
    last_row = spacing * (environment["row_count"] - 1)
    length = environment["length"]
    phase = random.Random(f"{scene['seed']}:orchard_surface").uniform(0, math.tau)
    broad = (np.sin(.83 * x + .41 * y + phase) + np.sin(.33 * x - .64 * y - phase)) * .5
    uneven = .72 * np.sin(3.7 * u + 1.45 * v + phase) + .28 * np.sin(9.3 * u - 3.5 * v)
    lateral = np.abs(v - np.clip(np.round(v / spacing), 0, environment["row_count"] - 1) * spacing)
    # 树下露出裸土。沿行轮迹轻于树盘，地头呈连续压实土路。
    planting = blend(u + .65, .85) * blend(length - u + .65, .85)
    strips = (1 - blend(lateral - options["tree_strip_width"] / 2 + .10 * uneven, .24)) * planting
    wheel = np.abs(np.abs((v % spacing) - spacing / 2) - .31)
    tracks = (1 - blend(wheel + .065 * uneven, .24)) * planting
    alley_inside = blend(v + 1.2, .6) * blend(last_row + 1.2 - v, .6)
    head_left = blend(u + options["headland_depth"] + .25, .9) * (1 - blend(u + .44, .96))
    head_right = blend(u - length + .45, .96) * blend(
        length + options["headland_depth"] + .28 - u, .95)
    headland = (head_left + head_right) * alley_inside
    dirt = np.clip(np.maximum(strips, np.maximum(.88 * headland, .54 * tracks * alley_inside)), 0, 1)

    def image(entry):
        with Image.open(directory / "assets" / entry["diffuse"]) as img:
            return np.asarray(img.convert("RGB"), dtype=np.float32)

    soil, grass = image(scene["assets"]["material"]), image(scene["assets"]["ground_cover"])
    tint = (1 + .12 * broad + .035 * uneven)[..., None]
    blend_uv = (.47 + .23 * broad)[..., None]
    rx, ry = x * .731 - y * .682, x * .682 + y * .731

    def patterned(texture, scale):
        return (sample(texture, x, y, scale) * blend_uv
                + sample(texture, rx + 2, ry - 3, scale * .63) * (1 - blend_uv))

    soil_color = patterned(soil, .82) * np.array([1.11, 1.02, .93], dtype=np.float32)
    grass_color = patterned(grass, 1.05)
    color = (soil_color * dirt[..., None] + grass_color * (1 - dirt[..., None])) * tint
    if skirt:
        edge = np.minimum(np.minimum(x + skirt, width + skirt - x),
                          np.minimum(y + skirt, depth + skirt - y))
        border = blend(edge, min(1.4, skirt))[..., None]
        color = color * border + sample(grass, x, y, 1.05) * (1 - border)
    texture = directory / "assets" / "orchard_surface.png"
    Image.fromarray(np.clip(color, 0, 255).astype(np.uint8)).save(texture)
    return texture.name


def ground_surface(stage, scene, directory, material):
    width, depth = scene["terrain"]["length"], scene["terrain"]["width"]
    margin = scene["environment"]["settings"]["surroundings_margin"]
    skirt = min(4.5, margin)
    texture = terrain_texture(scene, directory, skirt)
    definition = {"diffuse": texture, "color": scene["assets"]["material"]["color"]}

    def quad(x0, y0, x1, y1):
        return [(x0, y0, 0), (x1, y0, 0), (x1, y1, 0), (x0, y1, 0)]

    inside = quad(-skirt, -skirt, width + skirt, depth + skirt)
    visual_mesh(stage, "/World/Ground", [inside],
                lambda x, y: ((x + skirt) / (width + 2 * skirt), (y + skirt) / (depth + 2 * skirt)),
                material(stage, definition))
    if margin > skirt:
        ring = [
            quad(-margin, -margin, width + margin, -skirt),
            quad(-margin, depth + skirt, width + margin, depth + margin),
            quad(-margin, -skirt, -skirt, depth + skirt),
            quad(width + skirt, -skirt, width + margin, depth + skirt),
        ]
        visual_mesh(stage, "/World/SurroundingGround", ring, lambda x, y: (x * 1.05, y * 1.05),
                    material(stage, scene["assets"]["ground_cover"], "/World/Meadow"))
        distant_ground(stage, scene, directory, material, margin)


def visual_objects(stage, scene, references, transform, material):
    environment = scene["environment"]
    UsdGeom.Scope.Define(stage, "/World/AgriculturalStructures")
    for line in environment["structures"]:
        p0, p1 = (Gf.Vec3d(*p) for p in line["points"])
        direction = p1 - p0
        cylinder = UsdGeom.Cylinder.Define(stage, f"/World/AgriculturalStructures/{line['id']}")
        radius = line["radius"]
        half = direction.GetLength() / 2
        cylinder.CreateAxisAttr("Z")
        cylinder.CreateRadiusAttr(radius)
        cylinder.CreateHeightAttr(2 * half)
        cylinder.CreateExtentAttr([(-radius, -radius, -half), (radius, radius, half)])
        cylinder.AddTranslateOp().Set((p0 + p1) / 2)
        quat = Gf.Rotation(Gf.Vec3d(0, 0, 1), direction).GetQuat()
        cylinder.AddOrientOp(UsdGeom.XformOp.PrecisionDouble).Set(quat)
        color = (.24, .25, .25) if line["kind"] == "trellis_wire" else (.04, .045, .041)
        if "surface" in scene:
            finish = {"color": color, "metallic": .7 if line["kind"] == "trellis_wire" else 0,
                      "roughness_value": .58}
            root = "/World/WireFinish" if line["kind"] == "trellis_wire" else "/World/DripFinish"
            UsdShade.MaterialBindingAPI.Apply(cylinder.GetPrim()).Bind(material(stage, finish, root))
        else:
            cylinder.CreateDisplayColorAttr([color])

    if "surface" in scene:
        return

    if references:
        source = references.get("apple_round", next(iter(references.values())))
        UsdGeom.Scope.Define(stage, "/World/SurroundingTrees")

        def tree(path, position, yaw, scale):
            root = UsdGeom.Xform.Define(stage, f"/World/SurroundingTrees/{path}")
            transform(root.GetPrim(), position, yaw, scale)
            mesh = UsdGeom.Xform.Define(stage, f"{root.GetPath()}/Visual").GetPrim()
            mesh.GetReferences().AddReference(*source)
            mesh.SetInstanceable(True)

        for plant in environment["background_trees"]:
            tree(plant["id"], plant["position"], plant["yaw_deg"], (plant["scale"],) * 3)
        margin = environment["settings"]["surroundings_margin"]
        if margin >= 30:
            width, depth = scene["terrain"]["length"], scene["terrain"]["width"]
            distance = margin + 48
            border = ((-distance, -distance), (width + distance, -distance),
                      (width + distance, depth + distance), (-distance, depth + distance))
            rng = random.Random(f"{scene['seed']}:orchard_shelterbelt")
            for side, (a, b) in enumerate(zip(border, (*border[1:], border[0]))):
                for i in range(math.ceil(math.dist(a, b) / 2.55)):
                    fraction = i * 2.55 / math.dist(a, b)
                    x, y = [p + (q - p) * fraction + rng.uniform(-1.4, 1.4) for p, q in zip(a, b)]
                    z = far_elevation(x, y, width, depth, margin) - .08
                    horizontal = rng.uniform(1.45, 2.1)
                    tree(f"shelter_{side}_{i}", (x, y, z), rng.uniform(0, 360),
                         (horizontal, horizontal, rng.uniform(1.9, 2.8)))

    rng = random.Random(f"{scene['seed']}:orchard_grass")
    points, colors = [], []
    spacing, length = environment["row_spacing"], environment["length"]
    bare = environment["settings"]["tree_strip_width"] / 2 + .12
    for lane in range(environment["row_count"] - 1):
        for _ in range(min(6000, int(length * (spacing - 2 * bare) * 31))):
            u = rng.uniform(.15, length - .15)
            v = rng.uniform(bare, spacing - bare)
            if abs(abs(v - spacing / 2) - .31) < .11 and rng.random() < .8:
                continue
            x, y = offset(environment["origin"], environment["tangent"], u, lane * spacing + v)
            for _ in range(4):
                angle = rng.uniform(0, math.tau)
                dx, dy = math.cos(angle), math.sin(angle)
                height, width = rng.uniform(.024, .086), rng.uniform(.006, .012)
                points += [(x - dx * width, y - dy * width, .003),
                           (x + dx * width, y + dy * width, .003),
                           (x + dy * height * .35, y - dx * height * .35, height)]
                value = rng.uniform(.76, 1.18)
                colors.append((.11 * value, .18 * value, .047 * value))
    if points:
        grass = UsdGeom.Mesh.Define(stage, "/World/GrassBlades")
        grass.CreatePointsAttr(points)
        grass.CreateFaceVertexCountsAttr([3] * len(colors))
        grass.CreateFaceVertexIndicesAttr(list(range(len(points))))
        grass.CreateSubdivisionSchemeAttr("none")
        grass.CreateDoubleSidedAttr(True)
        grass.CreateDisplayColorPrimvar("uniform").Set(colors)
