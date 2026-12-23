"""真值驱动的种植床坡面、温室板材与设施饰面。"""

import math

import numpy as np
from PIL import Image
from pxr import Gf, Sdf, UsdGeom, UsdLux, UsdPhysics, UsdShade


def mesh(stage, path, points, faces, finish, st=None):
    shape = UsdGeom.Mesh.Define(stage, path)
    shape.CreatePointsAttr(points)
    shape.CreateFaceVertexCountsAttr([len(face) for face in faces])
    shape.CreateFaceVertexIndicesAttr([i for face in faces for i in face])
    shape.CreateSubdivisionSchemeAttr("none")
    shape.CreateDoubleSidedAttr(True)
    if st is not None:
        UsdGeom.PrimvarsAPI(shape).CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, "vertex").Set(st)
    UsdShade.MaterialBindingAPI.Apply(shape.GetPrim()).Bind(finish)
    return shape


def bed_mesh_data(obstacle):
    sections, top, height = (obstacle[k] for k in ("sections", "top_fraction", "height"))
    shoulder = (1 - top) / 2
    profile = [(0, 0), (.33 * shoulder, .22), (.72 * shoulder, .75), (shoulder, 1),
               (1 - shoulder, 1), (1 - .72 * shoulder, .75), (1 - .33 * shoulder, .22), (1, 0)]
    points = [(a[0] + u * (b[0] - a[0]), a[1] + u * (b[1] - a[1]), z * height)
              for a, b in sections for u, z in profile]
    n = len(profile)
    faces = [[i + j, i + j + 1, i + j + n + 1, i + j + n]
             for i in range(0, len(points) - n, n) for j in range(n - 1)]
    faces += [list(reversed(range(n))), list(range(len(points) - n, len(points)))]
    return points, faces


def bed_mesh(stage, path, obstacle, finish):
    points, faces = bed_mesh_data(obstacle)
    shape = mesh(stage, path, points, faces, finish, [(x * .74, y * .74) for x, y, _ in points])
    UsdPhysics.CollisionAPI.Apply(shape.GetPrim())
    UsdPhysics.MeshCollisionAPI.Apply(shape.GetPrim()).CreateApproximationAttr("none")


def structures(stage, agriculture, material):
    root = "/World/FarmStructures"
    UsdGeom.Scope.Define(stage, root)
    finishes = {
        "frame": material(stage, {"color": (.56, .60, .59), "metallic": .65,
                                  "roughness_value": .62}, f"{root}/FrameFinish"),
        "drip_line": material(stage, {"color": (.035, .043, .039), "roughness_value": .73},
                              f"{root}/DripFinish"),
    }
    for line in agriculture["structures"]:
        a, b = (Gf.Vec3d(*p) for p in line["points"])
        delta = b - a
        cyl = UsdGeom.Cylinder.Define(stage, f"{root}/{line['id']}")
        cyl.CreateAxisAttr("Z")
        cyl.CreateRadiusAttr(line["radius"])
        cyl.CreateHeightAttr(delta.GetLength())
        cyl.AddTranslateOp().Set((a + b) / 2)
        cyl.AddOrientOp(UsdGeom.XformOp.PrecisionDouble).Set(Gf.Rotation(Gf.Vec3d(0, 0, 1), delta).GetQuat())
        UsdShade.MaterialBindingAPI.Apply(cyl.GetPrim()).Bind(finishes[line["kind"]])
    if agriculture.get("panels"):
        film = material(stage, {"color": (.71, .81, .77), "opacity": .24,
                                "roughness_value": .51}, f"{root}/FilmFinish")
        panels = agriculture["panels"]
        points = [p for panel in panels for p in panel["points"]]
        mesh(stage, f"{root}/FilmPanels", points, [list(range(i, i + 4)) for i in range(0, len(points), 4)], film)
    if diffuse := agriculture.get("diffuse_lighting"):
        # 预览渲染用面积光近似薄膜透射后的漫射天光。
        for i, p in enumerate(diffuse["centers"]):
            light = UsdLux.RectLight.Define(stage, f"{root}/TransmittedSky_{i}")
            light.CreateIntensityAttr(diffuse["strength"])
            light.CreateWidthAttr(diffuse["width"])
            light.CreateHeightAttr(diffuse["span"])
            light.CreateColorAttr((.91, .95, 1.0))
            UsdGeom.Xformable(light).AddTranslateOp().Set(Gf.Vec3d(*p))


def post_finish(stage, scene, directory, material):
    metal = scene["environment"]["settings"]["trellis"].get("post_material") == "galvanized"
    if metal:
        definition = {"color": (.31, .34, .34), "metallic": .73, "roughness_value": .68}
    else:
        rng = np.random.default_rng(scene["seed"] & ((1 << 64) - 1))
        u = np.linspace(0, 1, 256)[None, :]
        v = np.linspace(0, 1, 512)[:, None]
        fibre = np.sin(328 * u + 1.3 * np.sin(7 * v + 13 * u))
        wash = np.sin(25 * u + 1.8 * np.sin(8 * v))
        level = .95 + .09 * fibre + .11 * wash + rng.normal(0, .024, (512, 256))
        rgb = level[..., None] * np.array([139, 116, 86])
        name = "trellis_wood_grain.jpg"
        Image.fromarray(np.clip(rgb, 0, 255).astype(np.uint8)).save(directory / "assets" / name, quality=93)
        definition = {"color": (.26, .19, .12), "diffuse": name, "roughness_value": .88}
    return material(stage, definition, "/World/PostFinish")


def render_post(stage, obstacle, finish):
    x, y, z = obstacle["center"]
    n = 20
    a = obstacle["radius"]
    h = obstacle["height"] / 2
    rim = [(x + a * math.cos(i * math.tau / n), y + a * math.sin(i * math.tau / n))
           for i in range(n)]
    rim.append(rim[0])
    points = [(px, py, z + k * h) for k in (-1, 1) for px, py in rim]
    faces = [[i, i + 1, i + n + 2, i + n + 1] for i in range(n)]
    faces.append(list(range(n + 1, 2 * n + 1)))
    uv = [(i / n, v) for v in (0.0, 1.0) for i in range(n + 1)]
    mesh(stage, f"/World/VisiblePosts/{obstacle['id']}", points, faces, finish, uv)
