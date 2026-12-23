"""将同一份布局写入可搬移的 OpenUSD 场景。"""

import math
import shutil
from pathlib import Path

from pxr import Gf, Sdf, Usd, UsdGeom, UsdLux, UsdPhysics, UsdShade, UsdUtils

from ..registry import safe_asset
from .facilities import bed_mesh, post_finish, render_post, structures
from .orchard import ground_surface, visual_objects
from .surface import context_plants, ground_surface as layered_ground


def transform(prim, position, yaw=0.0, scale=(1, 1, 1)):
    xform = UsdGeom.Xformable(prim)
    xform.AddTranslateOp().Set(Gf.Vec3d(*position))
    xform.AddRotateZOp().Set(yaw)
    xform.AddScaleOp().Set(Gf.Vec3f(*scale))


def stage_at(path, root):
    stage = Usd.Stage.CreateNew(str(path))
    stage.SetDefaultPrim(UsdGeom.Xform.Define(stage, root).GetPrim())
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    return stage


def display_color(shape, color):
    shape.CreateDisplayColorAttr([Gf.Vec3f(*color)])


def sphere(stage, name, xyz, scale, color, yaw=0.0):
    shape = UsdGeom.Sphere.Define(stage, name)
    shape.CreateRadiusAttr(1.0)
    shape.CreateExtentAttr([(-1, -1, -1), (1, 1, 1)])
    transform(shape.GetPrim(), xyz, yaw=yaw, scale=scale)
    display_color(shape, color)


def make_procedural(path, kind, variant):
    stage = stage_at(path, "/Plant")
    height, radius = (variant["geometry"][key] for key in ("height", "canopy_radius"))
    color = variant["color"]
    if kind == "apple_tree":
        trunk = UsdGeom.Cylinder.Define(stage, "/Plant/Trunk")
        trunk_height = height * 0.62
        trunk_radius = variant["collision"]["radius"] * 0.80
        trunk.CreateRadiusAttr(trunk_radius)
        trunk.CreateHeightAttr(trunk_height)
        trunk.CreateAxisAttr("Z")
        transform(trunk.GetPrim(), (0, 0, trunk_height / 2))
        display_color(trunk, (0.28, 0.14, 0.07))
        sphere(stage, "/Plant/Crown", (0, 0, height * 0.72),
               (radius, radius * 0.86, height * 0.28), color)
        for k in range(6):
            angle = k * math.tau / 6
            x, y = math.cos(angle), math.sin(angle)
            sphere(stage, f"/Plant/Foliage_{k}", (x * radius * .52, y * radius * .52, height * .70),
                   (radius * .46, radius * .45, height * .21), color)
            sphere(stage, f"/Plant/Fruit_{k}", (x * radius * .70, y * radius * .70, height * .54),
                   (.062, .062, .063), (.65, .025, .018))
    else:
        for k in range(8):
            angle = k * math.tau / 8
            x, y = math.cos(angle), math.sin(angle)
            sphere(stage, f"/Plant/Leaf_{k}", (x * radius * .42, y * radius * .42, height * .27),
                   (radius * .58, radius * .32, height * .22), color, math.degrees(angle))
        sphere(stage, "/Plant/Head", (0, 0, height * .52),
               (radius * .64, radius * .64, height * .48), (.43, .61, .26))
    stage.GetRootLayer().Save()


def cube(stage, name, center, size, yaw=0.0):
    shape = UsdGeom.Cube.Define(stage, name)
    shape.CreateSizeAttr(1.0)
    shape.CreateExtentAttr([(-.5, -.5, -.5), (.5, .5, .5)])
    transform(shape.GetPrim(), center, yaw=yaw, scale=size)
    UsdPhysics.CollisionAPI.Apply(shape.GetPrim())
    return shape


def material(stage, definition, root="/World/Soil"):
    mat = UsdShade.Material.Define(stage, root)
    shader = UsdShade.Shader.Define(stage, f"{root}/Surface")
    shader.CreateIdAttr("UsdPreviewSurface")
    mat.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
    shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*definition["color"]))
    shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(definition.get("roughness_value", .9))
    if "metallic" in definition:
        shader.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(definition["metallic"])
    if "opacity" in definition:
        shader.CreateInput("opacity", Sdf.ValueTypeNames.Float).Set(definition["opacity"])
    if any(definition.get(k) for k in ("diffuse", "roughness", "normal")):
        reader = UsdShade.Shader.Define(stage, f"{root}/UV")
        reader.CreateIdAttr("UsdPrimvarReader_float2")
        reader.CreateInput("varname", Sdf.ValueTypeNames.Token).Set("st")
        uv = reader.CreateOutput("result", Sdf.ValueTypeNames.Float2)
        for key, field, output, output_type, color_space in (
            ("diffuse", "diffuseColor", "rgb", Sdf.ValueTypeNames.Float3, "sRGB"),
            ("roughness", "roughness", "r", Sdf.ValueTypeNames.Float, "raw"),
            ("normal", "normal", "rgb", Sdf.ValueTypeNames.Float3, "raw"),
        ):
            if key not in definition:
                continue
            texture = UsdShade.Shader.Define(stage, f"{root}/{key}")
            texture.CreateIdAttr("UsdUVTexture")
            texture.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(f"./assets/{definition[key]}")
            texture.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(uv)
            texture.CreateInput("sourceColorSpace", Sdf.ValueTypeNames.Token).Set(color_space)
            wrap = "clamp" if definition.get("clamp") else "repeat"
            texture.CreateInput("wrapS", Sdf.ValueTypeNames.Token).Set(wrap)
            texture.CreateInput("wrapT", Sdf.ValueTypeNames.Token).Set(wrap)
            if key == "normal":
                texture.CreateInput("scale", Sdf.ValueTypeNames.Float4).Set(Gf.Vec4f(2, 2, 2, 1))
                texture.CreateInput("bias", Sdf.ValueTypeNames.Float4).Set(Gf.Vec4f(-1, -1, -1, 0))
                shader.CreateInput(field, Sdf.ValueTypeNames.Normal3f)
            shader.GetInput(field).ConnectToSource(texture.CreateOutput(output, output_type))
    return mat


def ground(stage, scene, directory):
    length, width = (scene["terrain"][key] for key in ("length", "width"))
    # Ranger 在大尺寸非均匀缩放 Cube 上不稳定，沿用已验证的三角网格地面做法。
    corners = [(0, 0, 0), (length, 0, 0), (length, width, 0), (0, width, 0)]
    collision = UsdGeom.Mesh.Define(stage, "/World/GroundCollision")
    collision.CreatePointsAttr(corners)
    collision.CreateFaceVertexCountsAttr([3, 3])
    collision.CreateFaceVertexIndicesAttr([0, 1, 2, 0, 2, 3])
    collision.CreateSubdivisionSchemeAttr("none")
    collision.CreateDoubleSidedAttr(True)
    collision.CreateExtentAttr([(0, 0, 0), (length, width, 0)])
    UsdPhysics.CollisionAPI.Apply(collision.GetPrim())
    UsdPhysics.MeshCollisionAPI.Apply(collision.GetPrim()).CreateApproximationAttr("none")
    collision.MakeInvisible()
    if "surface" in scene:
        layered_ground(stage, scene, directory, material)
        return
    if "environment" in scene:
        ground_surface(stage, scene, directory, material)
        return
    mesh = UsdGeom.Mesh.Define(stage, "/World/Ground")
    mesh.CreatePointsAttr(corners)
    mesh.CreateFaceVertexCountsAttr([4])
    mesh.CreateFaceVertexIndicesAttr([0, 1, 2, 3])
    mesh.CreateSubdivisionSchemeAttr("none")
    mesh.CreateNormalsAttr([(0, 0, 1)] * 4)
    mesh.SetNormalsInterpolation("vertex")
    uv = UsdGeom.PrimvarsAPI(mesh).CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, "vertex")
    uv.Set([(0, 0), (length, 0), (length, width), (0, width)])
    UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(material(stage, scene["assets"]["material"]))


def lights(stage, definition):
    dome = UsdLux.DomeLight.Define(stage, "/World/Sky")
    dome.CreateIntensityAttr(definition["dome_intensity"])
    if definition.get("hdri"):
        # Isaac 在米制 Z-up 场景中会按原始 latlong 方向显示水平地平线。
        dome.CreateTextureFileAttr(f"./assets/{definition['hdri']}")
        dome.CreateTextureFormatAttr("latlong")
    if definition["sun_intensity"]:
        sun = UsdLux.DistantLight.Define(stage, "/World/Sun")
        sun.CreateIntensityAttr(definition["sun_intensity"])
        sun.CreateAngleAttr(definition["sun_angle"])
        UsdGeom.Xformable(sun).AddRotateXYZOp().Set(Gf.Vec3f(32, -24, 0))


def check_usd_resources(path, root, declared=None):
    layers, assets, unresolved = UsdUtils.ComputeAllDependencies(Sdf.AssetPath(str(path.resolve())))
    if unresolved or not layers:
        raise ValueError(f"{path.name}: USD 资源无法解析 {list(unresolved)}")
    root = root.resolve()
    for layer in layers:
        for reference in layer.GetExternalReferences():
            if Path(reference).is_absolute() or "://" in reference:
                raise ValueError(f"{layer.identifier}: USD 引用需要相对路径 {reference}")
    files = {Path(layer.realPath).resolve() for layer in layers}
    files.update(Path(p).resolve() for p in assets)
    for file in files:
        if not file.is_relative_to(root) or not file.is_file():
            raise ValueError(f"{path.name}: USD 资源必须位于场景目录 {file}")
        if declared is not None and file.relative_to(root).as_posix() not in declared:
            raise ValueError(f"{path.name}: 未登记资源 {file.relative_to(root)}，请补充 resources")


def export_usd(scene, directory, registry_path):
    assets = scene["assets"]
    for relative in assets["files"]:
        target = directory / "assets" / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(safe_asset(registry_path.parent, relative), target)
    instances = scene["plant_instances"]
    species = instances[0]["crop_type"] if instances else None
    variants = {plant["variant_id"] for plant in instances}
    if scene.get("environment", {}).get("background_trees"):
        species = "apple_tree"
        variants.add("apple_round" if "apple_round" in assets["plants"] else next(iter(assets["plants"])))
    entries = assets["plants"].copy()
    context = assets.get("context_plant")
    if context and scene["surface"]["context_blocks"]:
        species = scene["surface"]["crop_type"]
        variants.add(context["id"])
        entries[context["id"]] = context
    references = {}
    for variant in sorted(variants):
        entry = entries[variant]
        relative = entry.get("usd", f"_procedural/{species}/{variant}.usda")
        path = directory / "assets" / relative
        if "usd" in entry:
            check_usd_resources(path, directory / "assets", {entry["usd"], *entry.get("resources", [])})
            source = Usd.Stage.Open(str(path))
            root_prim = source.GetPrimAtPath(entry["prim"]) if entry.get("prim") else source.GetDefaultPrim()
            if (not root_prim or UsdGeom.GetStageUpAxis(source) != "Z"
                    or not math.isclose(UsdGeom.GetStageMetersPerUnit(source), 1.0)):
                raise ValueError(f"{variant}: USD 需要可引用根 prim、米制和 Z-up")
            if any(p.HasAPI(UsdPhysics.CollisionAPI) or p.HasAPI(UsdPhysics.RigidBodyAPI)
                   for p in source.Traverse()):
                raise ValueError(f"{variant}: 视觉 USD 需移除物理体，碰撞体由注册表生成")
        else:
            path.parent.mkdir(parents=True, exist_ok=True)
            make_procedural(path, species, entry)
        references[variant] = (f"./assets/{relative}",
                               Sdf.Path(entry["prim"]) if entry.get("prim") else Sdf.Path.emptyPath)
    path = directory / "scene.usd"
    stage = stage_at(path, "/World")
    stage.GetRootLayer().customLayerData = {"scene_id": scene["scene_id"]}
    ground(stage, scene, directory)
    lights(stage, assets["lighting"])
    UsdGeom.Scope.Define(stage, "/World/Plants")
    UsdGeom.Scope.Define(stage, "/World/Obstacles")
    for plant in scene["plant_instances"]:
        root = UsdGeom.Xform.Define(stage, f"/World/Plants/{plant['id']}").GetPrim()
        transform(root, plant["position"], plant["yaw_deg"], (plant["scale"],) * 3)
        visual = UsdGeom.Xform.Define(stage, f"{root.GetPath()}/Visual").GetPrim()
        visual.GetReferences().AddReference(*references[plant["variant_id"]])
        visual.SetInstanceable(True)
    agriculture = scene.get("agriculture")
    if agriculture:
        bed_finish = material(stage, assets["material"], "/World/BedSoil")
    posts = "surface" in scene and any(o.get("kind") == "trellis_post" for o in scene["obstacles"])
    if posts:
        UsdGeom.Scope.Define(stage, "/World/VisiblePosts")
        wood = post_finish(stage, scene, directory, material)
    for obstacle in scene["obstacles"]:
        name = f"/World/Obstacles/{obstacle['id']}"
        if obstacle["shape"] == "box":
            ridge = cube(stage, name, obstacle["center"], obstacle["size"], math.degrees(obstacle["yaw"]))
            if obstacle.get("kind") == "greenhouse_wall":
                ridge.MakeInvisible()
            else:
                display_color(ridge, tuple(c * 0.82 for c in assets["material"]["color"]))
        elif obstacle["shape"] == "bed":
            bed_mesh(stage, name, obstacle, bed_finish)
        else:
            shape = UsdGeom.Cylinder.Define(stage, name)
            shape.CreateAxisAttr("Z")
            radius, half = obstacle["radius"], obstacle["height"] / 2
            shape.CreateRadiusAttr(radius)
            shape.CreateHeightAttr(obstacle["height"])
            shape.CreateExtentAttr([(-radius, -radius, -half), (radius, radius, half)])
            transform(shape.GetPrim(), obstacle["center"])
            UsdPhysics.CollisionAPI.Apply(shape.GetPrim())
            if obstacle.get("kind") == "trellis_post":
                if posts:
                    shape.MakeInvisible()
                    render_post(stage, obstacle, wood)
                else:
                    display_color(shape, (.28, .20, .12))
            else:
                shape.MakeInvisible()
    if "environment" in scene:
        visual_objects(stage, scene, references, transform, material)
    if context and scene["surface"]["context_blocks"]:
        context_plants(stage, scene["surface"], references[context["id"]])
    if agriculture:
        structures(stage, agriculture, material)
    stage.GetRootLayer().Save()
    stage = None
    check_usd_resources(path, directory)
