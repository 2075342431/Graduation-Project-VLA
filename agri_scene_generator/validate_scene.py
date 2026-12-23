"""检查已导出场景、资源闭包和跨产物一致性。"""

import argparse
import hashlib
import json
import math
from pathlib import Path

import yaml

from .config import read_yaml, resolve_config
from .exporters.navigation import rasterize, task_document
from .generators.layout import build_scene
from .registry import safe_asset
from .validation import inspect_scene


def check_stage(scene, path):
    from pxr import Gf, Usd, UsdGeom, UsdPhysics

    from .exporters.usd import check_usd_resources
    from .exporters.facilities import bed_mesh_data

    check_usd_resources(path, path.parent)
    stage = Usd.Stage.Open(str(path))
    if (stage.GetRootLayer().customLayerData.get("scene_id") != scene["scene_id"]
            or not stage.GetDefaultPrim() or str(stage.GetDefaultPrim().GetPath()) != "/World"
            or UsdGeom.GetStageUpAxis(stage) != "Z" or UsdGeom.GetStageMetersPerUnit(stage) != 1.0):
        raise ValueError("scene.usd: 场景 ID、默认 prim 或米制 Z-up 坐标不一致")

    def check_ops(prim, xyz, angle, scale):
        for op, expected in (("translate", xyz), ("rotateZ", [angle]), ("scale", scale)):
            value = prim.GetAttribute(f"xformOp:{op}").Get()
            actual = [value] if isinstance(value, (int, float)) else list(value) if value is not None else []
            if len(actual) != len(expected) or any(not math.isclose(a, b, rel_tol=1e-6, abs_tol=1e-6)
                                                  for a, b in zip(actual, expected)):
                raise ValueError(f"{prim.GetPath()}: USD {op} 与真值不一致")

    for scope, objects in (("Plants", scene["plant_instances"]), ("Obstacles", scene["obstacles"])):
        prims = {p.GetName(): p for p in stage.GetPrimAtPath(f"/World/{scope}").GetChildren()}
        if set(prims) != {entry["id"] for entry in objects}:
            raise ValueError(f"scene.usd: {scope} ID 与真值不一致")
        for entry in objects:
            prim = prims[entry["id"]]
            if scope == "Plants":
                check_ops(prim, entry["position"], entry["yaw_deg"], [entry["scale"]] * 3)
                asset = scene["assets"]["plants"][entry["variant_id"]]
                expected = asset.get("usd", f"_procedural/{entry['crop_type']}/{entry['variant_id']}.usda")
                visual = prim.GetChild("Visual")
                reference_list = visual.GetMetadata("references") if visual else None
                references = reference_list.GetAddedOrExplicitItems() if reference_list else []
                if (not visual or not visual.IsInstance() or len(references) != 1
                        or references[0].assetPath != f"./assets/{expected}"
                        or str(references[0].primPath) != asset.get("prim", "")):
                    raise ValueError(f"{entry['id']}: USD 实例资产与真值不一致")
            else:
                if not prim.HasAPI(UsdPhysics.CollisionAPI) or not (
                        UsdPhysics.CollisionAPI(prim).GetCollisionEnabledAttr().Get()):
                    raise ValueError(f"{entry['id']}: USD 缺少碰撞体")
                if entry["shape"] == "bed":
                    bed = UsdGeom.Mesh(prim)
                    expected, faces = bed_mesh_data(entry)
                    if (not bed or not prim.HasAPI(UsdPhysics.MeshCollisionAPI)
                            or UsdPhysics.MeshCollisionAPI(prim).GetApproximationAttr().Get() != "none"
                            or len(bed.GetPointsAttr().Get()) != len(expected)
                            or any(math.dist(a, b) > 1e-5 for a, b in zip(bed.GetPointsAttr().Get(), expected))
                            or list(bed.GetFaceVertexCountsAttr().Get()) != [len(face) for face in faces]
                            or list(bed.GetFaceVertexIndicesAttr().Get()) != [i for face in faces for i in face]):
                        raise ValueError(f"{entry['id']}: USD 种植床坡面或碰撞与真值不一致")
                elif entry["shape"] == "box":
                    check_ops(prim, entry["center"], math.degrees(entry["yaw"]), entry["size"])
                    if not prim.IsA(UsdGeom.Cube) or UsdGeom.Cube(prim).GetSizeAttr().Get() != 1:
                        raise ValueError(f"{entry['id']}: USD 种植垄尺寸不一致")
                else:
                    check_ops(prim, entry["center"], 0, [1, 1, 1])
                    cylinder = UsdGeom.Cylinder(prim)
                    if (not cylinder or cylinder.GetAxisAttr().Get() != "Z"
                            or not math.isclose(cylinder.GetRadiusAttr().Get(), entry["radius"])
                            or not math.isclose(cylinder.GetHeightAttr().Get(), entry["height"])):
                        raise ValueError(f"{entry['id']}: USD 圆柱尺寸不一致")
    ground = stage.GetPrimAtPath("/World/GroundCollision")
    if (not ground or not ground.IsA(UsdGeom.Mesh) or not ground.HasAPI(UsdPhysics.CollisionAPI)
            or not ground.HasAPI(UsdPhysics.MeshCollisionAPI)
            or not UsdPhysics.CollisionAPI(ground).GetCollisionEnabledAttr().Get()
            or UsdPhysics.MeshCollisionAPI(ground).GetApproximationAttr().Get() != "none"):
        raise ValueError("scene.usd: 缺少地面碰撞")
    length, width = (scene["terrain"][key] for key in ("length", "width"))
    mesh = UsdGeom.Mesh(ground)
    expected = [(0, 0, 0), (length, 0, 0), (length, width, 0), (0, width, 0)]
    actual = list(mesh.GetPointsAttr().Get())
    if (len(actual) != 4 or any(not math.isclose(x, y, rel_tol=1e-6, abs_tol=1e-6)
                                for a, b in zip(actual, expected) for x, y in zip(a, b))
            or list(mesh.GetFaceVertexIndicesAttr().Get()) != [0, 1, 2, 0, 2, 3]):
        raise ValueError("scene.usd: 地面碰撞范围与真值不一致")
    if "environment" in scene:
        environment = scene["environment"]
        scope = stage.GetPrimAtPath("/World/AgriculturalStructures")
        if not scope or {p.GetName() for p in scope.GetChildren()} != {
                line["id"] for line in environment["structures"]}:
            raise ValueError("scene.usd: 农业设施 ID 与真值不一致")
        cache = UsdGeom.XformCache()
        for line in environment["structures"]:
            prim = scope.GetChild(line["id"])
            cyl = UsdGeom.Cylinder(prim)
            if not cyl or not math.isclose(cyl.GetRadiusAttr().Get(), line["radius"]):
                raise ValueError(f"{line['id']}: 棚架拉线或滴灌线尺寸与真值不一致")
            half = cyl.GetHeightAttr().Get() / 2
            tf = cache.GetLocalToWorldTransform(prim)
            actual = [tf.Transform(Gf.Vec3d(0, 0, z)) for z in (-half, half)]
            if any(math.dist(a, b) > 1e-6 for a, b in zip(actual, line["points"])):
                raise ValueError(f"{line['id']}: 棚架拉线或滴灌线端点与真值不一致")
        texture = stage.GetPrimAtPath("/World/Soil/diffuse")
        asset = texture.GetAttribute("inputs:file").Get() if texture else None
        expected_texture = "./assets/surface_core_diffuse.jpg" if "surface" in scene else "./assets/orchard_surface.png"
        if not asset or asset.path != expected_texture:
            raise ValueError("scene.usd: 果园地表材质缺失")
    if "surface" in scene:
        for kind, extension in (("diffuse", "jpg"), ("roughness", "jpg"), ("normal", "png")):
            shader = stage.GetPrimAtPath(f"/World/Soil/{kind}")
            texture = shader.GetAttribute("inputs:file").Get() if shader else None
            if not texture or texture.path != f"./assets/surface_core_{kind}.{extension}":
                raise ValueError(f"scene.usd: 地表 PBR 缺少 {kind} 贴图")
        blocks = scene["surface"]["context_blocks"]
        if blocks:
            instancer = UsdGeom.PointInstancer.Get(stage, "/World/VisualContext/Crops")
            expected = [p for block in blocks for p in block["instances_xy_yaw_scale"]]
            positions = instancer.GetPositionsAttr().Get() if instancer else []
            if len(positions) != len(expected) or any(
                    math.dist(p, (*q[:2], 0)) > 1e-5 for p, q in zip(positions, expected)):
                raise ValueError("scene.usd: 外围作物实例位置与地块真值不一致")
    if agriculture := scene.get("agriculture"):
        scope = stage.GetPrimAtPath("/World/FarmStructures")
        cylinders = {p.GetName(): p for p in scope.GetChildren() if p.IsA(UsdGeom.Cylinder)}
        if set(cylinders) != {line["id"] for line in agriculture["structures"]}:
            raise ValueError("scene.usd: 农业设施 ID 与真值不一致")
        cache = UsdGeom.XformCache()
        for line in agriculture["structures"]:
            prim = cylinders[line["id"]]
            cyl = UsdGeom.Cylinder(prim)
            half = cyl.GetHeightAttr().Get() / 2
            tf = cache.GetLocalToWorldTransform(prim)
            points = [tf.Transform(Gf.Vec3d(0, 0, z)) for z in (-half, half)]
            if (not math.isclose(cyl.GetRadiusAttr().Get(), line["radius"])
                    or any(math.dist(a, b) > 1e-6 for a, b in zip(points, line["points"]))):
                raise ValueError(f"{line['id']}: 农业设施尺寸或位置与真值不一致")
        if panels := agriculture.get("panels"):
            mesh = UsdGeom.Mesh.Get(stage, "/World/FarmStructures/FilmPanels")
            expected = [p for panel in panels for p in panel["points"]]
            if (not mesh or len(mesh.GetPointsAttr().Get()) != len(expected)
                    or any(math.dist(a, b) > 1e-5 for a, b in zip(mesh.GetPointsAttr().Get(), expected))):
                raise ValueError("scene.usd: 温室板材与真值不一致")


def validate(directory):
    config = resolve_config(user=read_yaml(directory / "config.yaml"))
    scene = json.loads((directory / "metadata.json").read_text(encoding="utf-8"))
    expected = build_scene(config, scene["assets"])
    issues = inspect_scene(expected)
    expected["issues"] = issues
    if json.loads(json.dumps(expected)) != scene:
        raise ValueError("metadata.json: 布局或任务与实际配置不一致")
    for issue in issues:
        print(f"{issue['severity']}: {issue['message']}")
    if any(issue["severity"] == "error" for issue in issues):
        raise ValueError("场景存在几何冲突")
    for relative, digest in scene["assets"]["files"].items():
        path = safe_asset(directory / "assets", relative)
        if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError(f"资产内容已变化: {relative}")
    with (directory / "preview.png").open("rb") as preview:
        if preview.read(8) != b"\x89PNG\r\n\x1a\n":
            raise ValueError("preview.png: PNG 文件无效")
    for name in ("map.yaml", "map.pgm", "tasks.json"):
        if (directory / name).is_file() != ("navigation" in scene):
            raise ValueError(f"{name}: 文件与导航配置不一致")
    if "navigation" in scene:
        pgm, settings = rasterize(scene)
        if pgm != (directory / "map.pgm").read_bytes() or settings != read_yaml(directory / "map.yaml"):
            raise ValueError("导航地图与障碍真值不一致")
        tasks = json.loads((directory / "tasks.json").read_text(encoding="utf-8"))
        if json.loads(json.dumps(task_document(scene))) != tasks:
            raise ValueError("tasks.json: 任务与场景真值不一致")
    check_stage(scene, directory / "scene.usd")
    return scene


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        scene = validate(args.scene.resolve())
    except (ImportError, OSError, ValueError, KeyError, TypeError, RuntimeError, yaml.YAMLError) as exc:
        parser.exit(1, f"场景校验失败: {exc}\n")
    print(f"场景校验通过 {scene['scene_id']}，{len(scene['plant_instances'])} 株")


if __name__ == "__main__":
    main()
