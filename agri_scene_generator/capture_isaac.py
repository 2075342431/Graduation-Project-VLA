"""在 Isaac Sim 批量拍摄固定姿态的 Ranger RGB 和第三人称画面。"""

import argparse
import json
import math
import os
import statistics
import subprocess
import tempfile
import time
from pathlib import Path

from configs import step1_config as optics
from configs import step5_config as ranger

from .config import read_yaml, require_id, require_keys, require_number


def make_stage(output, scene, robot, pose, extra_views=()):
    from pxr import Gf, Usd, UsdGeom

    stage = Usd.Stage.CreateNew(str(output))
    world = UsdGeom.Xform.Define(stage, "/World")
    stage.SetDefaultPrim(world.GetPrim())
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    farm = UsdGeom.Xform.Define(stage, "/World/Farm").GetPrim()
    farm.GetReferences().AddReference(str(scene / "scene.usd"))
    vehicle = UsdGeom.Xform.Define(stage, "/World/RangerMini")
    vehicle.GetPrim().GetReferences().AddReference(str(robot))
    position = Gf.Vec3d(*pose[:3])
    heading = Gf.Rotation(Gf.Vec3d(0, 0, 1), math.degrees(pose[3]))
    vehicle.AddTranslateOp().Set(position)
    vehicle.AddRotateZOp().Set(heading.GetAngle())

    def camera(name, eye, target, up, size, focal, clip):
        cam = UsdGeom.Camera.Define(stage, f"/World/{name}")
        cam.AddTransformOp().Set(Gf.Matrix4d().SetLookAt(eye, target, up).GetInverse())
        cam.CreateFocalLengthAttr(focal)
        cam.CreateHorizontalApertureAttr(optics.CAM_APERTURE)
        vertical_aperture = optics.CAM_APERTURE * size[1] / size[0]
        cam.CreateVerticalApertureAttr(vertical_aperture)
        cam.CreateClippingRangeAttr(Gf.Vec2f(*clip))
        return {"prim": str(cam.GetPath()), "eye_m": list(eye), "look_at_m": list(target),
                "up": list(up), "resolution": list(size), "focal_length_mm": focal,
                "aperture_mm": [optics.CAM_APERTURE, vertical_aperture], "clip_m": list(clip)}

    qx, qy, qz, qw = ranger.CAM_ROT
    ros = Gf.Rotation(Gf.Quatd(qw, qx, qy, qz))
    eye = position + heading.TransformDir(Gf.Vec3d(*ranger.CAM_POS))
    forward = heading.TransformDir(ros.TransformDir(Gf.Vec3d(0, 0, 1)))
    up = heading.TransformDir(ros.TransformDir(Gf.Vec3d(0, -1, 0)))
    onboard = camera("RangerRGB", eye, eye + forward, up,
                     (optics.CAM_WIDTH, optics.CAM_HEIGHT), optics.CAM_FOCAL, optics.CAM_CLIP)
    eye = position + heading.TransformDir(Gf.Vec3d(-4.5, -2.3, 2.9))
    target = position + heading.TransformDir(Gf.Vec3d(4.0, 0.0, 0.7))
    chase = camera("ThirdPerson", eye, target, Gf.Vec3d(0, 0, 1), (1280, 720), 14.0, (0.05, 150.0))
    views = {"ranger_rgb": onboard, "third_person": chase}
    for view in extra_views:
        views[view["name"]] = camera(
            view["name"], Gf.Vec3d(*view["eye"]), Gf.Vec3d(*view["target"]),
            Gf.Vec3d(0, 0, 1), (1280, 720), view["focal_mm"], (0.05, view.get("far_clip_m", 150.0)))
    stage.GetRootLayer().Save()
    return views


def rgb_stats(rgb):
    import numpy as np

    luma = rgb @ np.array([0.2126, 0.7152, 0.0722])
    return {"mean_luma": float(luma.mean()),
            "p01_p50_p99_luma": np.percentile(luma, (1, 50, 99)).tolist(),
            "near_black_fraction": float(np.mean(np.max(rgb, axis=2) <= 4)),
            "near_white_fraction": float(np.mean(np.min(rgb, axis=2) >= 250))}


def gpu_memory():
    try:
        output = subprocess.run(
            ["nvidia-smi", "--query-compute-apps=pid,used_gpu_memory", "--format=csv,noheader,nounits"],
            check=True, capture_output=True, text=True, timeout=5).stdout
        values = [int(memory) for row in output.splitlines() if "," in row
                  for pid, memory in [row.split(",", 1)] if int(pid) == os.getpid()]
        return sum(values) if values else None
    except (OSError, ValueError, subprocess.SubprocessError):
        return None


def capture(app, args, directory, metadata, target):
    import numpy as np
    import omni.replicator.core as rep
    import omni.usd
    from PIL import Image

    if args.pose:
        pose = args.pose
    else:
        x, y, yaw = metadata["navigation"]["spawn"]
        pose = [x, y, 0.34, yaw]
    target.mkdir(parents=True)
    with tempfile.TemporaryDirectory(prefix="agrigen-capture-") as tmp:
        wrapper = Path(tmp) / "capture.usda"
        cameras = make_stage(wrapper, directory, args.ranger_usd, pose, args.views)
        context = omni.usd.get_context()
        start = time.perf_counter()
        if not context.open_stage(str(wrapper)):
            raise RuntimeError(f"Isaac 加载失败 {directory}")
        stage = context.get_stage()
        plants = stage.GetPrimAtPath("/World/Farm/Plants").GetChildren()
        scene_load_ms = 1000 * (time.perf_counter() - start)
        if len(plants) != len(metadata["plant_instances"]):
            raise RuntimeError(f"USD 植株数量与真值不同 {directory}")
        prototypes = {str(plant.GetChild("Visual").GetPrototype().GetPath()) for plant in plants
                      if plant.GetChild("Visual").IsInstance()}
        products = {}
        try:
            for name, cam in cameras.items():
                product = rep.create.render_product(cam["prim"], cam["resolution"])
                annotator = rep.AnnotatorRegistry.get_annotator("rgb")
                annotator.attach(product)
                products[name] = (product, annotator)
            rep.orchestrator.step(rt_subframes=args.warmup, delta_time=0.0, pause_timeline=True)
            timings = []
            for _ in range(5):
                frame = time.perf_counter()
                rep.orchestrator.step(delta_time=0.0, pause_timeline=True)
                timings.append(1000 * (time.perf_counter() - frame))
            for name, (_, annotator) in products.items():
                rgb = np.asarray(annotator.get_data())[..., :3]
                width, height = cameras[name]["resolution"]
                if rgb.shape != (height, width, 3) or rgb.dtype != np.uint8:
                    raise RuntimeError(f"{name}: RGB 格式错误 {rgb.shape} {rgb.dtype}")
                cameras[name]["rgb"] = rgb_stats(rgb)
                Image.fromarray(rgb).save(target / f"{name}.png")
            usage = gpu_memory()
        finally:
            for product, annotator in products.values():
                annotator.detach(product)
                product.destroy()
            context.close_stage()
            app.update()
    report = {"scene_usd": str(directory / "scene.usd"), "scene_id": metadata["scene_id"],
              "base_layout_id": metadata["base_layout_id"], "seed": metadata["seed"],
              "lighting": metadata["lighting_id"], "robot_pose_xyz_yaw": pose, "cameras": cameras,
              "warmup_subframes": args.warmup, "bundle_bytes": sum(
                  p.stat().st_size for p in directory.rglob("*") if p.is_file()),
              "plant_instances": len(plants), "plant_prototypes": len(prototypes),
              "stage_open_ms": scene_load_ms, "capture_step_ms_median": statistics.median(timings),
              "process_gpu_mib_at_capture": usage}
    (target / "capture.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"AgriGen capture {target}", flush=True)


def read_views(path):
    spec = read_yaml(path)
    require_keys(spec, ("views",), ("views",), "拍摄配置")
    if not isinstance(spec["views"], list):
        raise ValueError("views: 需要相机列表")
    names = {"ranger_rgb", "third_person", "RangerRGB", "ThirdPerson", "Farm", "RangerMini"}
    fields = ("name", "eye", "target", "focal_mm")
    for view in spec["views"]:
        require_keys(view, (*fields, "far_clip_m"), fields, "相机")
        name = require_id(view["name"], "相机 ID")
        if name in names:
            raise ValueError(f"相机 ID 重复或已占用 {name}")
        names.add(name)
        for key in ("eye", "target"):
            if not isinstance(view[key], list) or len(view[key]) != 3:
                raise ValueError(f"{name}.{key}: 需要三个坐标")
            for value in view[key]:
                require_number(value, f"{name}.{key}")
        if math.dist(view["eye"][:2], view["target"][:2]) < 1e-6:
            raise ValueError(f"{name}: eye 和 target 需要可确定水平朝向")
        require_number(view["focal_mm"], f"{name}.focal_mm", 8, 150)
        require_number(view.get("far_clip_m", 150), f"{name}.far_clip_m", 1)
    return spec["views"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene", type=Path, action="append", required=True, help="可重复指定场景目录")
    parser.add_argument("--ranger-usd", type=Path, default=Path(ranger.RANGER_USD))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--warmup", type=int, default=24)
    parser.add_argument("--views", type=Path, help="补充整体或细节视角的 YAML")
    parser.add_argument("--pose", type=float, nargs=4, metavar=("X", "Y", "Z", "YAW_RAD"),
                        help="覆盖导航出生点。无导航场景需要显式指定")
    args = parser.parse_args()
    try:
        args.views = read_views(args.views) if args.views else []
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    args.ranger_usd = args.ranger_usd.resolve()
    if not args.ranger_usd.is_file():
        parser.error(f"找不到 Ranger USD {args.ranger_usd}")
    jobs = []
    seen = set()
    for directory in args.scene:
        directory = directory.resolve()
        target = args.out / directory.name
        if target.exists() or target in seen:
            parser.error(f"截图输出重复或已存在 {target}")
        seen.add(target)
        metadata = json.loads((directory / "metadata.json").read_text(encoding="utf-8"))
        if args.pose is None and not metadata.get("navigation"):
            parser.error(f"{directory}: 无导航出生点，请设置 --pose")
        jobs.append((directory, metadata, target))
    if args.warmup < 1 or (args.pose is not None and not all(math.isfinite(v) for v in args.pose)):
        parser.error("请提供有效的预热帧数和机器人位姿")
    from isaacsim import SimulationApp

    app = SimulationApp({"headless": True, "renderer": "RayTracedLighting", "multi_gpu": False})
    try:
        for directory, metadata, target in jobs:
            capture(app, args, directory, metadata, target)
    finally:
        app.close()


if __name__ == "__main__":
    main()
