"""渲染布局 QA 图（不需要机器人，也不发布 ROS 话题）。

示例：
    scripts/render_layout.sh --layout configs/scenes/field_s000.json --out data/qa/field_s000
    scripts/render_layout.sh --layout configs/scenes/orchard_s000.json --out data/qa/orchard_s000
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys

from isaaclab.app import AppLauncher

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

parser = argparse.ArgumentParser(description="Render a generated layout for visual QA")
parser.add_argument("--layout", required=True, help="configs/scenes/*.json")
parser.add_argument("--out", default="", help="输出目录，默认 data/qa/<layout_id>")
parser.add_argument("--width", type=int, default=1280)
parser.add_argument("--height", type=int, default=720)
parser.add_argument("--steps", type=int, default=24, help="渲染预热步数")
parser.add_argument("--robot_view", action="store_true", default=True)
parser.add_argument("--no_robot_view", dest="robot_view", action="store_false")
parser.add_argument("--beauty_view", action="store_true", default=True)
parser.add_argument("--no_beauty_view", dest="beauty_view", action="store_false")
parser.add_argument("--no_fabric", action="store_true", help="关闭 Fabric，规避点实例体在 PhysX warmup 阶段的崩溃")
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()
args_cli.enable_cameras = True

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import carb
import cv2
import numpy as np

carb.settings.get_settings().set("/persistent/app/usd/muteUsdDiagnostics", False)

import isaaclab.sim as sim_utils
from isaaclab.scene import InteractiveScene
from isaaclab.sensors.camera import CameraCfg
from isaaclab.sim import SimulationContext
from isaaclab.utils.configclass import configclass

import configs.step1_config as C
import configs.step5_config as P
from configs.scene_orchard import OrchardRangerSceneCfg


def log(msg: str) -> None:
    print(f"[render] {msg}", flush=True)


def apply_lighting(preset_name: str) -> None:
    if not preset_name:
        return
    presets = json.loads(open(os.path.join(ROOT, "configs", "lighting_presets.json")).read())
    p = presets.get(preset_name)
    if not p:
        log(f"unknown lighting preset {preset_name!r}")
        return
    import omni.usd
    from pxr import Gf, UsdLux

    stage = omni.usd.get_context().get_stage()
    for prim in stage.Traverse():
        if prim.IsA(UsdLux.DomeLight):
            light = UsdLux.DomeLight(prim)
            light.GetIntensityAttr().Set(float(p["dome_intensity"]))
            light.GetColorAttr().Set(Gf.Vec3f(*p["dome_color"]))
        elif prim.IsA(UsdLux.DistantLight):
            light = UsdLux.DistantLight(prim)
            light.GetIntensityAttr().Set(float(p["sun_intensity"]))
            light.GetColorAttr().Set(Gf.Vec3f(*p["sun_color"]))
            light.GetAngleAttr().Set(float(p["sun_angle_deg"]))
            attr = prim.GetAttribute("xformOp:rotateXYZ")
            if attr:
                attr.Set(Gf.Vec3f(90.0 - float(p["sun_elevation_deg"]), 0.0,
                                  float(p["sun_azimuth_deg"])))


def main() -> int:
    layout_path = args_cli.layout
    if not os.path.isabs(layout_path):
        layout_path = os.path.join(ROOT, layout_path)
    layout = json.loads(open(layout_path).read())
    usd_path = os.path.join(ROOT, layout["usd"])
    if not os.path.exists(usd_path):
        log(f"USD 不存在: {usd_path}（先跑 scripts/build_layout.py）")
        return 1
    out_dir = args_cli.out or os.path.join(ROOT, "data", "qa", layout["layout_id"])
    os.makedirs(out_dir, exist_ok=True)

    sx, sy = float(layout["spawn"][0]), float(layout["spawn"][1])
    syaw = float(layout["spawn"][2]) if len(layout["spawn"]) > 2 else 0.0
    sz = float(layout.get("spawn_z", P.SPAWN_POS[2]))
    # 俯视全景：从场地一角斜看整片作物/果树，避免相机被树冠或高秆作物挡住。
    b = layout["bounds"]
    span = max(float(b["xmax"]) - float(b["xmin"]),
               float(b["ymax"]) - float(b["ymin"]))
    bx = 0.5 * (float(b["xmin"]) + float(b["xmax"]))
    by = 0.5 * (float(b["ymin"]) + float(b["ymax"]))
    beauty_eye = (float(b["xmin"]) - 0.28 * span,
                  float(b["ymin"]) - 0.35 * span,
                  0.42 * span)
    beauty_target = (bx + 0.10 * span, by, 0.5)

    @configclass
    class RenderCfg(OrchardRangerSceneCfg):
        cam_beauty: CameraCfg = CameraCfg(
            prim_path="{ENV_REGEX_NS}/CamBeauty",
            update_period=0.0,
            width=args_cli.width,
            height=args_cli.height,
            data_types=["rgb", "distance_to_image_plane"],
            depth_clipping_behavior="max",
            spawn=sim_utils.PinholeCameraCfg(
                focal_length=14.0,
                focus_distance=400.0,
                horizontal_aperture=C.CAM_APERTURE,
                clipping_range=(0.05, 600.0),
            ),
            offset=CameraCfg.OffsetCfg(pos=(0.0, 0.0, 0.0), rot=(0.0, 0.0, 0.0, 1.0),
                                       convention="world"),
        )

    log(f"layout={layout['layout_id']} usd={layout['usd']} spawn=({sx:.2f},{sy:.2f},{syaw:.2f})")
    scene_cfg = RenderCfg(num_envs=1, env_spacing=0.0)
    scene_cfg.orchard.spawn.usd_path = usd_path
    scene_cfg.robot.init_state.pos = (sx, sy, sz)
    scene_cfg.robot.init_state.rot = (0.0, 0.0, math.sin(syaw / 2.0), math.cos(syaw / 2.0))
    scene_cfg.camera.width = args_cli.width
    scene_cfg.camera.height = args_cli.height
    sim = SimulationContext(sim_utils.SimulationCfg(
        dt=1.0 / 60.0, device="cuda:0", use_fabric=not args_cli.no_fabric))

    scene = InteractiveScene(scene_cfg)
    sim.reset()
    apply_lighting(layout.get("lighting", ""))
    # 用相机自带的 look-at 接口设置朝向，避免手写四元数导致画面滚转。
    scene["cam_beauty"].set_world_poses_from_view(
        np.asarray([beauty_eye], dtype=np.float32),
        np.asarray([beauty_target], dtype=np.float32), env_ids=[0])
    for _ in range(max(1, args_cli.steps)):
        sim.step(render=True)
        scene.update(sim.get_physics_dt())

    def save_cam(name: str, cam) -> None:
        out = cam.data.output
        if out is None or "rgb" not in out:
            log(f"{name}: no rgb output")
            return
        rgb = out["rgb"].torch[0].cpu().numpy()
        cv2.imwrite(os.path.join(out_dir, f"{name}.png"),
                    cv2.cvtColor(rgb[:, :, :3], cv2.COLOR_RGB2BGR))
        if "distance_to_image_plane" in out:
            depth = out["distance_to_image_plane"].torch[0, :, :, 0].cpu().numpy()
            d_vis = np.clip(depth, 0.0, 40.0) / 40.0
            d_vis = (255 * (1.0 - d_vis)).astype(np.uint8)
            cv2.imwrite(os.path.join(out_dir, f"{name}_depth.png"),
                        cv2.applyColorMap(d_vis, cv2.COLORMAP_TURBO))
        log(f"{name} -> {os.path.join(out_dir, name + '.png')}")

    if args_cli.robot_view:
        save_cam("robot", scene["camera"])
    if args_cli.beauty_view:
        save_cam("beauty", scene["cam_beauty"])
    sim.stop()
    simulation_app.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
