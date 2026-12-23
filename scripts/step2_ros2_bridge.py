"""阶段 2/5：Isaac Sim -> ROS 2 桥接。

两种机器人/场景（--robot 选择）：
    nova_carter（默认）  Nova Carter + Simple_Warehouse
    ranger               AgileX Ranger Mini 底盘（4 轮，差速模式，转向锁直）+ 果园场景

发布：
    /clock                        rosgraph_msgs/Clock
    /odom                         nav_msgs/Odometry        odom -> base_link
    /tf, /tf_static               tf2_msgs/TFMessage
    /scan                         sensor_msgs/LaserScan     2D 雷达（PhysX raycast）
    /camera/color/image_raw       sensor_msgs/Image         rgb8
    /camera/depth/image_rect_raw  sensor_msgs/Image         32FC1 (m)
    /camera/*/camera_info         sensor_msgs/CameraInfo

订阅：
    /cmd_vel                      geometry_msgs/Twist -> 轮速

服务：
    /reset                        std_srvs/Trigger -> 瞬移回出生点并清零速度（任务重置）

运行（必须先 source Isaac 自带的 ROS 2 环境，见 scripts/step2_run.sh）：
    scripts/step2_run.sh --headless --duration 30
    scripts/step2_run.sh --robot ranger --livestream 2     # 果园 + Ranger Mini
"""

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

from isaaclab.app import AppLauncher

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

import configs.step1_config as C
import configs.step2_config as R
from episode_start import RESET_APPLIED, RESET_REQUEST

parser = argparse.ArgumentParser(description="Stage2/5 ROS2 bridge")
parser.add_argument("--duration", type=float, default=0.0, help="仿真运行秒数，0 表示一直跑")
parser.add_argument("--headless-sparse-camera", action="store_true",
                    help="无串流时以 2 Hz 仿真频率渲染并发布 RGB 与深度")
parser.add_argument("--lidar-3d", action="store_true",
                    help="用 PhysX 模拟多线 3D LiDAR，输出点云及 0° 水平扫描")
parser.add_argument("--autodrive", action="store_true", help="不依赖 ROS 指令，脚本化行驶（冒烟测试）")
parser.add_argument("--robot", choices=["nova_carter", "ranger"], default="nova_carter",
                    help="nova_carter: 仓库 + Nova Carter；ranger: 果园/田间 + Ranger Mini")
parser.add_argument("--layout", default="", help="configs/scenes/*.json（果园/田间参数化场景）")
parser.add_argument("--scene-dir", type=Path, help="AgriGen 导出的场景目录")
parser.add_argument("--ranger-usd", type=Path, help="Ranger Mini USD，可指向本机解包资源")
parser.add_argument("--monitor-layout-contacts", action="store_true",
                    help="为 --layout 果园记录 PhysX 树干接触，仅评测遥测")
parser.add_argument("--lighting", default="", help="光照预设，覆盖 layout.lighting_id")
AppLauncher.add_app_launcher_args(parser)
parser.add_argument("--four-cameras", action="store_true", help="Ranger 前视 RGB-D 加左右后 RGB")
args_cli = parser.parse_args()
if args_cli.four_cameras and args_cli.robot != "ranger":
    parser.error("--four-cameras requires Ranger")
args_cli.enable_cameras = True
if args_cli.headless_sparse_camera and (
    not args_cli.headless or int(os.environ.get("LIVESTREAM", "0")) or args_cli.livestream > 0
):
    parser.error("--headless-sparse-camera 仅用于无串流的 headless 桥接")
if args_cli.scene_dir and (args_cli.layout or args_cli.robot != "ranger"):
    parser.error("--scene-dir 需要 --robot ranger，并与 --layout 互斥")
if args_cli.scene_dir and args_cli.lighting:
    parser.error("AgriGen 光照由场景 USD 定义，请修改 YAML 后重新生成")
if args_cli.ranger_usd and args_cli.robot != "ranger":
    parser.error("--ranger-usd 需要 --robot ranger")

if args_cli.robot == "ranger":
    import configs.step5_config as P
    import configs.scene_orchard as scene_orchard

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import omni.kit.app

omni.kit.app.get_app().get_extension_manager().set_extension_enabled_immediate("isaacsim.ros2.bridge", True)

import carb
import numpy as np
import torch

import isaaclab.sim as sim_utils
import omni.physx
from isaaclab.scene import InteractiveScene
from isaaclab.sim import SimulationContext
from isaaclab.utils import math as lab_math
from isaaclab.utils.math import convert_camera_frame_orientation_convention

from configs.scene import NovaWarehouseSceneCfg

import rclpy
from builtin_interfaces.msg import Time as TimeMsg
from geometry_msgs.msg import Quaternion, TransformStamped, Twist, Vector3
from nav_msgs.msg import Odometry
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy, qos_profile_sensor_data
from rosgraph_msgs.msg import Clock
from sensor_msgs.msg import CameraInfo, Image, LaserScan, PointCloud2, PointField
from std_msgs.msg import Float64MultiArray, Header, String
from std_srvs.srv import Trigger
from tf2_msgs.msg import TFMessage

ROBOT_PRIM_MARK = "/NovaCarter/"


def quat_to_mat(q):
    """(x,y,z,w) -> 3x3 rotation matrix."""
    x, y, z, w = q
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ]
    )


def sim_time_msg(t):
    sec = int(t)
    return TimeMsg(sec=sec, nanosec=int((t - sec) * 1e9))


def header(frame, t):
    h = Header()
    h.stamp = sim_time_msg(t)
    h.frame_id = frame
    return h


def add_layout_colliders(layout, env_ns="/World/envs/env_0"):
    """Add invisible trunk cylinders for generated orchard layouts."""
    if layout.get("family") != "orchard":
        return 0
    import omni.usd
    from pxr import Gf, UsdGeom, UsdPhysics

    stage = omni.usd.get_context().get_stage()
    parent = stage.DefinePrim(f"{env_ns}/Orchard/LayoutTrunkColliders", "Scope")
    for tree in layout["trees"]:
        prim = stage.DefinePrim(f"{parent.GetPath()}/{tree['id']}", "Cylinder")
        cyl = UsdGeom.Cylinder(prim)
        cyl.CreateRadiusAttr(float(tree.get("radius", 0.10)))
        cyl.CreateHeightAttr(2.0)
        cyl.CreateAxisAttr(UsdGeom.Tokens.z)
        UsdGeom.Xformable(prim).AddTranslateOp().Set(
            Gf.Vec3d(tree["trunk_x"], tree["trunk_y"], 0.95))
        UsdGeom.Imageable(prim).CreateVisibilityAttr().Set(UsdGeom.Tokens.invisible)
        UsdPhysics.CollisionAPI.Apply(prim)
    return len(layout["trees"])


def apply_lighting(preset_name, layout):
    """Apply a lighting preset to all dome/sun lights in the composed stage."""
    if not preset_name:
        return
    presets_path = Path(PROJECT_ROOT) / "configs" / "lighting_presets.json"
    presets = json.loads(presets_path.read_text())
    if preset_name not in presets:
        print(f"[bridge] unknown lighting preset {preset_name!r}, keep scene lights", flush=True)
        return
    p = presets[preset_name]
    import omni.usd
    from pxr import Gf, UsdGeom, UsdLux

    stage = omni.usd.get_context().get_stage()
    n_dome = n_sun = 0
    for prim in stage.Traverse():
        if prim.IsA(UsdLux.DomeLight):
            UsdLux.DomeLight(prim).GetIntensityAttr().Set(float(p["dome_intensity"]))
            UsdLux.DomeLight(prim).GetColorAttr().Set(Gf.Vec3f(*p["dome_color"]))
            n_dome += 1
        elif prim.IsA(UsdLux.DistantLight):
            light = UsdLux.DistantLight(prim)
            light.GetIntensityAttr().Set(float(p["sun_intensity"]))
            light.GetColorAttr().Set(Gf.Vec3f(*p["sun_color"]))
            light.GetAngleAttr().Set(float(p["sun_angle_deg"]))
            rot = Gf.Vec3f(90.0 - float(p["sun_elevation_deg"]), 0.0,
                           float(p["sun_azimuth_deg"]))
            attr = prim.GetAttribute("xformOp:rotateXYZ")
            if attr:
                attr.Set(rot)
            else:
                UsdGeom.Xformable(prim).AddRotateXYZOp().Set(rot)
            n_sun += 1
    if n_sun == 0:
        light = UsdLux.DistantLight.Define(stage, "/World/Lights/PresetSun")
        light.GetIntensityAttr().Set(float(p["sun_intensity"]))
        light.GetColorAttr().Set(Gf.Vec3f(*p["sun_color"]))
        light.GetAngleAttr().Set(float(p["sun_angle_deg"]))
        UsdGeom.Xformable(light.GetPrim()).AddRotateXYZOp().Set(
            Gf.Vec3f(90.0 - float(p["sun_elevation_deg"]), 0.0,
                     float(p["sun_azimuth_deg"])))
        n_sun = 1
    print(f"[bridge] lighting {preset_name}: dome={n_dome} sun={n_sun}", flush=True)


def main():
    log = lambda m: print(f"[bridge] {m}", flush=True)  # noqa: E731
    ranger = args_cli.robot == "ranger"

    layout, agri = None, None
    if args_cli.scene_dir:
        scene_dir = Path(PROJECT_ROOT) / args_cli.scene_dir
        agri = json.loads((scene_dir / "metadata.json").read_text())
        if agri.get("schema_version") != 1 or not (scene_dir / "scene.usd").is_file():
            raise SystemExit(f"无效 AgriGen 场景目录: {scene_dir}")
        nav = agri.get("navigation")
        if nav:
            spawn = nav["spawn"]
        else:
            spawn = (agri["terrain"]["length"] / 2, agri["terrain"]["width"] / 2, 0.0)
        # Ranger 轮底约在 base_link 下 0.315 m。给零高程地面留出下落空间，
        # 避免沿用原果园地面高度时初始轮子嵌入地面。
        layout = {"usd": str(scene_dir / "scene.usd"), "spawn": spawn, "spawn_z": 0.34}
        log(f"AgriGen {agri['scene_id']} {agri['base_layout_id']}")
    if args_cli.layout:
        if not ranger:
            raise SystemExit("--layout 只支持 --robot ranger（果园/田间场景）")
        layout_path = Path(args_cli.layout)
        if not layout_path.is_absolute():
            layout_path = Path(PROJECT_ROOT) / layout_path
        layout = json.loads(layout_path.read_text())
        log(f"layout {layout['layout_id']} family={layout['family']} "
            f"split={layout.get('split', '')} seed={layout.get('seed', '')}")

    log("creating SimulationContext")
    # 官方植被 USD 内含 PointInstancer；开启 Fabric 时 PhysX warmup 会报 "Used null prim"。
    sim = SimulationContext(
        sim_utils.SimulationCfg(dt=C.PHYSICS_DT, device="cuda:0",
                                enable_scene_query_support=True, use_fabric=False)
    )
    log(f"creating scene robot={args_cli.robot}")
    if ranger:
        scene_cfg = scene_orchard.OrchardRangerSceneCfg(num_envs=1, env_spacing=0.0)
        if args_cli.ranger_usd:
            robot_path = Path(PROJECT_ROOT) / args_cli.ranger_usd
            if not robot_path.is_file():
                raise SystemExit(f"缺少 Ranger USD: {robot_path}")
            scene_cfg.robot.spawn.usd_path = str(robot_path)
        spawn_pos, spawn_rot = P.SPAWN_POS, P.SPAWN_ROT
        spawn_yaw = 0.0
        if layout is not None:
            usd_path = Path(PROJECT_ROOT) / layout["usd"]
            scene_cfg.orchard.spawn.usd_path = str(usd_path)
            sx, sy, syaw = layout["spawn"][:3]
            spawn_pos = (float(sx), float(sy), float(layout.get("spawn_z", P.SPAWN_POS[2])))
            spawn_yaw = float(syaw)
            spawn_rot = (0.0, 0.0, math.sin(spawn_yaw / 2), math.cos(spawn_yaw / 2))
            scene_cfg.robot.init_state.pos = spawn_pos
            scene_cfg.robot.init_state.rot = spawn_rot
            log(f"layout spawn {spawn_pos} yaw={math.degrees(spawn_yaw):.1f} "
                f"usd={usd_path}")
        if args_cli.four_cameras:
            import ranger_cameras
            ranger_cameras.configure(scene_cfg)
        scene = InteractiveScene(scene_cfg)
        robot_mark = P.ROBOT_PRIM_MARK
        wheel_r, wheel_base = P.WHEEL_RADIUS, P.TRACK
        scan_offset, cam_pos, cam_rot = P.SCAN_OFFSET, P.CAM_POS, P.CAM_ROT
    else:
        scene = InteractiveScene(NovaWarehouseSceneCfg(num_envs=1, env_spacing=0.0))
        spawn_pos, spawn_rot = C.SPAWN_POS, C.SPAWN_ROT
        spawn_yaw = 0.0
        robot_mark = ROBOT_PRIM_MARK
        wheel_r, wheel_base = C.WHEEL_RADIUS, C.WHEEL_BASE
        scan_offset, cam_pos, cam_rot = R.SCAN_OFFSET, C.CAM_POS, C.CAM_ROT
    if args_cli.monitor_layout_contacts and (not args_cli.layout or layout.get("family") != "orchard"):
        raise SystemExit("--monitor-layout-contacts 需要使用 --layout 的果园场景")
    monitor_layout = args_cli.monitor_layout_contacts
    contact_scene_id = agri["scene_id"] if agri else (layout["layout_id"] if monitor_layout else None)
    contact_count = 0
    contact_active = False
    contact_view = None
    reporters = []
    if agri or monitor_layout:
        import omni.usd
        from pxr import PhysxSchema, Usd, UsdPhysics

        stage = omni.usd.get_context().get_stage()
        robot_prim = stage.GetPrimAtPath("/World/envs/env_0/RangerMini")
        reporters = [p for p in Usd.PrimRange(robot_prim) if p.HasAPI(UsdPhysics.RigidBodyAPI)]
        for prim in reporters:
            PhysxSchema.PhysxContactReportAPI.Apply(prim).CreateThresholdAttr(0.0)
        if not reporters:
            raise RuntimeError("Ranger USD 缺少可报告接触的刚体")

    if ranger and not agri:
        if layout is not None:
            log(f"layout colliders added: {add_layout_colliders(layout)}")
        else:
            log(f"trunk colliders added: {P.add_trunk_colliders()}")
    sim.reset()
    obstacles = []
    if agri:
        obstacles = [f"/World/envs/env_0/Orchard/Obstacles/{entry['id']}" for entry in agri["obstacles"]]
    elif monitor_layout:
        obstacles = [f"/World/envs/env_0/Orchard/LayoutTrunkColliders/{tree['id']}" for tree in layout["trees"]]
    if obstacles:
        import omni.physics.tensors as physics_tensors

        sensors = [str(prim.GetPath()) for prim in reporters]
        tensor_sim = physics_tensors.create_simulation_view("torch")
        contact_view = tensor_sim.create_rigid_contact_view(sensors, [obstacles] * len(sensors))
        if (contact_view.sensor_count, contact_view.filter_count) != (len(sensors), len(obstacles)):
            raise RuntimeError("PhysX 接触视图与车体及障碍物不匹配")
        log(f"PhysX contact monitoring on {len(sensors)} rigid bodies × {len(obstacles)} obstacles")
    log("sim reset done")

    lighting = args_cli.lighting or (layout.get("lighting_id") if layout else "")
    apply_lighting(lighting, layout)

    robot = scene["robot"]
    camera = scene["camera"]
    surround = ranger_cameras.Surround(scene, sim.device, cam_pos, cam_rot) if args_cli.four_cameras else None

    # TiledCamera 的世界位姿从 USD prim 读取，但 Ranger 的 articulation 变换只写
    # PhysX/fabric，USD 里的 base_link 停在出生点，导致相机画面不跟车。这里不再
    # 依赖父 prim，而是每帧按机器人位姿直接写渲染位姿。
    cam_off_pos = torch.tensor(cam_pos, device=sim.device, dtype=torch.float32)
    cam_off_quat = convert_camera_frame_orientation_convention(
        torch.tensor([cam_rot], device=sim.device, dtype=torch.float32),
        origin="ros", target="world")[0]

    # 相机姿态低通：车体在 0.4 m/s 下俯仰/横滚抖动会直接进画面。只对朝向做 EMA
    # （位置保持精确，避免采集图像相对里程计产生平移滞后）；/reset 大跳变时吸附。
    # 采集相机时间常数取小（0.08 s，满舵时航向滞后 <2°），串流跟车相机可以更懒。
    CAM_TAU = 0.08
    STREAM_TAU = 0.15
    cam_alpha = 1.0 - math.exp(-float(C.PHYSICS_DT) / CAM_TAU)
    stream_alpha = 1.0 - math.exp(-float(C.PHYSICS_DT) / STREAM_TAU)
    cam_filt = {"p": None, "q": None}

    def follow_camera():
        rp = robot.data.root_pose_w.torch[0]
        cam_p = rp[:3] + lab_math.quat_apply(rp[3:7], cam_off_pos)
        cam_q = lab_math.quat_mul(rp[3:7], cam_off_quat)
        p0, q0 = cam_filt["p"], cam_filt["q"]
        if p0 is None or (cam_p - p0).norm() > 0.5:
            cam_filt["q"] = cam_q
        else:
            qa, qb = q0, cam_q
            if torch.dot(qa, qb) < 0.0:
                qb = -qb
            q = qa + cam_alpha * (qb - qa)
            cam_filt["q"] = q / q.norm()
        cam_filt["p"] = cam_p
        camera.set_world_poses(cam_p.unsqueeze(0),
                               cam_filt["q"].unsqueeze(0), convention="world")

    # ---- 实时流的跟车相机 ----
    # 流编码的是应用窗口视口，默认相机不对着车；启用 livestream 时把视口切到 /World/StreamCam，
    # 主循环里每帧把它放在车后上方看向车。
    stream_cam = None
    stream_filt = {"x": None, "y": 0.0, "z": 0.0, "yaw": 0.0}
    try:
        import omni.kit.viewport.utility as vp_util
        import omni.usd
        from pxr import Gf, UsdGeom

        if omni.kit.app.get_app().get_extension_manager().is_extension_enabled("omni.kit.livestream.app"):
            stage = omni.usd.get_context().get_stage()
            cam = UsdGeom.Camera.Define(stage, "/World/StreamCam")
            cam.GetFocalLengthAttr().Set(14.0)
            cam.GetClippingRangeAttr().Set(Gf.Vec2f(0.05, 500.0))
            xf = UsdGeom.Xformable(cam.GetPrim())
            xf.ClearXformOpOrder()
            tr_op = xf.AddTranslateOp()
            or_op = xf.AddOrientOp()
            vp = vp_util.get_active_viewport()
            if vp is not None:
                vp.camera_path = "/World/StreamCam"
                stream_cam = (tr_op, or_op)
                log("stream follow camera -> /World/StreamCam")
            else:
                log("livestream 已启用但找不到活动视口，流里可能仍是默认相机")
    except Exception as exc:
        log(f"stream follow camera 不可用: {exc}")

    # ---- 渲染同步 ----
    # PhysX 只把 articulation 位姿写进 fabric/物理视图，USD 里的 base_link 停在
    # 出生点；视口渲染和串流都按 USD 走，于是车开走后画面里看不到车。每帧把物理
    # 位姿写回 base_link 的 xform，渲染端就能跟上车（雷达/相机不受影响）。
    usd_state = {"on": False}
    try:
        import omni.usd
        from pxr import Gf as _Gf
        from pxr import UsdGeom as _UsdGeom

        stage_sync = omni.usd.get_context().get_stage()
        base_prim = None
        for cand in ("/World/envs/env_0/RangerMini/Geometry/base_link",
                     "/World/envs/env_0/NovaCarter/chassis_link"):
            prim = stage_sync.GetPrimAtPath(cand)
            if prim.IsValid():
                base_prim = prim
                break
        if base_prim is None:
            for prim in stage_sync.Traverse():
                if prim.GetName() in ("base_link", "chassis_link"):
                    base_prim = prim
                    break
        if base_prim is not None:
            xf = _UsdGeom.Xformable(base_prim)
            ops = xf.GetOrderedXformOps()
            mtx_op = next((o for o in ops
                           if o.GetOpType() == _UsdGeom.XformOp.TypeTransform), None)
            tr_op = next((o for o in ops
                          if o.GetOpType() == _UsdGeom.XformOp.TypeTranslate), None)
            or_op = next((o for o in ops
                          if o.GetOpType() == _UsdGeom.XformOp.TypeOrient), None)
            if mtx_op is None:
                if tr_op is None or or_op is None:
                    xf.ClearXformOpOrder()
                    tr_op = xf.AddTranslateOp(_UsdGeom.XformOp.PrecisionDouble)
                    or_op = xf.AddOrientOp(_UsdGeom.XformOp.PrecisionDouble)
            cache0 = _UsdGeom.XformCache()
            parent_inv = cache0.GetLocalToWorldTransform(base_prim.GetParent()).GetInverse()
            usd_state.update(on=True, prim=base_prim, tr=tr_op, orop=or_op,
                             mtx=mtx_op, parent_inv=parent_inv)
            log(f"usd render sync -> {base_prim.GetPath()} "
                f"({'matrix' if mtx_op is not None else 'tr+orient'})")
    except Exception as exc:
        log(f"usd render sync 不可用: {exc}")

    def sync_robot_usd(pos, quat_xyzw):
        if not usd_state["on"]:
            return
        try:
            x, y, z = (float(v) for v in pos[:3])
            qx, qy, qz, qw = (float(v) for v in quat_xyzw)
            world = _Gf.Matrix4d().SetTransform(
                _Gf.Rotation(_Gf.Quatd(qw, qx, qy, qz)), _Gf.Vec3d(x, y, z))
            local = world * usd_state["parent_inv"]
            if usd_state["mtx"] is not None:
                op = usd_state["mtx"]
                val = (local if op.GetPrecision() == _UsdGeom.XformOp.PrecisionDouble
                       else _Gf.Matrix4f(local))
                op.Set(val)
                return
            t_op, r_op = usd_state["tr"], usd_state["orop"]
            t = local.ExtractTranslation()
            t_op.Set(t if t_op.GetPrecision() == _UsdGeom.XformOp.PrecisionDouble
                     else _Gf.Vec3f(t))
            r = local.ExtractRotationQuat()
            r_op.Set(r if r_op.GetPrecision() == _UsdGeom.XformOp.PrecisionDouble
                     else _Gf.Quatf(r))
        except Exception as exc:
            usd_state["on"] = False
            log(f"usd render sync 关闭: {exc}")

    joint_names = list(robot.joint_names)
    lower = [n.lower() for n in joint_names]
    if ranger:
        # Ranger Mini：4WS，4 个转向关节走位置伺服，4 个轮子按逆解速度滚动
        steer_ids = [i for i, n in enumerate(lower) if n in P.STEERING_JOINTS]
        wheel_ids = {n: i for i, n in enumerate(lower) if n.endswith("_wheel")}
        left_ids = [i for i, n in enumerate(lower) if n in P.LEFT_WHEELS]
        right_ids = [i for i, n in enumerate(lower) if n in P.RIGHT_WHEELS]
    else:
        # 只驱动 joint_wheel_left/right；joint_caster_* 也是 "wheel+left/right"，但那是被动万向轮，
        # 给它的 Z 轴转轴下发速度会让轮架乱转（曾导致转向发散/原地打转）
        left_ids = [i for i, n in enumerate(lower) if n.endswith("wheel_left")]
        right_ids = [i for i, n in enumerate(lower) if n.endswith("wheel_right")]
    log(f"joints={joint_names}")
    log(f"wheel ids left={left_ids} right={right_ids}")

    num_joints = len(joint_names)
    sim_dt = sim.get_physics_dt()
    sim_step = 0

    # ---- 4WS 逆解（Ranger Mini）----
    # 每轮转角 alpha_i = atan2(w*x_i, v - w*y_i)，轮速 = (v - w*y_i, w*x_i)·(cos a, sin a) / r。
    # 转向关节符号相对车身朝向取反（steer_sign=-1）。原地转所需 ±127° 超过转向限位 ±120°，
    # 不可行时沿车身 x 平移 ICR（v' = w*d）取最近可行解 —— 用很小的前向漂移换取原地旋转。
    WHEEL_XY = {"fr": (0.25, -0.19), "fl": (0.25, 0.19), "rl": (-0.25, 0.19), "rr": (-0.23, -0.206)}
    STEER_SIGN = -1.0
    ALPHA_MAX = 2.05
    _cand = np.arange(-8.0, 8.0 + 1e-9, 0.02)
    _wxy = np.array([WHEEL_XY[k] for k in ("fr", "fl", "rl", "rr")])

    def project_twist(v, w):
        # |w| 极小（<0.01 rad/s ≈0.6°/s）按直线处理；否则 d=v/w 会被放大到失控量级
        if abs(w) < 1e-2:
            return v

        def max_ang(d):
            return float(np.max(np.abs(np.arctan2(w * _wxy[:, 0], w * (d - _wxy[:, 1])))))

        d_des = v / w
        if max_ang(d_des) <= ALPHA_MAX:
            return v
        ang = np.arctan2(w * _wxy[:, 0][:, None], w * (_cand[None, :] - _wxy[:, 1][:, None]))
        viol = np.max(np.abs(ang) - ALPHA_MAX, axis=0)
        ok = viol <= 0.0
        if ok.any():
            c = _cand[ok]
            return w * float(c[np.argmin(np.abs(c - d_des))])
        return w * float(_cand[int(np.argmin(viol))])

    def write_cmd_4ws(v, w):
        v = project_twist(v, w)
        jp = robot.data.joint_pos[0].detach().cpu().numpy()
        st = torch.zeros(1, num_joints, device=sim.device)
        wt = torch.zeros(1, num_joints, device=sim.device)
        for sid in steer_ids:
            key = lower[sid].split("_")[0]
            x, y = WHEEL_XY[key]
            vx, vy = v - w * y, w * x
            a = max(-ALPHA_MAX, min(ALPHA_MAX, math.atan2(vy, vx)))
            st[0, sid] = STEER_SIGN * a
            # 轮速按“实际”舵角投影：舵机有滞后，正反切换的过渡期若按目标角算轮速，
            # 车轮会斜向拖地，PhysX 会给出 ±20 rad/s 的尖峰并把整台车弹飞。
            # 舵角未对齐时先停转，让位置伺服把轮子摆到位再滚动。
            a_now = STEER_SIGN * float(jp[sid])
            if abs(a_now - a) > 0.25:
                spd = 0.0
            else:
                spd = (vx * math.cos(a_now) + vy * math.sin(a_now)) / wheel_r
            wt[0, wheel_ids[key + "_wheel"]] = max(-8.0, min(8.0, spd))
        robot.set_joint_position_target_index(target=st)
        robot.set_joint_velocity_target_index(target=wt)

    # ---------------- ROS 2 初始化 ----------------
    rclpy.init()
    node = Node("isaac_nav_bridge")
    qos_default = QoSProfile(depth=10, reliability=ReliabilityPolicy.RELIABLE, history=HistoryPolicy.KEEP_LAST)
    qos_latched = QoSProfile(
        depth=1,
        reliability=ReliabilityPolicy.RELIABLE,
        durability=DurabilityPolicy.TRANSIENT_LOCAL,
        history=HistoryPolicy.KEEP_LAST,
    )
    pub_clock = node.create_publisher(Clock, R.TOPIC_CLOCK, qos_default)
    pub_odom = node.create_publisher(Odometry, R.TOPIC_ODOM, qos_default)
    pub_tf = node.create_publisher(TFMessage, R.TOPIC_TF, qos_default)
    pub_tf_static = node.create_publisher(TFMessage, R.TOPIC_TF_STATIC, qos_latched)
    pub_scan = node.create_publisher(LaserScan, R.TOPIC_SCAN, qos_profile_sensor_data)
    pub_points = (node.create_publisher(PointCloud2, R.TOPIC_LIDAR_POINTS, qos_profile_sensor_data)
                  if args_cli.lidar_3d else None)
    pub_img = node.create_publisher(Image, R.TOPIC_IMG, qos_profile_sensor_data)
    pub_depth = node.create_publisher(Image, R.TOPIC_DEPTH, qos_profile_sensor_data)
    pub_cam_info = node.create_publisher(CameraInfo, R.TOPIC_CAM_INFO, qos_default)
    pub_depth_info = node.create_publisher(CameraInfo, R.TOPIC_DEPTH_INFO, qos_default)
    pub_agri = node.create_publisher(String, "/agri/physics", qos_default) if contact_scene_id else None

    cmd = {"v": 0.0, "w": 0.0, "t": -1e9}

    def on_cmd_vel(msg: Twist):
        cmd["v"] = float(msg.linear.x)
        cmd["w"] = float(msg.angular.z)
        cmd["t"] = sim_step * sim_dt

    node.create_subscription(Twist, R.TOPIC_CMD_VEL, on_cmd_vel, qos_profile_sensor_data)

    reset_req = {"flag": False, "pose": None, "token": None}
    reset_ack = None
    reset_applied_pub = None

    def on_reset(_req, resp):
        reset_req["flag"] = True
        reset_req["pose"] = None
        reset_req["token"] = None
        resp.success = True
        resp.message = f"reset to spawn {spawn_pos[:2]}"
        return resp

    def on_reset_pose(msg: Float64MultiArray):
        vals = list(msg.data)
        if len(vals) < 2:
            return
        yaw = float(vals[2]) if len(vals) >= 3 else 0.0
        reset_req.update(pose=(float(vals[0]), float(vals[1]), yaw), token=None, flag=True)

    if contact_scene_id:
        reset_applied_pub = node.create_publisher(String, RESET_APPLIED, 10)

        def on_episode_reset(message):
            try:
                request = json.loads(message.data)
                token, pose = request["token"], tuple(float(x) for x in request["pose"])
                if not isinstance(token, str) or len(pose) != 3 or not all(map(math.isfinite, pose)):
                    return
            except (KeyError, ValueError, TypeError):
                return
            reset_req.update(pose=pose, token=token, flag=True)

        node.create_subscription(String, RESET_REQUEST, on_episode_reset, 10)

    node.create_service(Trigger, R.SRV_RESET, on_reset)
    node.create_subscription(Float64MultiArray, "/reset_pose", on_reset_pose, 10)

    # 静态 TF：base_link -> laser / camera
    def tf_msg(parent, child, pos, quat, t):
        ts = TransformStamped()
        ts.header.stamp = sim_time_msg(t)
        ts.header.frame_id = parent
        ts.child_frame_id = child
        ts.transform.translation.x = float(pos[0])
        ts.transform.translation.y = float(pos[1])
        ts.transform.translation.z = float(pos[2])
        ts.transform.rotation.x = float(quat[0])
        ts.transform.rotation.y = float(quat[1])
        ts.transform.rotation.z = float(quat[2])
        ts.transform.rotation.w = float(quat[3])
        return ts

    tf_static = TFMessage()
    tf_static.transforms = [
        tf_msg(R.FRAME_BASE, R.FRAME_LASER, scan_offset, (0.0, 0.0, 0.0, 1.0), 0.0),
        tf_msg(R.FRAME_BASE, R.FRAME_CAM, cam_pos, cam_rot, 0.0),
    ]
    if surround:
        surround.attach(node, tf_static, tf_msg, R.FRAME_BASE, Image, CameraInfo,
                        qos_profile_sensor_data, qos_default)
    pub_tf_static.publish(tf_static)

    # 相机内参
    fx = C.CAM_FOCAL / C.CAM_APERTURE * C.CAM_WIDTH
    fy = fx
    cx, cy = C.CAM_WIDTH / 2.0, C.CAM_HEIGHT / 2.0
    K = [fx, 0.0, cx, 0.0, fy, cy, 0.0, 0.0, 1.0]

    def cam_info(frame, t):
        ci = CameraInfo()
        ci.header = header(frame, t)
        ci.width, ci.height = C.CAM_WIDTH, C.CAM_HEIGHT
        ci.distortion_model = "plumb_bob"
        ci.d = [0.0, 0.0, 0.0, 0.0, 0.0]
        ci.k = K
        ci.r = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]
        ci.p = [fx, 0.0, cx, 0.0, 0.0, fy, cy, 0.0, 0.0, 0.0, 1.0, 0.0]
        return ci

    # ---------------- 控制与数据 ----------------
    def write_cmd_skid(v, w):
        wl = (v - w * wheel_base * 0.5) / wheel_r
        wr = (v + w * wheel_base * 0.5) / wheel_r
        target = torch.zeros(1, num_joints, device=sim.device)
        if left_ids:
            target[0, left_ids] = wl
        if right_ids:
            target[0, right_ids] = wr
        robot.set_joint_velocity_target_index(target=target)

    write_cmd = write_cmd_4ws if ranger else write_cmd_skid

    def autodrive_cmd(t):
        if t < 6.0:
            return 0.45, 0.0
        if t < 8.0:
            return 0.25, 0.7
        if t < 10.0:
            return 0.25, -0.7
        return 0.0, 0.0

    qi = omni.physx.get_physx_scene_query_interface()
    beams = R.SCAN_BEAMS
    angles = -math.pi + np.arange(beams) * (2.0 * math.pi / beams)
    horizontal = np.column_stack((np.cos(angles), np.sin(angles), np.zeros(beams)))
    zero_ring = R.LIDAR_3D_ELEVATIONS_DEG.index(0)
    if pub_points is not None:
        oblique_groups, ring_ids = [], []
        azimuth = angles[::R.LIDAR_3D_AZIMUTH_STRIDE]
        for ring, elevation_deg in enumerate(R.LIDAR_3D_ELEVATIONS_DEG):
            if ring == zero_ring:
                continue
            elev = math.radians(elevation_deg)
            oblique_groups.append(np.column_stack((
                np.cos(azimuth) * math.cos(elev), np.sin(azimuth) * math.cos(elev),
                np.full(len(azimuth), math.sin(elev)),
            )))
            ring_ids.extend([ring] * len(azimuth))
        cloud_dirs = np.concatenate((horizontal, *oblique_groups))
        cloud_rings = np.array([zero_ring] * beams + ring_ids, dtype=np.uint16)
        xyz_ring = np.dtype({"names": ["x", "y", "z", "ring"],
                             "formats": ["<f4", "<f4", "<f4", "<u2"],
                             "offsets": [0, 4, 8, 12], "itemsize": 16})
        log(f"3D lidar rings={len(R.LIDAR_3D_ELEVATIONS_DEG)} rays={len(cloud_dirs)} topic={R.TOPIC_LIDAR_POINTS}")

    def cast_ranges(pos, rot, local_dirs):
        origin = carb.Float3(*(pos + rot @ np.asarray(scan_offset)))
        world_dirs = local_dirs @ rot.T
        ranges = np.full(len(local_dirs), np.inf, dtype=np.float32)
        for i, d in enumerate(world_dirs):
            best = [R.SCAN_RANGE]

            def report(h, best=best):
                if robot_mark in h.collision:
                    return True
                best[0] = min(best[0], h.distance)
                return True

            qi.raycast_all(origin, carb.Float3(*d), R.SCAN_RANGE, report)
            ranges[i] = best[0] if best[0] < R.SCAN_RANGE else np.inf
        near = ranges < R.SCAN_MIN_RANGE
        ranges[near] = R.SCAN_MIN_RANGE
        return ranges

    t0 = time.perf_counter()
    last_report = 0.0
    scan = None
    camera_div = round(0.5 / sim_dt) if args_cli.headless_sparse_camera else R.CAM_DIV
    counts = {"odom": 0, "scan": 0, "img": 0}
    v_app, w_app = 0.0, 0.0

    while simulation_app.is_running():
        t_sim = sim_step * sim_dt

        if reset_req["flag"]:
            reset_req["flag"] = False
            target_pose = reset_req["pose"]
            reset_ack, reset_req["token"] = reset_req["token"], None
            if target_pose is None:
                px, py, pz = float(spawn_pos[0]), float(spawn_pos[1]), float(spawn_pos[2])
                quat_xyzw = tuple(float(v) for v in spawn_rot)
            else:
                px, py, yaw = target_pose
                pz = float(spawn_pos[2])
                quat_xyzw = (0.0, 0.0, math.sin(yaw / 2.0), math.cos(yaw / 2.0))
            reset_req["pose"] = None
            root_pose = torch.zeros(1, 7, device=sim.device)
            root_pose[0, 0:3] = torch.tensor((px, py, pz), device=sim.device)
            root_pose[0, 3:7] = torch.tensor(quat_xyzw, device=sim.device)
            robot.write_root_pose_to_sim(root_pose)
            robot.write_root_velocity_to_sim(torch.zeros(1, 6, device=sim.device))
            cmd["v"], cmd["w"], cmd["t"] = 0.0, 0.0, -1e9
            v_app, w_app = 0.0, 0.0
            log(f"reset -> pose ({px:.2f},{py:.2f})")

        if args_cli.autodrive:
            v, w = autodrive_cmd(t_sim)
        elif t_sim - cmd["t"] < R.CMD_TIMEOUT:
            v, w = cmd["v"], cmd["w"]
        else:
            v, w = 0.0, 0.0

        # 车速/舵角指令在桥内再做一次斜坡限制：外部直接发 0（停车、超时）时
        # 若瞬时锁死车轮和舵机，4WS 底盘会被求解器弹飞
        v_app += max(-0.015, min(0.015, v - v_app))
        w_app += max(-0.04, min(0.04, w - w_app))
        if abs(v) < 1e-4 and abs(v_app) < 4e-3:
            v_app = 0.0

        write_cmd(v_app, w_app)
        scene.write_data_to_sim()
        sim.step(render=not args_cli.headless_sparse_camera)
        scene.update(sim_dt)
        if surround:
            surround.follow(robot.data.root_pose_w.torch[0])
        if contact_view is not None:
            forces = contact_view.get_contact_force_matrix(dt=sim_dt)
            touching = bool(forces.abs().amax().item() > 0.01)
            contact_count += int(touching and not contact_active)
            contact_active = touching
        follow_camera()
        sim_step += 1
        t_sim = sim_step * sim_dt
        if reset_ack is not None:
            reset_applied_pub.publish(String(data=json.dumps({
                "token": reset_ack, "scene_id": contact_scene_id, "stamp": t_sim,
            })))
            reset_ack = None

        rclpy.spin_once(node, timeout_sec=0.0)

        pose = robot.data.root_pose_w.torch[0].cpu().numpy()
        pos = pose[:3]
        quat = (float(pose[3]), float(pose[4]), float(pose[5]), float(pose[6]))  # (x,y,z,w)
        lv = robot.data.root_lin_vel_w.torch[0].cpu().numpy()
        av = robot.data.root_ang_vel_w.torch[0].cpu().numpy()
        rot = quat_to_mat(quat)
        sync_robot_usd(pos, quat)
        if usd_state["on"] and sim_step % 500 == 0:
            wp = _UsdGeom.XformCache().GetLocalToWorldTransform(
                usd_state["prim"]).ExtractTranslation()
            print(f"[bridge] usd base_link=({wp[0]:.2f},{wp[1]:.2f}) "
                  f"phys=({pos[0]:.2f},{pos[1]:.2f})", flush=True)

        if stream_cam is not None:
            xs, ys, zs = float(pos[0]), float(pos[1]), float(pos[2])
            yaws = math.atan2(float(rot[1, 0]), float(rot[0, 0]))
            sf = stream_filt
            if sf["x"] is None or math.hypot(xs - sf["x"], ys - sf["y"]) > 0.5:
                sf.update(x=xs, y=ys, z=zs, yaw=yaws)
            else:
                sf["x"] += stream_alpha * (xs - sf["x"])
                sf["y"] += stream_alpha * (ys - sf["y"])
                sf["z"] += stream_alpha * (zs - sf["z"])
                d_yaw = (yaws - sf["yaw"] + math.pi) % (2.0 * math.pi) - math.pi
                sf["yaw"] += stream_alpha * d_yaw
            x, y, z, yaw = sf["x"], sf["y"], sf["z"], sf["yaw"]
            eye = (x - 3.0 * math.cos(yaw), y - 3.0 * math.sin(yaw), z + 1.4)
            aim = (x + 2.0 * math.cos(yaw), y + 2.0 * math.sin(yaw), z + 0.3)
            fwd = Gf.Vec3d(aim[0] - eye[0], aim[1] - eye[1], aim[2] - eye[2]).GetNormalized()
            q = Gf.Rotation(Gf.Vec3d(0.0, 0.0, -1.0), fwd).GetQuat()
            stream_cam[0].Set(Gf.Vec3f(eye[0], eye[1], eye[2]))
            stream_cam[1].Set(Gf.Quatf(q))

        # /clock 每个物理步
        clk = Clock()
        clk.clock = sim_time_msg(t_sim)
        pub_clock.publish(clk)

        if sim_step % R.ODOM_DIV == 0:
            vb = rot.T @ lv
            odom = Odometry()
            odom.header = header(R.FRAME_ODOM, t_sim)
            odom.child_frame_id = R.FRAME_BASE
            odom.pose.pose.position.x = float(pos[0])
            odom.pose.pose.position.y = float(pos[1])
            odom.pose.pose.position.z = float(pos[2])
            odom.pose.pose.orientation = Quaternion(x=quat[0], y=quat[1], z=quat[2], w=quat[3])
            odom.twist.twist.linear = Vector3(x=float(vb[0]), y=float(vb[1]), z=0.0)
            odom.twist.twist.angular = Vector3(x=0.0, y=0.0, z=float(av[2]))
            pub_odom.publish(odom)
            if pub_agri is not None:
                pub_agri.publish(String(data=json.dumps({
                    "scene_id": contact_scene_id, "stamp": t_sim, "obstacle_contacts": contact_count,
                })))
            counts["odom"] += 1

            tfm = TFMessage()
            tfm.transforms = [tf_msg(R.FRAME_ODOM, R.FRAME_BASE, pos, tuple(quat), t_sim)]
            pub_tf.publish(tfm)

        scan_due = sim_step % R.SCAN_DIV == 0
        cloud_due = pub_points is not None and sim_step % R.LIDAR_3D_DIV == 0
        if cloud_due:
            volume_ranges = cast_ranges(pos, rot, cloud_dirs)
            scan = volume_ranges[:beams]
            valid = np.isfinite(volume_ranges)
            xyz = cloud_dirs[valid] * volume_ranges[valid, None]
            points = np.zeros(len(xyz), dtype=xyz_ring)
            points["x"], points["y"], points["z"] = xyz.T
            points["ring"] = cloud_rings[valid]
            cloud = PointCloud2()
            cloud.header = header(R.FRAME_LASER, t_sim)
            cloud.height, cloud.width = 1, len(points)
            cloud.fields = [
                PointField(name=name, offset=offset, datatype=datatype, count=1)
                for name, offset, datatype in (
                    ("x", 0, PointField.FLOAT32), ("y", 4, PointField.FLOAT32),
                    ("z", 8, PointField.FLOAT32), ("ring", 12, PointField.UINT16),
                )
            ]
            cloud.is_bigendian = False
            cloud.point_step = xyz_ring.itemsize
            cloud.row_step = len(points) * cloud.point_step
            cloud.data = points.tobytes()
            cloud.is_dense = True
            pub_points.publish(cloud)
        elif scan_due:
            scan = cast_ranges(pos, rot, horizontal)

        if scan_due:
            ls = LaserScan()
            ls.header = header(R.FRAME_LASER, t_sim)
            ls.angle_min = -math.pi
            ls.angle_max = -math.pi + (beams - 1) * (2.0 * math.pi / beams)
            ls.angle_increment = 2.0 * math.pi / beams
            ls.time_increment = 0.0
            ls.scan_time = R.SCAN_DIV * sim_dt
            ls.range_min = R.SCAN_MIN_RANGE
            ls.range_max = R.SCAN_RANGE
            ls.ranges = scan.tolist()
            pub_scan.publish(ls)
            counts["scan"] += 1

        camera_due = sim_step % camera_div == 0
        if args_cli.headless_sparse_camera and camera_due:
            sim.render()
        out = camera.data.output if camera_due or not args_cli.headless_sparse_camera else None
        if camera_due and out is not None and "rgb" in out:
            t_now = sim_step * sim_dt
            rgb = out["rgb"].torch[0, :, :, :3].cpu().numpy()
            depth = out["distance_to_image_plane"].torch[0, :, :, 0].cpu().numpy()

            im = Image()
            im.header = header(R.FRAME_CAM, t_now)
            im.height, im.width = C.CAM_HEIGHT, C.CAM_WIDTH
            im.encoding = "rgb8"
            im.is_bigendian = 0
            im.step = C.CAM_WIDTH * 3
            im.data = np.ascontiguousarray(rgb).tobytes()
            pub_img.publish(im)

            dm = Image()
            dm.header = header(R.FRAME_CAM, t_now)
            dm.height, dm.width = C.CAM_HEIGHT, C.CAM_WIDTH
            dm.encoding = "32FC1"
            dm.is_bigendian = 0
            dm.step = C.CAM_WIDTH * 4
            dm.data = depth.astype(np.float32).tobytes()
            pub_depth.publish(dm)

            pub_cam_info.publish(cam_info(R.FRAME_CAM, t_now))
            pub_depth_info.publish(cam_info(R.FRAME_CAM, t_now))
            if surround:
                surround.publish(t_now, Image, cam_info)
            counts["img"] += 1

        if t_sim - last_report >= 1.0:
            yaw = math.atan2(2 * (quat[3] * quat[2] + quat[0] * quat[1]),
                             1 - 2 * (quat[1] ** 2 + quat[2] ** 2))
            smin = float(np.min(scan)) if scan is not None else -1.0
            jv = robot.data.joint_vel.torch[0].cpu().numpy()
            jp = robot.data.joint_pos.torch[0].cpu().numpy()
            wheel_txt = (
                f" wvel=({jv[left_ids].mean():.2f},{jv[right_ids].mean():.2f})"
                if left_ids and right_ids
                else ""
            )
            steer_txt = f" steer={np.degrees(np.max(np.abs(jp[steer_ids]))):.0f}deg" if ranger else ""
            print(
                f"[{t_sim:6.2f}s] pos=({pos[0]:.2f},{pos[1]:.2f}) yaw={math.degrees(yaw):6.1f} "
                f"cmd=({v:.2f},{w:.2f}) odom={counts['odom']} scan={counts['scan']} img={counts['img']} "
                f"scan_min={smin:.2f}{wheel_txt}{steer_txt}",
                flush=True,
            )
            last_report = t_sim

        if args_cli.duration > 0 and t_sim >= args_cli.duration:
            break
        sleep = sim_dt - (time.perf_counter() - t0 - t_sim)
        if sleep > 0:
            time.sleep(sleep)

    node.destroy_node()
    rclpy.shutdown()
    sim.stop()
    simulation_app.close()
    print(f"[bridge] done steps={sim_step}", flush=True)


if __name__ == "__main__":
    main()
