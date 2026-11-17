"""阶段 5：果园场景 + AgileX Ranger Mini 底盘。

场景来源：/workspace/orchard_package_20261028_101939.zip（用户提供），已解压到 assets/orchard/。
assets/orchard/orchard_nav.usda 是包装层：引用原始场景，但禁用自带的 Ranger Mini/机械臂/
ActionGraph/采摘物理，避免与桥接自己的 /odom、/camera 发布重复。机器人由 scene_orchard.py 重新 spawn。
"""

import os

_ORCHARD_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "assets", "orchard",
)

ORCHARD_USD = os.path.join(_ORCHARD_DIR, "orchard_nav.usda")
RANGER_USD = os.path.join(
    _ORCHARD_DIR, "orchard_package_20261028_101939",
    "robot_assets", "ranger_mini_mobile", "ranger_mini", "ranger_mini.usda",
)

# 树排在 y=1.78、x=3.03/5.53/8.03（间距 2.5 m）。出生在树排外侧空地，朝 +X 沿树排走。
SPAWN_POS = (0.5, 0.5, 0.31)          # base_link 高度，轮底刚好贴地（取自原场景摆放）
SPAWN_ROT = (0.0, 0.0, 0.0, 1.0)      # 朝 +X

# 底盘几何（取自 ranger_mini.usda 的 collision cylinder 和 link 位置）
WHEEL_RADIUS = 0.09                    # cylinder radius，直径 0.18 m
TRACK = 0.39                           # 左右轮距（front y=±0.19，rear +0.19/-0.206）
WHEELBASE = 0.50                       # 前后轴距（x=±0.25）

# 关节名（IsaacLab 里按 prim 名匹配）
LEFT_WHEELS = ("fl_wheel", "rl_wheel")
RIGHT_WHEELS = ("fr_wheel", "rr_wheel")
STEERING_JOINTS = ("fr_steering_joint", "fl_steering_joint", "rl_steering_joint", "rr_steering_joint")

# 自车过滤标记（雷达 raycast 用）
ROBOT_PRIM_MARK = "/RangerMini/"

# 传感器安装（base_link 系；base_link 离地 0.31 m）
SCAN_OFFSET = (0.0, 0.0, 0.35)
CAM_POS = (0.30, 0.0, 0.25)
CAM_ROT = (0.5, -0.5, 0.5, -0.5)       # 朝前的标准 ROS 四元数 (x,y,z,w)

# 树干位置（世界系，Asset 自带平移 (-0.0996,+0.3306)；原始树只有 z≥1.0 m 的树枝胶囊碰撞体）
TRUNK_POSITIONS = ((2.9311, 2.1142), (5.4311, 2.1142), (7.9311, 2.1142))
TRUNK_RADIUS = 0.10
TRUNK_HEIGHT = 2.0


def add_trunk_colliders(env_ns="/World/envs/env_0"):
    """补树干静态碰撞体（视觉不可见）：让 2D 雷达能扫到树，也防止车穿过树干。"""
    import omni.usd
    from pxr import Gf, UsdGeom, UsdPhysics

    stage = omni.usd.get_context().get_stage()
    parent = stage.DefinePrim(f"{env_ns}/Orchard/TrunkColliders", "Scope")
    for i, (x, y) in enumerate(TRUNK_POSITIONS):
        prim = stage.DefinePrim(f"{parent.GetPath()}/trunk_{i}", "Cylinder")
        cyl = UsdGeom.Cylinder(prim)
        cyl.CreateRadiusAttr(TRUNK_RADIUS)
        cyl.CreateHeightAttr(TRUNK_HEIGHT)
        cyl.CreateAxisAttr(UsdGeom.Tokens.z)
        UsdGeom.Xformable(prim).AddTranslateOp().Set(Gf.Vec3d(x, y, TRUNK_HEIGHT / 2 - 0.05))
        UsdGeom.Imageable(prim).CreateVisibilityAttr().Set(UsdGeom.Tokens.invisible)
        UsdPhysics.CollisionAPI.Apply(prim)
    return len(TRUNK_POSITIONS)
