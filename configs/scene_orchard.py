"""阶段 5：果园场景 + Ranger Mini（step2 桥接用）。"""

import isaaclab.sim as sim_utils
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets import ArticulationCfg, AssetBaseCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sensors.camera import CameraCfg
from isaaclab.utils.configclass import configclass

import configs.step1_config as C
import configs.step5_config as P


@configclass
class OrchardRangerSceneCfg(InteractiveSceneCfg):
    orchard: AssetBaseCfg = AssetBaseCfg(
        prim_path="{ENV_REGEX_NS}/Orchard",
        spawn=sim_utils.UsdFileCfg(usd_path=P.ORCHARD_USD),
    )

    # 注意：不要给 articulation_props，USD 里 ArticulationRootAPI 在 Geometry/base_link 上，
    # IsaacLab 会自动找到；在 prim_path 上再加一个 root API 会出现双 articulation。
    robot: ArticulationCfg = ArticulationCfg(
        prim_path="{ENV_REGEX_NS}/RangerMini",
        spawn=sim_utils.UsdFileCfg(usd_path=P.RANGER_USD),
        actuators={
            # 轮子：速度伺服（stiffness=0 + 大阻尼）
            "wheels": ImplicitActuatorCfg(
                joint_names_expr=[".*wheel$"],
                velocity_limit_sim=30.0,
                effort_limit_sim=200.0,
                stiffness=0.0,
                damping=1.0e3,
            ),
            # 转向关节：位置伺服（4WS 逆解下发各轮转角）
            "steering": ImplicitActuatorCfg(
                joint_names_expr=[".*steering_joint"],
                velocity_limit_sim=6.0,
                effort_limit_sim=200.0,
                stiffness=5.0e2,
                damping=5.0e1,
            ),
        },
        init_state=ArticulationCfg.InitialStateCfg(pos=P.SPAWN_POS, rot=P.SPAWN_ROT),
    )

    camera: CameraCfg = CameraCfg(
        prim_path="{ENV_REGEX_NS}/RangerMini/Geometry/base_link/front_cam",
        update_period=0.0,
        width=C.CAM_WIDTH,
        height=C.CAM_HEIGHT,
        data_types=["rgb", "distance_to_image_plane"],
        depth_clipping_behavior="max",
        spawn=sim_utils.PinholeCameraCfg(
            focal_length=C.CAM_FOCAL,
            focus_distance=400.0,
            horizontal_aperture=C.CAM_APERTURE,
            clipping_range=C.CAM_CLIP,
        ),
        offset=CameraCfg.OffsetCfg(pos=P.CAM_POS, rot=P.CAM_ROT, convention="ros"),
    )
