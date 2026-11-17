"""Nova Carter + Warehouse 场景定义（step1 / step2 共用）。"""

import isaaclab.sim as sim_utils
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets import ArticulationCfg, AssetBaseCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sensors.camera import CameraCfg
from isaaclab.utils.configclass import configclass

import configs.step1_config as C


@configclass
class NovaWarehouseSceneCfg(InteractiveSceneCfg):
    warehouse: AssetBaseCfg = AssetBaseCfg(
        prim_path="{ENV_REGEX_NS}/Warehouse",
        spawn=sim_utils.UsdFileCfg(usd_path=C.WAREHOUSE_USD),
    )

    robot: ArticulationCfg = ArticulationCfg(
        prim_path="{ENV_REGEX_NS}/NovaCarter",
        spawn=sim_utils.UsdFileCfg(
            usd_path=C.NOVA_CARTER_USD,
            articulation_props=sim_utils.ArticulationRootPropertiesCfg(enabled_self_collisions=False),
        ),
        actuators={
            "wheels": ImplicitActuatorCfg(
                joint_names_expr=[".*wheel.*"],
                velocity_limit=50.0,
                effort_limit=200.0,
                stiffness=0.0,
                damping=1.0e6,
            )
        },
        init_state=ArticulationCfg.InitialStateCfg(pos=C.SPAWN_POS, rot=C.SPAWN_ROT),
    )

    camera: CameraCfg = CameraCfg(
        prim_path="{ENV_REGEX_NS}/NovaCarter/chassis_link/front_cam",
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
        offset=CameraCfg.OffsetCfg(pos=C.CAM_POS, rot=C.CAM_ROT, convention="ros"),
    )
