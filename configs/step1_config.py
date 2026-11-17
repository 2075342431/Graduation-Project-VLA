"""Step 1 配置：Nova Carter + Warehouse，固定版本与资产地址。"""

import os

# 资产统一从 Isaac 6.0 CDN 镜像到本地（Kit 在代理网络下无法直连 CDN）
ASSET_ROOT = "https://omniverse-content-production.s3-us-west-2.amazonaws.com/Assets/Isaac/6.0"
MIRROR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "assets", "mirror")

WAREHOUSE_USD = os.path.join(MIRROR, "Isaac/Environments/Simple_Warehouse/warehouse.usd")
NOVA_CARTER_USD = os.path.join(MIRROR, "Isaac/Robots/NVIDIA/NovaCarter/nova_carter.usd")

# 相机（RGB + 深度）
CAM_WIDTH = 640
CAM_HEIGHT = 360
CAM_POS = (0.35, 0.0, 0.50)          # 相对机器人根节点，单位 m
CAM_ROT = (0.5, -0.5, 0.5, -0.5)     # ros 约定下朝前的标准四元数 (x,y,z,w)
CAM_FOCAL = 18.0
CAM_APERTURE = 20.955
CAM_CLIP = (0.05, 100.0)

# 差速参数（取自 nova_carter.usd：drive 轮 /nova_carter/wheel_left|right 位于 y=±0.2066 m、
# 轴高 z=0.14 m；caster 是被动轮，不参与驱动。轮距用错会让转向速度整体偏差，见 README 排错）
WHEEL_RADIUS = 0.14
WHEEL_BASE = 0.4132

# 遥控参数
MAX_LIN_VEL = 0.6      # m/s
MAX_ANG_VEL = 0.8      # rad/s
KEY_TIMEOUT = 0.25     # 秒，键盘无输入即停车

# 物理
PHYSICS_DT = 1.0 / 60.0

# 出生点：仓库中央走廊 x≈-0.5，沿 +Y 直道约 26 m（两侧是货架墙）
SPAWN_POS = (-0.46, -8.0, 0.2)
SPAWN_ROT = (0.0, 0.0, 0.7071068, 0.7071068)  # (x,y,z,w) 绕 Z 转 +90°，朝 +Y
