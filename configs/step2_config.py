"""阶段 2：ROS 2 桥接参数。"""

# 坐标系
FRAME_ODOM = "odom"
FRAME_BASE = "base_link"
FRAME_LASER = "laser"
FRAME_CAM = "camera_optical_frame"

# 话题
TOPIC_CLOCK = "/clock"
TOPIC_TF = "/tf"
TOPIC_TF_STATIC = "/tf_static"
TOPIC_CMD_VEL = "/cmd_vel"
TOPIC_ODOM = "/odom"
TOPIC_SCAN = "/scan"
TOPIC_IMG = "/camera/color/image_raw"
TOPIC_DEPTH = "/camera/depth/image_rect_raw"
TOPIC_CAM_INFO = "/camera/color/camera_info"
TOPIC_DEPTH_INFO = "/camera/depth/camera_info"

# 发布频率（物理步长 1/60 s）
ODOM_DIV = 2       # 30 Hz
SCAN_DIV = 6       # 10 Hz
CAM_DIV = 4        # 15 Hz

# 2D 雷达（PhysX raycast 实现）
SCAN_BEAMS = 360
SCAN_RANGE = 25.0
SCAN_MIN_RANGE = 0.15
SCAN_OFFSET = (0.026, 0.0, 0.45)   # chassis_link 系，对应 USD 里前 RPLidar 的安装高度

# 仿真多线 LiDAR。0° 通道同时供现有二维 SLAM。
TOPIC_LIDAR_POINTS = "/lidar/points"
LIDAR_3D_DIV = 10  # 6 Hz，2 Hz 相机帧有同期点云
LIDAR_3D_AZIMUTH_STRIDE = 3
LIDAR_3D_ELEVATIONS_DEG = (-24, -20, -16, -12, -9, -6, -3, 0, 3, 6, 10, 15, 20, 25, 30, 35)


# cmd_vel 超时（仿真秒）
CMD_TIMEOUT = 0.5

# 任务重置服务（std_srvs/Trigger）：瞬移到出生点并清零速度
SRV_RESET = "/reset"
