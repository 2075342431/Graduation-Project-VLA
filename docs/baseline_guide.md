# nav-platform 基线指南

视觉导航实验平台：固定 Isaac 仿真底座 + 可替换的导航算法模块。
本文档描述当前**已跑通的基线**：环境、启动方式、话题接口、实时画面、SLAM 建图、Nav2，以及全部已知坑。

- 状态日期：2026-11-11
- 阶段状态：阶段 1 ✅ ／ 阶段 2 ✅（桥接、画面、建图、Nav2 首个目标点）／ 阶段 3 ✅（5/5 任务通过）／
  阶段 5 ✅（果园 + Ranger Mini 桥接、4WS 控制、树干碰撞、离线建图、Nav2 5/5 任务通过）／ 阶段 4、6 未开始
- 版本以 `env/versions.txt` 为准

---

## 1. 阶段路线

| 阶段 | 做什么 | 完成标志 | 状态 |
|---|---|---|---|
| 1 | 固定版本，跑小车与场景 | 能遥控，图像与深度正常 | ✅ |
| 2 | 接通一个已有导航基线 | 动作影响下一帧观察，能到达目标 | ✅ 桥接、画面、建图、Nav2 首目标 |
| 3 | 任务重置与批量评估 | 固定任务集可重复运行，输出逐任务结果 | ✅ `/reset` + `eval_nav2.sh`，5/5 通过 |
| 4 | 保存数据 | 图像、动作、时间戳、机器人状态对齐 | 未开始 |
| 5 | 换农业场景 | 作物行、障碍物、碰撞与传感器正常 | ✅ 果园 + Ranger Nav2 5/5 通过 |
| 6 | 接论文算法或训练流程 | 同一任务集比较基线与改进 | 未开始 |

架构分层（改算法只动最上层）：

```
导航算法（Nav2 / 自研 / 论文）      ← 可替换
        │ cmd_vel / odom / scan / tf / camera
ROS 2 桥接（step2_ros2_bridge.py） ← 固定（--robot nova_carter | ranger）
        │
Isaac Sim 6.0.1 + Isaac Lab 3.0    ← 固定底座（Nova Carter + 仓库 / Ranger Mini + 果园）
```

---

## 2. 环境与版本（已固定）

| 组件 | 版本/路径 |
|---|---|
| Isaac Sim | 6.0.1-rc.7（`/isaac-sim`） |
| Isaac Lab | 3.0.0（`/workspace/IsaacLab` 源码） |
| Python | 3.12.13 |
| PyTorch | 2.10.0+cu128（sm_120 可识别） |
| GPU / 驱动 | RTX 5090 ×4 / 595.71.05 |
| ROS 2 | Isaac 自带 Jazzy（rclpy + FastDDS，无需系统安装 ROS 2） |
| Nav2 / SLAM | 宿主机 `ros:jazzy` 容器（见 `docs/nav2_container.md`） |

代码版本快照：`env/versions.txt`。**不要随意 `pip install -U`**；任何升级先记录进 `env/versions.txt`。

当前 Isaac Sim 是 RC 构建；若出现黑屏、相机不出图、渲染异常，按官方流程换正式版 `6.0.1.0`，IsaacLab 3.0 不需要动。
WebRTC 黑屏是另一个问题（NVENC，见 §6.5），与 RC 构建无关。

---

## 3. 目录结构

```
configs/        场景与车辆参数（step1_config.py、step2_config.py、scene.py；
                阶段 5：step5_config.py、scene_orchard.py）
configs/nav2/   Nav2 与 SLAM Toolbox 参数（nav2_warehouse.yaml、nav2_orchard.yaml、
                mapper_params_online_async.yaml）
configs/tasks/  固定任务集（baseline_tasks.json、orchard_tasks.json）
scripts/        fetch_assets.py、step1_teleop.py
                step2_ros2_bridge.py + step2_run.sh、ros2_probe.py + probe_ros2.sh
                map_drive.py + map_drive.sh、save_map.py + save_map.sh
                build_map.py + build_map.sh（容器内离线建图，不依赖 slam_toolbox）
assets/mirror/  本地镜像的 Isaac 资产
assets/orchard/ 果园场景包（orchard_nav.usda 包装层 + robot_assets）
tools/          nvenc_fix/（NVENC 多卡容器 bug 的 LD_PRELOAD 垫片与验证探针）
docs/           baseline_guide.md（本文）、nav2_container.md
maps/           地图输出（warehouse.yaml/pgm、orchard.yaml/pgm）
data/           运行输出（图像、深度、meta）
logs/           运行日志
env/            版本快照
```

---

## 4. 首次准备：资产镜像

Kit 的 omni.client 不认容器代理（`127.0.0.1:7891`），**任何远程 USD 都会挂起**。
所有资产必须走本地镜像（约 1 GB）：

```bash
cd /workspace/nav-platform
python3 scripts/fetch_assets.py
```

镜像到 `assets/mirror/`：`Simple_Warehouse/warehouse.usd`、`Nova Carter/nova_carter.usd`。

---

## 5. 阶段 1：仿真底座与遥控

### 5.1 冒烟测试

```bash
cd /workspace/nav-platform

# 自动前进/转向 12 秒，落盘 RGB、深度、npy
/workspace/IsaacLab/isaaclab.sh -p scripts/step1_teleop.py \
    --headless --enable_cameras --autodrive --duration 12

# 交互遥控（终端 w/a/s/d，空格停车，q 退出）
/workspace/IsaacLab/isaaclab.sh -p scripts/step1_teleop.py \
    --headless --enable_cameras
```

输出在 `data/step1_<时间戳>/`：

| 文件 | 说明 |
|---|---|
| `rgb_*.png` | 640×360 RGB |
| `depth_*.png` | 0–20 m 着色可视化 |
| `depth_*.npy` | 米，float32，>100 m 截断 |
| `run_meta.json` | 位姿/时间戳等元数据 |

### 5.2 固定场景参数

| 参数 | 值 |
|---|---|
| 场景 | Simple_Warehouse |
| 机器人 | Nova Carter（差速） |
| 出生点 | `(-0.46, -8.0, 0.2)`，朝世界 +Y；前方约 26 m 直走廊 |
| 相机 | 640×360，挂 `chassis_link`，`(0.35, 0, 0.50)`，fx≈549.75 |
| 物理步长 | 1/60 s |
| 轮半径/轮距 | 0.14 m / 0.4132 m（取自 `nova_carter.usd`：drive 轮在 y=±0.2066 m；caster 为被动轮，不驱动） |

日志每秒打印：仿真时间速度、轮速、PhysX 速度、相机位置、深度 min/med/max。

> headless + 640×360 渲染时仿真约 0.35× 墙钟（日志 `rt` 字段），遥操作偏慢是渲染瓶颈，不是物理问题。

---

## 6. 阶段 2：ROS 2 桥接与导航基线

### 6.1 启动桥接

```bash
cd /workspace/nav-platform

# headless 跑 90 s 仿真时间
scripts/step2_run.sh --headless --duration 90

# 实时画面（推荐）
scripts/step2_run.sh --livestream 2

# 独立验证：收听所有话题，同时发 15 s cmd_vel
scripts/probe_ros2.sh --duration 25 --drive 15 --v 0.3 --w 0.2

# 只列话题
scripts/probe_ros2.sh --list
```

`step2_run.sh` 做三件事：source `/isaac-sim/setup_ros_env.sh`（自带 Jazzy rclpy）、
`FASTDDS_BUILTIN_TRANSPORTS=UDPv4`（容器间不共享 `/dev/shm`）、
检测到 `tools/nvenc_fix/libnvidia_gpu_filter.so` 时自动 `LD_PRELOAD`（见 §6.5）。

桥接手动管理 rclpy（`spin_once`），不依赖系统 ROS 2 环境。

### 6.2 话题接口

| 话题 | 类型 | 频率（仿真时间） | 说明 |
|---|---|---|---|
| `/clock` | rosgraph_msgs/Clock | 60 Hz | Nav2 必须 `use_sim_time:=true` |
| `/odom` | nav_msgs/Odometry | 30 Hz | 真值位姿 `odom -> base_link` |
| `/tf`、`/tf_static` | tf2_msgs/TFMessage | 30 Hz / latched | `odom->base_link`；`base_link->laser`、`base_link->camera_optical_frame` |
| `/scan` | sensor_msgs/LaserScan | 10 Hz | PhysX raycast，360 线，0.15–25 m，安装点 `(0.026,0,0.45)`，已滤自车 |
| `/camera/color/image_raw` | sensor_msgs/Image | 15 Hz | rgb8 640×360 |
| `/camera/depth/image_rect_raw` | sensor_msgs/Image | 15 Hz | 32FC1，米 |
| `/camera/{color,depth}/camera_info` | sensor_msgs/CameraInfo | 15 Hz | fx=fy≈549.75，cx=320，cy=180 |
| `/cmd_vel`（订阅） | geometry_msgs/Twist | — | 0.5 s 仿真时间无新指令自动停车 |
| `/reset`（服务） | std_srvs/Trigger | — | 瞬移回出生点并清零速度（任务重置） |

要点：

- 仿真是**闭环**的：`/cmd_vel` → 物理 → 下一帧 `/odom`、`/scan`、图像。
- 所有频率是仿真时间频率；headless 下墙钟约为 0.35×，livestream 下接近 1×。
- `/tf_static` 用 latched（transient_local）QoS；`/scan` 用 sensor data QoS。
  订阅 `/map` 时需要 transient_local，否则收不到 SLAM 已发布的栅格。
- 位姿四元数顺序是 `(x, y, z, w)`，直接给 ROS 用，无需重排。

### 6.3 验证与判读

`probe_ros2.sh` 每秒一行速率统计，结束打印 PASS/FAIL：

```
[ 12.1s] clock= 15/s odom= 8/s scan= 3/s img= 3/s depth= 4/s tf=58/s |
         pos=(-1.07,-7.39) vx=0.30 | scan[n=360 finite=316 min=4.82] | img[640x360 rgb8 691200B]
```

- 墙钟速率 ≈ 表内仿真频率 × 仿真/墙钟比。
- `scan[n=360 finite=316]`：360 线里 316 条命中几何体，全 inf 说明 raycast 坏了（见 §9）。
- `tf frames` 应含 `map->odom`（SLAM 起来后）、`odom->base_link`、`base_link->laser`、`base_link->camera_optical_frame`。

### 6.4 时间基准（重要）

| 场景 | 仿真/墙钟 | 影响 |
|---|---|---|
| headless | ≈0.35× | 遥控偏慢；按墙钟写的"跑 20 s"实际只走 ~5 s 仿真时间 |
| livestream | ≈1× | 接近实时 |

写驱动/评估脚本时：**距离和角度按 `/odom` 的仿真时间闭环，不要用墙钟 sleep 推算**。
参考 `scripts/map_drive.py`。Nav2 本身全用仿真时间，不受影响。

### 6.5 实时画面：Isaac Sim WebRTC Streaming Client

服务端（Isaac 容器内）：

```bash
scripts/step2_run.sh --livestream 2 --kit_args \
  "--/app/window/width=1280 --/app/window/height=720 \
   --/exts/omni.kit.livestream.app/primaryStream/publicIp=<宿主机/Tailscale IP>"
```

客户端（原生 Isaac Sim WebRTC Streaming Client）：

| 项 | 值 |
|---|---|
| Server | IP（**不要带端口**） |
| Signal | TCP 49100 |
| Stream | UDP 47998 |
| Resolution | 1280×720（必须与服务端 window 尺寸一致） |

8210/8211 是 Docker Compose web viewer 的端口，Isaac Sim 6 原生流不监听。

#### 黑屏根因：NVENC 多卡容器 bug（已修复）

驱动 ≥570 在多卡宿主机 + 只挂单卡的容器里：

1. NVENC 初始化向内核 RM 要宿主机**全部** GPU（`NV0000_CTRL_CMD_GPU_GET_ATTACHED_IDS`，RM control 0x0201）；
2. 看到多卡后对每块卡做 peer-init，但容器里只有 `/dev/nvidia0`，`/dev/nvidia1-3` 不存在；
3. peer-init 失败，NVENC 返回 `NV_ENC_ERR_UNSUPPORTED_DEVICE` → 视频流创建失败 → 客户端黑屏。

Kit 日志特征：

```
[NvEnc12VideoEncoder] Open encoding session result: NV_ENC_ERR_UNSUPPORTED_DEVICE.
[VideoPipeline] Failed to start: Failed to start the video encoder.
```

与分辨率、X11、代理、缺库**都无关**（本机 4× RTX 5090，容器只挂 `/dev/nvidia0`；
曾误判为 1280/1920 分辨率问题，单独改分辨率不能解决）。

#### 修复：GPU 列表垫片

`tools/nvenc_fix/nvidia_gpu_filter.c` 编译成 `libnvidia_gpu_filter.so`，
用 `LD_PRELOAD` 拦住 `ioctl`，在 `GET_ATTACHED_IDS` 返回后把列表裁成容器里真实存在的
`/dev/nvidiaN`（`gpuId` 里编码了 PCI bus → `/proc/driver/nvidia/gpus/*/information` 的 Device Minor）。
单卡容器里 NVENC 于是走单卡初始化路径。`scripts/step2_run.sh` 会自动加载。

本地 A/B 验证（`nvenc_probe` 直接调 `nvEncOpenEncodeSessionEx`，不需要起仿真）：

```bash
cd tools/nvenc_fix
# 头文件：CUDA 头可用 /isaac-sim/extscache/omni.rtx.spg-*/deps/cuda/include
#        nvEncodeAPI.h 用 FFmpeg nv-codec-headers 的 n12.2.72.0（驱动 595 不支持 13.x 头）
./nvenc_probe                                          # -> 2 (UNSUPPORTED_DEVICE)
LD_PRELOAD=$PWD/libnvidia_gpu_filter.so ./nvenc_probe  # -> 0 (SUCCESS)
```

重启桥接后客户端连上，日志应出现：

```
[NvEnc12VideoEncoder] Open encoding session result: NV_ENC_SUCCESS.
[NvEnc12VideoEncoder] Encoder initialization result: NV_ENC_SUCCESS.
[NvEnc12VideoEncoder] Streaming mode changed to 1280x720@60
```

调参开关：`NVIDIA_GPU_FILTER_DEBUG=1`（stderr）或文件路径；不设置则零日志。
该垫片只处理 RM control 0x0201，其他 ioctl 原样透传。

其他备忘：

- 客户端分辨率必须与服务端 `--/app/window/width/height` 一致；1920×1080 会报
  `800b0000 [NVST_R_GENERIC_ERROR] Failed to create video stream 0`，1280×720 正常。
- `allowDynamicResize` 默认关闭，改窗口大小需重启服务端。
- 没有流时用 headless + 落盘图像兜底。

### 6.6 SLAM 建图

前提：宿主机 `ros:jazzy` 容器按 `docs/nav2_container.md` 装好
`ros-jazzy-nav2-bringup ros-jazzy-slam-toolbox`，`--network host` 启动，并与 Isaac 容器
`FASTDDS_BUILTIN_TRANSPORTS=UDPv4` 一致。

1. Isaac 容器内启动桥接（保持实时画面，建图更快）：

   ```bash
   scripts/step2_run.sh --livestream 2
   ```

2. Nav2 容器内启动 SLAM Toolbox：

   ```bash
   source /opt/ros/jazzy/setup.bash
   mkdir -p /workspace/nav-platform/maps
   ros2 launch slam_toolbox online_async_launch.py \
     use_sim_time:=true \
     slam_params_file:=/workspace/nav-platform/configs/nav2/mapper_params_online_async.yaml
   ```

3. 行驶建图，二选一：

   ```bash
   # A) Isaac 容器内：里程计闭环自动路线（先对正朝走廊 +Y，再 19 m 直行 → 180° → 折返 → 侧移）
   scripts/map_drive.sh --v 0.45 --w 0.6

   # B) Nav2 容器内：手动遥控
   ros2 run teleop_twist_keyboard teleop_twist_keyboard -p speed:=0.3 -p turn:=0.6
   ```

   `map_drive.sh` 每段结束打印位姿和 `/map` 已知栅格数（`map_cells`），前向 < 0.8 m 自动中止。

4. 保存地图（两种方式，任选其一）：

   ```bash
   # A) Nav2 容器内（标准方式）
   ros2 run nav2_map_server map_saver_cli -f /workspace/nav-platform/maps/warehouse

   # B) Isaac 容器内（不依赖宿主机容器；直接订阅 /map 写 pgm+yaml）
   scripts/save_map.sh --out maps/warehouse

   # 得到 warehouse.yaml + warehouse.pgm，然后 Ctrl-C 关掉 slam_toolbox
   ```

坐标约定（发目标点必读）：slam_toolbox 增量建图时 `map->odom` ≈ 单位变换，
**map 系 = odom 系 = 世界系**（实测 `t=(-0.000,0.010) yaw=0.0`）。
出生点 `(-0.46, -8.0)` 朝世界 +Y，所以走廊沿 **map +Y**，前进 6 m 的目标点是
`(-0.46, -2.0)`，朝向四元数 `z=0.7071, w=0.7071`（面朝 +Y）。
AMCL 初始位姿已按该出生位姿写进 `configs/nav2/nav2_warehouse.yaml`。

建图期间不要同时起 Nav2（两边都发 `map -> odom`）。

### 6.7 Nav2

先重启桥接让车回固定出生点（不重启则车停在建图终点，AMCL 初值对不上）：

```bash
scripts/step2_run.sh --livestream 2
```

Nav2 容器内：

```bash
ros2 launch nav2_bringup bringup_launch.py \
  use_sim_time:=true \
  map:=/workspace/nav-platform/maps/warehouse.yaml \
  params_file:=/workspace/nav-platform/configs/nav2/nav2_warehouse.yaml
```

检查：

```bash
ros2 lifecycle get /controller_server   # active
ros2 lifecycle get /bt_navigator        # active
ros2 topic echo /amcl_pose --once       # 应在出生点 (-0.46, -8.0) 附近
```

发第一个目标点（沿走廊前进 6 m，面朝 map +Y）：

```bash
ros2 action send_goal /navigate_to_pose nav2_msgs/action/NavigateToPose \
  "{pose: {header: {frame_id: map}, pose: {position: {x: -0.46, y: -2.0, z: 0.0}, orientation: {z: 0.7071, w: 0.7071}}}}" --feedback
```

朝向约定：`{z: 0.7071, w: 0.7071}` = 面朝 map +Y（沿走廊向前）；
`{z: 0, w: 1}` = 面朝 map +X（走廊右手侧）。
`--feedback` 持续打印 `distance_remaining`，成功返回 `SUCCEEDED`；同时 WebRTC 画面里能看到车动。

参数文件：`configs/nav2/nav2_warehouse.yaml`（AMCL + MPPI + NavFn + 速度平滑 + 碰撞监控），
SLAM 参数：`configs/nav2/mapper_params_online_async.yaml`。

**注意：桥接每重启一次，`/clock` 从 0 重新开始**。Nav2 里缓存的 TF 时间戳可能变成"未来"，
表现为目标 `ABORTED`、`navigation_time` 为负数、error_code 102（TF 错误）。
实测有时 tf2 会自行清空缓冲区恢复，但**出现 102 就重启 Nav2 bringup**，别去调参数。

### 6.8 任务重置与批量评测（阶段 3）

桥接提供 `/reset`（`std_srvs/Trigger`）：瞬移回出生点、清零速度。建图完成后要先把
`slam_toolbox` 停掉/反激活（它和 AMCL 会同时发 `map->odom`，`/map` 也会有两个发布者）：

```bash
# Nav2 容器内二选一：
# a) 直接 Ctrl-C 掉 slam_toolbox
# b) 不杀进程，优雅反激活（从 Isaac 容器也能调）
ros2 lifecycle set /slam_toolbox deactivate
```

固定任务集在 `configs/tasks/baseline_tasks.json`（5 个任务，全部位于已建图的自由栅格上）：

| 任务 | 目标 (map) | 说明 |
|---|---|---|
| `forward_6m` | (-0.46, -2.0) yaw 90° | 沿走廊前进 6 m |
| `corridor_mid` | (-0.46, 4.0) yaw 90° | 前进 12 m |
| `corridor_far` | (-0.46, 10.0) yaw 90° | 前进 18 m |
| `side_right` | (4.0, -4.0) yaw 0° | 走廊右侧横向 4.5 m |
| `return_near` | (-0.46, -6.5) yaw 90° | 起点附近 1.5 m（短程/终点判别） |

评测脚本（Isaac 容器内即可跑，自带 `nav2_msgs`）：

```bash
scripts/eval_nav2.sh --tasks configs/tasks/baseline_tasks.json
scripts/eval_nav2.sh --no-reset     # 任务间不重置，连续跑
```

流程：逐个任务 `/reset` → 等位姿回出生点 → **把真值位姿重发给 AMCL**（`/initialpose`）→
发 `NavigateToPose` → 等待结果（仿真时间超时）。
每条记录 `status / success / sim_duration / wall_duration / path_len / dist_to_goal / amcl_err`，
汇总写 `data/eval_<时间戳>.json`。同一任务集 + 固定地图 + 固定出生点 ⇒ 可重复对比。

**为什么要重发 `/initialpose`**：这条直走廊两侧是货架墙，沿走廊轴向几乎没有可观测特征，
AMCL 做扫描匹配时会出现沿轴向的位移混叠（实测 default `alpha=0.2` 下 `map->odom` 单次漂移
~4.5 m，Nav2 报 `SUCCEEDED` 但车离目标还差 4.5 m）。仿真里 `/odom` 是真值，所以：

- `configs/nav2/nav2_warehouse.yaml` 里 `alpha1..alpha5` 降到 `0.02`（强信任里程计）；
- 评测脚本在每次 `/reset` 后用真值位姿重发 `/initialpose`，`map->odom` 回到 ~0 再开跑；
- 记录 `amcl_err`（AMCL 信念与真值的距离），持续 > 0.3 m 说明定位又跑偏了。

手动（不在评测流程内）时可用：

```bash
scripts/amcl_reinit.sh                    # 用出生点重初始化 + 下发 alpha
scripts/amcl_reinit.sh --x -0.46 --y -8.0 --yaw 1.5708
```

**基线成绩**（`data/eval_baseline.json`，Nova Carter + Simple_Warehouse，MPPI 0.45 m/s）：

| 任务 | 结果 | 仿真耗时 (s) | 墙钟耗时 (s) | 路径长 (m) | 终点误差 (m) | amcl_err (m) |
|---|---|---|---|---|---|---|
| forward_6m | succeeded | 14.07 | 45.3 | 5.70 | 0.309 | 0.161 |
| corridor_mid | succeeded | 28.37 | 89.3 | 11.68 | 0.327 | 0.129 |
| corridor_far | succeeded | 42.87 | 143.7 | 17.74 | 0.292 | 0.048 |
| side_right | succeeded | 26.40 | 88.7 | 6.14 | 0.049 | 0.068 |
| return_near | succeeded | 4.23 | 14.2 | 1.28 | 0.257 | 0.207 |

成功率 5/5。终点误差含停车滑行（goal 容差 0.25 m 内即判成功），不是控制误差。
后续换算法/调参就用这 5 行做对照，看 `success_rate`、`sim_duration`、`path_len`、`dist_to_goal`。

### 6.9 阶段 5：果园场景（AgileX Ranger Mini 4WS）

场景来自用户提供的 `orchard_package_20261028_101939.zip`，解压在 `assets/orchard/`。
`assets/orchard/orchard_nav.usda` 是包装层：引用原始 `apple_orchard_3trees_cameras.usd`，
但**反激活**了场景自带的 `ranger_mini_01`、`nero_gripper_d435`、`ActionGraph`、`ApplePickPhysics`，
避免与桥接自己的 `/odom`、`/camera` 发布重复打架。机器人由 `configs/scene_orchard.py` 重新 spawn。

启动（`--robot ranger` 走果园分支，其余参数与仓库一致）：

```bash
cd /workspace/nav-platform

# 冒烟：脚本自动直行 6 s → 左右各转 → 停车（30 s 仿真时间）
scripts/step2_run.sh --robot ranger --autodrive --headless --duration 30

# 正常桥接（实时画面 / Nav2 / 建图都用这个）
scripts/step2_run.sh --robot ranger --livestream 2
```

场景与刚体（实测）：

| 项 | 值 |
|---|---|
| 出生点 | `(0.5, 0.5, 0.31)`（base_link），朝世界 +X；落地后 z=0.3150 |
| 底盘 | 46 kg（base 10 + 4×(1+8)），碰撞圆柱轮 ×4 + 车身 box |
| 关节 | 8 个：`{fr,fl,rl,rr}_steering_joint`（Z 轴，限位 ±2.1 rad）+ `{fr,fl,rl,rr}_wheel`（Y 轴滚动） |
| 几何 | 轮半径 0.09 m，轴距 0.50 m（x=±0.25），轮距 0.39 m（fl/fr y=±0.19，rl y=+0.19，rr y=−0.206） |
| 树 | 3 棵：树干/资产原点 (2.9311, 2.1142)/(5.4311, 2.1142)/(7.9311, 2.1142)；树冠 xy 覆盖 x±1.37、y 0.59–3.64，冠底 z≈0.87 |
| 地面 | 50×50 m，碰撞平面 z=0；树资产视觉网格最低点 z=−0.056（无碰撞，可忽略） |

#### 6.9.1 4WS 控制（桥接内实现）

转向锁直 + 左右轮差速（skid-steer）在这个底盘上**原地转不动**：等向库仑摩擦下，横向
刮蹭力矩（杠杆 ~0.31 m）大于纵向驱动力矩（杠杆 ~0.19 m），原地转只能达到指令 w 的 ~12%。
因此桥接对 Ranger 使用 4WS 逆解（`scripts/step2_ros2_bridge.py` 的 `write_cmd_4ws`）：

```
每轮转角 alpha_i = atan2(w·x_i, v − w·y_i)         # (x_i, y_i) = 轮心在 base 系的位置
每轮轮速 = ((v − w·y_i), w·x_i) · (cos alpha_i, sin alpha_i) / r
转向指令 = −alpha_i                                  # 转向关节符号与车身朝向相反（steer_sign=−1）
```

- 转向关节走**位置伺服**（`configs/scene_orchard.py` 里独立 actuator 组 `steering`：
  stiffness 500 / damping 50），轮子走速度伺服（stiffness 0 / damping 1e3）。
- 原地旋转需要 ±127°，超过转向限位 ±120°，不可行时用**可行域投影**：
  沿车身 x 平移 ICR（`v' = w·d`）找离 `v/w` 最近的可行 d。代价是原地转带 ~5 cm/s 前向漂移，
  实测 1 s 内 ~86% 的 w 能跟踪上（w=0.8 → 63°/s）；前向弧线基本无误差（v=0.3, w=0.5 时 3 s 转 81.5° vs 期望 86°）。
- `|w| < 0.01 rad/s` 直接按直线处理。**这是必须的**：`d = v/w` 在微小 w 下会放大到几百米，
  投影会把 v 压成 0.005 m/s（曾导致“给 0.45 不走、只爬 0.01 m/s”的假象）。

#### 6.9.2 树干碰撞（必须补）

原场景的树**只有树枝胶囊碰撞体**（400 个/棵，最低 z≈1.03 m），树干完全没有碰撞体：
2D 雷达（离地 0.665 m）扫不到任何东西（`/scan` 全 inf），车也能直接穿过树干。
桥接启动时调用 `configs/step5_config.py:add_trunk_colliders()` 在树干位置补 3 个静态圆柱
（半径 0.10 m、高 2.0 m、`visibility=invisible` 不影响画面，仅碰撞）。补完后实测：

```
ray_to_tree1_h0.4 → TrunkColliders/trunk_0 @ 2.82 m
ray_to_tree2_h0.7 → TrunkColliders/trunk_1 @ 5.09 m
/scan scan_min ≈ 1.3–2.8 m（沿树排行驶），原地转时 ~0.4 m（贴近树干）
```

#### 6.9.3 建图

两种方式：

```bash
# A) 容器内离线建图（推荐在宿主机 nav2 容器没起来时用；不依赖 slam_toolbox）
scripts/step2_run.sh --robot ranger --headless --duration 100 &
scripts/map_drive.sh --route orchard --v 0.45 --w 0.6 &     # 绕树排走 10.5×4 m 矩形
scripts/build_map.sh --out maps/orchard --duration 95        # 订阅 /scan+/odom，log-odds 反投影

# B) 宿主机 slam_toolbox（同阶段 2 流程，参数文件通用）
ros2 launch slam_toolbox online_async_launch.py use_sim_time:=true \
  slam_params_file:=/workspace/nav-platform/configs/nav2/mapper_params_online_async.yaml
```

`build_map.sh` 输出 `maps/orchard.pgm|yaml|_preview.png`（0.05 m 栅格，范围 x∈[−2,13]、y∈[−2,7]）。
已产出并目检：三棵树干为黑色障碍、行驶走廊为自由区，可直接给 Nav2 用。
坐标约定同阶段 2：`map = odom = 世界系`，出生点 `(0.5, 0.5)` 朝 +X。

#### 6.9.4 Nav2 与任务集

```bash
# 宿主机 nav2 容器内
ros2 launch nav2_bringup bringup_launch.py use_sim_time:=true \
  map:=/workspace/nav-platform/maps/orchard.yaml \
  params_file:=/workspace/nav-platform/configs/nav2/nav2_orchard.yaml

# Isaac 容器内批量评测（逐任务 /reset → 重发 /initialpose → NavigateToPose）
scripts/eval_nav2.sh --tasks configs/tasks/orchard_tasks.json
```

- `configs/nav2/nav2_orchard.yaml`：与仓库基线相同，仅 AMCL 初始位姿改为 `(0.5, 0.5, yaw=0)`。
  Ranger 的速度能力与 Nova Carter 一致（0.45 m/s / 0.8 rad/s），MPPI 差速模型可直接用。
- `configs/tasks/orchard_tasks.json`：5 个任务（`spawn: [0.5, 0.5]`，超时 120 s 仿真时间），
  目标都在建图自由区内：`row_far → corner_back → back_mid → near_tree1 → home`。
- 基线结果（`data/eval_20261111_120320.json`，5/5 succeeded）：

| 任务 | 仿真耗时 | 路径长 | 终点误差 | `amcl_err` |
|---|---|---|---|---|
| row_far (10.5, 0.5) | 24.0 s | 9.91 m | 0.22 m | 0.28 m |
| corner_back (10.5, 4.5) | 29.0 s | 11.22 m | 0.13 m | 0.08 m |
| back_mid (5.5, 4.5) | 21.5 s | 6.66 m | 0.27 m | 0.25 m |
| near_tree1 (2.0, 1.2) | 4.3 s | 1.44 m | 0.23 m | 0.30 m |
| home (0.5, 0.5) | 0 s（就在出生点） | 0 m | 0.02 m | 0.01 m |

  4WS 桥接把 MPPI 的差速指令跟踪到可用程度（弧线基本无误差、原地转约 86% w），
  整条闭环无需改 Nav2 侧模型。
- 已知限制：4WS 倒车弧线受转向限位约束（倒车转弯半径过小时投影成近似原地转，有损）；
  树冠无碰撞体（树枝从冠底 0.87 m 起，车顶 ~0.63 m 可通行）；树排内部走廊未被建图时保持 unknown。

---

## 7. 数据与输出布局

| 路径 | 内容 |
|---|---|
| `data/step1_<时间戳>/` | RGB、深度（png+npy）、`run_meta.json` |
| `data/eval_*.json` | 阶段 3 批量评测结果（逐任务指标 + 汇总） |
| `maps/warehouse.yaml|pgm` | 仓库 SLAM 地图 |
| `maps/orchard.yaml|pgm` | 果园地图（`build_map.sh` 输出） |
| `configs/tasks/baseline_tasks.json` | 仓库固定任务集 |
| `configs/tasks/orchard_tasks.json` | 果园固定任务集（spawn 0.5, 0.5） |
| `logs/` | 运行日志（Kit 日志在 `/isaac-sim/kit/logs/Kit/IsaacLab/3.0/kit_*.log`） |

阶段 4 数据记录（图像/动作/时间戳/位姿对齐）尚未实现。

---

## 8. 排错速查

| 现象 | 处理 |
|---|---|
| 启动卡在加载 USD | 资产没镜像或走了远程：`python3 scripts/fetch_assets.py`；容器代理不被 omni.client 识别 |
| 相机图像静止不动 | 传感器/相机没挂在刚体 prim 下；必须挂 `chassis_link`，挂 `/NovaCarter`（articulation 根）会得到静止视角 |
| `/scan` 全 inf | headless 下必须 `enable_scene_query_support=True`（本仓库桥接已默认开启）；`/scan` 全为 inf 时 PhysX raycast 没开 |
| 果园里 `/scan` 全 inf / 车穿过树 | 场景树只有树枝碰撞体（z≥1.0 m），树干无碰撞：桥接必须调用 `add_trunk_colliders()`（已内置，日志 `trunk colliders added: 3`） |
| Ranger 给 0.45 只爬 0.01 m/s | `d=v/w` 在微小 w 下被投影放大：确认 `project_twist` 里 `|w|<1e-2` 直接按直线（见 §6.9.1） |
| Ranger 原地转很慢/几乎不动 | 用了差速模型：Ranger 必须用 4WS 逆解（`--robot ranger` 已默认）；`--robot` 漏掉会 spawn Nova Carter 配置 |
| Ranger 原地转方向反了 | 转向关节符号与车身朝向相反（`steer_sign=-1`），检查桥接里该常量 |
| ROS 消息赋值崩溃 | 字段必须是原生 `float`；numpy 标量会让 geometry_msgs 的 C 扩展断言失败 |
| WebRTC 客户端黑屏 | 看 Kit 日志 `Open encoding session result`：`UNSUPPORTED_DEVICE` = NVENC bug，见 §6.5；`Failed to create video stream 0` = 分辨率与服务端窗口不一致 |
| Nav2 侧看不到 Isaac 话题 | 两边都用 `--network host`、`FASTDDS_BUILTIN_TRANSPORTS=UDPv4`、`ROS_DOMAIN_ID` 一致；`ros2 daemon stop` 后重试 |
| 发目标后车不动 | 确认 `/cmd_vel` 类型是 `geometry_msgs/msg/Twist`；桥接 0.5 s 无指令停车；规划阶段可能确实不发指令 |
| 目标 `ABORTED`、`navigation_time` 为负、error 102 | 桥接重启导致 `/clock` 归零，Nav2 的 TF 缓存时间戳失效；重启 Nav2 bringup |
| 定位乱跳 / `/map` 有两个发布者 | `slam_toolbox` 没停：`ros2 lifecycle set /slam_toolbox deactivate` 或 Ctrl-C |
| 定位沿走廊轴向漂 / 报成功但离目标差几米 | 走廊特征稀疏导致扫描混叠：`alpha1..5=0.02` 已写进 yaml；运行中重初始化用 `scripts/amcl_reinit.sh`；看评测里的 `amcl_err` |
| Nav2 原地打转 / 转向明显比指令快 | 轮距与资产不符：drive 轮距是 0.4132 m（不是 0.585 m），且别驱动 caster 万向轮；见 `configs/step1_config.py`、桥接 `left_ids/right_ids` |
| 定位飘、车走歪 | 检查 `base_link->laser` 静态 TF 与 `/scan` 的 `frame_id`；AMCL 初值必须与出生点一致（重启桥接） |
| 建图后目标点方向不对 | 记错地图坐标系：map +X = 出生朝向（世界 +Y），不是世界 +X |
| 遥控/脚本"走不动" | 仿真时间 0.35×；按墙钟写时长只走了 1/3 距离。用 odom 仿真时间闭环 |
| `pkill -f xxx.py` 把工具 shell 杀了 | 命令行里包含匹配串，`pkill` 会命中自己；用 `pgrep -f "xxx[.]py"` 的括号技巧或按 PID kill |
| RViz 要看图 | 宿主机 X11：容器带 `-e DISPLAY -v /tmp/.X11-unix` 重建；或直接 CLI 发目标点 |

---

## 9. 基线核对清单（复现用）

1. `python3 scripts/fetch_assets.py` → `assets/mirror/` 约 1 GB。
2. `step1_teleop.py --headless --enable_cameras --autodrive --duration 12` → `data/step1_*/` 有 png/npy，`RESULT` 正常。
3. `scripts/probe_ros2.sh --duration 10` → `RESULT: PASS`，`/scan` finite > 300，图像 640×360。
4. `scripts/step2_run.sh --livestream 2 --kit_args "...1280x720...publicIp=..."`，
   Kit 日志出现 `Successfully started server`、客户端连上后 `NV_ENC_SUCCESS`，画面出图。
5. SLAM Toolbox 起后 `ros2 topic echo /map --once` 有数据、`/tf` 含 `map->odom`。
6. `scripts/map_drive.sh` → 每段 `ok=True`，`map_cells` 持续增长。
7. `map_saver_cli -f maps/warehouse`（或 `scripts/save_map.sh`）→ 生成 `warehouse.yaml/pgm`。
8. Nav2 bringup 三个 lifecycle `active`，发送 6 m 目标点返回 `SUCCEEDED`。
9. `scripts/eval_nav2.sh --tasks configs/tasks/baseline_tasks.json` → 5 个任务全 `succeeded`，
   `dist_to_goal` < 0.4 m（含停车滑行），`amcl_err` < 0.3 m。

果园（阶段 5）：

10. `scripts/step2_run.sh --robot ranger --autodrive --headless --duration 30` →
    日志 `trunk colliders added: 3`、直行 0.447 m/s、`scan_min` 1.3–2.5 m、转弯 `steer≈56°`。
11. `scripts/step2_run.sh --robot ranger --headless --duration 100` +
    `scripts/map_drive.sh --route orchard` → 四段 `ok=True`，终点回到出生区；
    `scripts/build_map.sh --out maps/orchard --duration 95` → 三棵树干为障碍、走廊为自由区。
12. 宿主机 nav2 容器：`nav2_orchard.yaml` + `maps/orchard.yaml` bringup，
    `scripts/eval_nav2.sh --tasks configs/tasks/orchard_tasks.json` → 5/5 succeeded，
    `dist_to_goal` < 0.3 m、`amcl_err` ≤ 0.3 m（基线 `data/eval_20261111_120320.json`）。

---

## 10. 下一步

- 阶段 3 已完成：`/reset`、固定任务集（`configs/tasks/baseline_tasks.json`）、批量评测（`scripts/eval_nav2.sh`），
  基线 5/5 通过，结果在 `data/eval_baseline.json`。
- 阶段 5 已完成：果园 + Ranger Mini 桥接、4WS 控制、树干碰撞、离线建图，
  `nav2_orchard.yaml` + `orchard_tasks.json` 5/5 通过（`data/eval_20261111_120320.json`）。
- 阶段 4 数据记录（尚未实现）：`/camera/*`、`/cmd_vel`、`/odom`、`/clock` 对齐落盘。
- 阶段 6 算法接入/训练（尚未开始）。
