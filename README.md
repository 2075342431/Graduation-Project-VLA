# nav-platform


视觉导航实验平台。目标：固定的 Isaac 仿真底座 + 可替换的导航算法模块。

**完整基线指南见 [`docs/baseline_guide.md`](docs/baseline_guide.md)**（环境、接口、实时画面、SLAM、Nav2、排错、复现清单）。
**日常命令速查 + 详细教程见 [`docs/操作指令手册.md`](docs/操作指令手册.md)**（起仿真、实时流、开车、建图、Nav2、评测、排错）。
**面向论文的 VLA 导航系统架构见 [`docs/架构规划_VLA导航.md`](docs/架构规划_VLA导航.md)**（场景/数据/模型/安全/评测设计与里程碑）。
**论文算法（VLA/VLN）迁移方法见 [`docs/论文算法移植指南.md`](docs/论文算法移植指南.md)**（可移植性、外部数据、适配层、移植顺序）。
**单相机 VLA 最小闭环见 [`docs/Qwen3-VL-2B基线接入方案.md`](docs/Qwen3-VL-2B基线接入方案.md)**（Qwen3-VL-2B 特征 + 动作头，采集/训练/闭环/评测）；[`docs/VLA最小闭环.md`](docs/VLA最小闭环.md) 保留旧 ResNet18+MiniLM 版的采集协议与评测口径，模型代码已删除。
**模块职责、训练/推理现状与跨场景泛化实验矩阵见 [`docs/架构与泛化路线图.md`](docs/架构与泛化路线图.md)**（规划文档，先验证现有功能再扩展）。
**Qwen3-VL-2B 预训练主干基线的可行性与接入方案见 [`docs/Qwen3-VL-2B基线接入方案.md`](docs/Qwen3-VL-2B基线接入方案.md)**（本机实测：单帧约 55 ms、峰值 4.0 GiB）。

**V4 局部驾驶运行时见 [`docs/V4局部驾驶运行时.md`](docs/V4局部驾驶运行时.md)**（`step(observation, intent, feedback)`、动作块、独立安全 adapter 与离线回放接口；现有单相机 checkpoint 和 ROS topic 保持兼容）。
**V4 Episode 数据契约见 [`docs/V4数据契约.md`](docs/V4数据契约.md)**（采集、特征缓存、训练与回放共用字段校验、坐标/停车标签和缓存身份检查；旧数据可兼容读取）。
**V4 OmniVLA 训练链路见 [`docs/V4数据契约.md`](docs/V4数据契约.md)**（`v4.omnivla.sample.v1`、旧 Episode 显式迁移、按轨迹隔离切分、跨集合泄漏检查和小批量训练入口）。

## 阶段

| 阶段 | 做什么 | 完成标志 | 状态 |
|---|---|---|---|
| 1 | 固定版本，跑小车与场景 | 能遥控，图像与深度正常 | ✅ |
| 2 | 接通一个已有导航基线 | 动作影响下一帧观察，能到达目标 | ✅ |
| 3 | 任务重置与批量评估 | 固定任务集可重复运行，输出逐任务结果 | ✅ 5/5 |
| 4 | 保存数据 | 图像、动作、时间戳、机器人状态对齐 | 规划完成（见架构文档） |
| 5 | 换农业场景 | 作物行、障碍物、碰撞与传感器正常 | ✅ Nav2 5/5 |
| 6 | 接论文算法或训练流程 | 同一任务集比较基线与改进 | Qwen3-VL-2B 闭环已验证：田间连续行驶 45 s / 7.4 m，推理 ~130 ms/帧；果园+田间共 65 条布局轨迹；待多布局/跨场景与参数化 Nav2 基线 |

## 版本（已固定）

以 `env/versions.txt` 为准，当前基线：

| 组件 | 版本 |
|---|---|
| Isaac Sim | 6.0.1-rc.7（官方配套为正式版 6.0.1.0，遇到渲染问题再换） |
| Isaac Lab | 3.0.0（`/workspace/IsaacLab` 源码） |
| Python | 3.12 |
| PyTorch | 2.10.0+cu128（sm_120 / Blackwell 可识别） |
| GPU / 驱动 | RTX 5090 / 595.71.05 |

不要在这个环境里随意 `pip install -U`，升级前先记录到 `env/versions.txt`。

## 快速开始

```bash
cd /workspace/nav-platform

# 0) 首次：镜像资产到本地（约 1 GB）
python3 scripts/fetch_assets.py

# 1) 冒烟测试：自动前进/转向 12 秒，存 RGB、深度、npy
/workspace/IsaacLab/isaaclab.sh -p scripts/step1_teleop.py \
    --headless --enable_cameras --autodrive --duration 12

# 2) 交互遥控（终端里 w/a/s/d，空格等效停车，q 退出）
/workspace/IsaacLab/isaaclab.sh -p scripts/step1_teleop.py \
    --headless --enable_cameras

# 3) 如果要看实时画面（需把容器端口映射出来）
/workspace/IsaacLab/isaaclab.sh -p scripts/step1_teleop.py \
    --enable_cameras --livestream 2
```

输出在 `data/step1_<时间戳>/`：`rgb_*.png`、`depth_*.png`（0-20 m 着色）、`depth_*.npy`（米，float32，超过 100 m 截断）、`run_meta.json`。

出生点在仓库中央走廊 `(-0.46, -8.0)`，朝向 +Y，前方约 26 m 直道；相机挂在 `chassis_link` 上，随车体一起运动。日志每秒打印：仿真时间速度、轮速、PhysX 速度、相机位置、深度 min/med/max。

注意：headless + 640×360 渲染时仿真只跑到墙钟时间的约 0.35×（日志里 `rt` 字段），遥操作会偏慢；这不是物理问题。

## 阶段 2：ROS 2 桥接

用 Isaac Sim 自带的 ROS 2 Jazzy（rclpy + FastDDS + 消息包），**不需要系统装 ROS 2**：

```bash
cd /workspace/nav-platform

# 启动桥接（headless 跑 90 s 仿真时间）
scripts/step2_run.sh --headless --duration 90

# 实时看画面
scripts/step2_run.sh --livestream 2

# 独立验证：收听所有话题，并同时发 15 s 的 cmd_vel
scripts/probe_ros2.sh --duration 25 --drive 15 --v 0.3 --w 0.2
```

| 话题 | 类型 | 频率（仿真时间） | 说明 |
|---|---|---|---|
| `/clock` | rosgraph_msgs/Clock | 60 Hz | 仿真时间，Nav2 需 `use_sim_time:=true` |
| `/odom` | nav_msgs/Odometry | 30 Hz | 真值位姿 `odom -> base_link` |
| `/tf`, `/tf_static` | tf2_msgs/TFMessage | 30 Hz / latched | `odom->base_link`；`base_link->laser`、`base_link->camera_optical_frame` |
| `/scan` | sensor_msgs/LaserScan | 10 Hz | PhysX raycast，360 线，0.15–25 m，安装点 `(0.026, 0, 0.45)`，已过滤自车 |
| `/camera/color/image_raw` | sensor_msgs/Image | 15 Hz | rgb8 640×360 |
| `/camera/depth/image_rect_raw` | sensor_msgs/Image | 15 Hz | 32FC1，米 |
| `/camera/{color,depth}/camera_info` | sensor_msgs/CameraInfo | 15 Hz | fx=fy≈549.75，cx=320，cy=180 |
| `/cmd_vel` | geometry_msgs/Twist | 订阅 | 0.5 s 仿真时间无新指令自动停车 |
| `/reset` | std_srvs/Trigger | 服务 | 瞬移回出生点并清零速度（任务重置） |

实际墙钟频率约为上表 ×0.35（headless 渲染限制）。桥接手动管理 rclpy（`spin_once`），不依赖 ROS 2 Jazzy 系统环境。

Nav2 基线（宿主机 `ros:jazzy` 容器 + Nav2 + SLAM Toolbox 的安装、建图、第一个目标点）见 `docs/nav2_container.md`；参数在 `configs/nav2/`。
自动建图行驶用 `scripts/map_drive.sh`（里程计闭环、按仿真时间计，前向 0.8 m 自动中止）；存图可用 `scripts/save_map.sh`（直接订阅 `/map`，不需要宿主机 Nav2 容器）。
阶段 3 批量评测用 `scripts/eval_nav2.sh --tasks configs/tasks/baseline_tasks.json`（逐任务 `/reset` → 重发 `/initialpose` → `NavigateToPose`）；运行中单独重初始化定位用 `scripts/amcl_reinit.sh`。

## 阶段 5：果园场景（AgileX Ranger Mini 4WS）

场景来自用户提供的 `orchard_package_20261028_101939.zip`，解压在 `assets/orchard/`；
`orchard_nav.usda` 是包装层（禁用原场景自带的 Ranger Mini / 机械臂 / 采摘物理，机器人由桥接重新 spawn）。

```bash
# 果园 + Ranger Mini（脚本自动直行/转弯冒烟，30 s 仿真时间）
scripts/step2_run.sh --robot ranger --autodrive --headless --duration 30

# 实时画面
scripts/step2_run.sh --robot ranger --livestream 2
```

| 项 | 值 |
|---|---|
| 出生点 | `(0.5, 0.5, 0.31)`，朝世界 +X |
| 底盘 | 46 kg，4 轮 4WS（4 转向关节 + 4 轮），轮半径 0.09 m，轴距 0.50 m，轮距 0.39 m |
| 树 | 3 棵，树干在 (2.93 / 5.43 / 7.93, 2.11)，树冠 y 0.59–3.64、冠底 z≈0.87 m |
| 雷达 | 装 base+0.35 m（离地约 0.665 m），只能扫到树干（树冠在头顶上方） |

要点：

- **4WS 控制**：Ranger 是四轮转向底盘，转向锁直 + 差速在原地转几乎转不动（等向摩擦下只有 ~12% 的 w）。
  桥接内置 4WS 逆解（每轮转角 `atan2(w·x, v−w·y)` + 沿轮向轮速）和转向限位 ±117° 的**可行域投影**：
  所需角度超限时沿车身 x 平移 ICR（`v' = w·d`），用 ~5 cm/s 的微小前向漂移换取原地旋转，
  1 s 内约 86% 的 w 能跟踪上。Nav2 侧仍按差速模型（DiffDrive MPPI）配置。
  `|w| < 0.01 rad/s` 按直线处理（微小 w 不做投影，否则 `d=v/w` 会被放大失控）。
- **树干碰撞**：原场景的树只有 z≥1.0 m 的树枝胶囊碰撞体，树干完全没有碰撞（雷达扫不到、车能穿树）。
  桥接启动时补 3 个静态圆柱（`configs/step5_config.py:add_trunk_colliders`，半径 0.10 m、高 2 m、视觉不可见）。
- **建图**：`scripts/map_drive.sh --route orchard`（绕树排走 10.5×4 m 矩形）。
  容器内离线建图工具 `scripts/build_map.sh --out maps/orchard --duration 95`（订阅 `/scan`+`/odom`
  反投影 log-odds，不依赖宿主机 Nav2 容器），已产出 `maps/orchard.pgm|yaml`。
  宿主机 `slam_toolbox` 路线仍可用（参数同 `configs/nav2/mapper_params_online_async.yaml`）。
- **Nav2**：`configs/nav2/nav2_orchard.yaml`（AMCL 初值 `(0.5, 0.5, yaw=0)`，其余同仓库基线）；
  任务集 `configs/tasks/orchard_tasks.json`（5 个任务，`spawn: [0.5, 0.5]`）：
  ```bash
  # 宿主机 nav2 容器内
  ros2 launch nav2_bringup bringup_launch.py use_sim_time:=true \
    map:=/workspace/nav-platform/maps/orchard.yaml \
    params_file:=/workspace/nav-platform/configs/nav2/nav2_orchard.yaml
  # Isaac 容器内批量评测
  scripts/eval_nav2.sh --tasks configs/tasks/orchard_tasks.json
  ```
  基线结果 5/5 succeeded（`data/eval_20261111_120320.json`）：仿真耗时 0–29 s，
  终点误差 ≤ 0.27 m，`amcl_err` ≤ 0.30 m。
- **已知限制**：4WS 倒车弧线与原地旋转受转向限位约束，桥接会投影到最近的可行指令（有损，倒车半径
  小时会被压成近似原地转）；树冠没有碰撞体（树枝胶囊从冠底 0.87 m 起，车顶 ~0.63 m 可从冠下通过）。

## 阶段 6：VLA 最小闭环（单相机 / 果园与田间）

先不追 3B 自动驾驶 VLA。主方法用**冻结的 Qwen3-VL-2B** 提取视觉-语言特征（RGB + 原始指令文本），接轻量动作头输出 10 个局部路点；Nav2 作为专家采示范。完整说明见 [`docs/Qwen3-VL-2B基线接入方案.md`](docs/Qwen3-VL-2B基线接入方案.md) 与 [`docs/架构与泛化路线图.md`](docs/架构与泛化路线图.md)。

```bash
# 前置：桥接运行；宿主机 Nav2 bringup 用 maps/orchard.yaml
# 1) 采集（6 任务 × 5 轮；连续任务 + 目标抖动）
scripts/collect_episodes.sh --tasks configs/tasks/orchard_approach.json \
  --out data/episodes/orchard --repeat 5 --continuous --goal-jitter 0.15

# 2) 离线缓存 Qwen3-VL-2B 特征（一次性，约 10 fps；不需要场景/ROS）
scripts/extract_vlm_features.sh --data data/episodes

# 3) 训练轻量动作头（只读特征缓存）
scripts/train_vla_qwen.sh --data data/episodes/orchard --episodes-root data/episodes \
  --out runs/vla_qwen_orchard --epochs 30

# 4) 评测：停掉 Nav2，桥接保持运行；ROS_DOMAIN_ID 必须与桥接一致
ROS_DOMAIN_ID=43 scripts/vla_policy_qwen.sh --ckpt runs/vla_qwen_orchard/best.pt --verbose
ROS_DOMAIN_ID=43 scripts/eval_vla.sh --tasks configs/tasks/orchard_approach.json
```

输入是单前视 RGB + 指令原文，输出 10 个 0.5 s 间隔的路点 + 停车概率 + (v,ω)。旧的 ResNet18 + MiniLM 基线已删除（git 历史可查）；`vla/autovla/` 的 Ranger 码本仍保留，作为后续离散动作头替换位。

## 远程运行说明

实时看画面用 Isaac Sim WebRTC Streaming Client（原生客户端），服务端启动：

```bash
scripts/step2_run.sh --livestream 2 --kit_args \
  "--/app/window/width=1280 --/app/window/height=720 \
   --/exts/omni.kit.livestream.app/primaryStream/publicIp=<宿主机/Tailscale IP>"
```

客户端填：Server = IP（**不要带端口**），Signal 49100，Stream 47998，Resolution 1280×720
（8210/8211 是 Docker Compose web viewer 的端口，Isaac Sim 6 的原生流不监听）。

已知坑：客户端分辨率必须与服务端 `--/app/window/width/height` 一致。实测窗口设 1920×1080 时
StreamSDK 在启动阶段就报 `800b0000 [NVST_R_GENERIC_ERROR] Failed to create video stream 0`；
1280×720 正常（原生客户端实际请求的就是 1280×720）。动态缩放默认关闭，改窗口大小需重启服务端。
没有流时用 headless + 落盘图像兜底。

### 黑屏根因与修复（NVENC 多卡容器 bug）

驱动 ≥570 在多卡宿主机 + 只挂单卡的容器里，NVENC 初始化会向内核 RM 要**宿主机全部 GPU**
（`NV0000_CTRL_CMD_GPU_GET_ATTACHED_IDS`，RM control 0x0201），然后对容器里不存在的
`/dev/nvidia1-3` 做 peer-init，失败后返回 `NV_ENC_ERR_UNSUPPORTED_DEVICE`，WebRTC 因此黑屏。
日志特征：

```
[NvEnc12VideoEncoder] Open encoding session result: NV_ENC_ERR_UNSUPPORTED_DEVICE.
[VideoPipeline] Failed to start: Failed to start the video encoder.
```

与分辨率、X11、代理、缺库都无关（本机 4× RTX 5090，容器只挂 `/dev/nvidia0`）。

修复：`tools/nvenc_fix/` 下自写的 LD_PRELOAD 垫片 `libnvidia_gpu_filter.so`
（源码 `nvidia_gpu_filter.c`，只把 RM 返回的 GPU 列表裁成容器里真实存在的 `/dev/nvidiaN`，
映射经 `gpuId` 里的 PCI bus → `/proc/driver/nvidia/gpus/*/information` 的 Device Minor）。
`scripts/step2_run.sh` 检测到该 `.so` 时会自动 `LD_PRELOAD`。调试验证：

```bash
cd tools/nvenc_fix
# nvenc_probe 需要 CUDA 头（可用 /isaac-sim/extscache/omni.rtx.spg-*/deps/cuda/include）
# 和 FFmpeg nv-codec-headers 的 nvEncodeAPI.h（n12.2.72.0，驱动 595 不支持 13.x 头）
./nvenc_probe                                          # -> 2 UNSUPPORTED_DEVICE
LD_PRELOAD=$PWD/libnvidia_gpu_filter.so ./nvenc_probe  # -> 0 SUCCESS
```

## 目录

```
configs/      场景与车辆参数（step1_config.py、step2_config.py、scene.py）；configs/nav2/ 为 Nav2 与 SLAM 参数
scripts/      fetch_assets.py、step1_teleop.py、step2_ros2_bridge.py + step2_run.sh、ros2_probe.py + probe_ros2.sh、map_drive.py + map_drive.sh、save_map.py + save_map.sh、eval_nav2.py + eval_nav2.sh、nav2_goal.py + nav2_goal.sh、amcl_reinit.py + amcl_reinit.sh
tools/        nvenc_fix/（NVENC 多卡容器 bug 的 LD_PRELOAD 垫片与验证探针）
docs/         baseline_guide.md（完整基线指南）、操作指令手册.md（命令速查与详细教程）、nav2_container.md（Nav2 容器安装、建图、发目标点）、架构规划_VLA导航.md（系统架构与里程碑）、论文算法移植指南.md（VLA/VLN 迁移方法）、VLA最小闭环.md（单相机 VLA 采集/训练/闭环评测）、架构与泛化路线图.md（模块职责、训练/推理现状、跨场景泛化与扩展优先级）、Qwen3-VL-2B基线接入方案.md（预训练主干接入与实测）
maps/         SLAM 地图输出（warehouse.yaml/pgm）
assets/mirror/  本地镜像的 Isaac 资产
data/         运行输出（图像、深度、meta）
logs/         运行日志
env/          版本快照
```

## 已知限制

- V4 四相机采集：`scripts/collect_episodes.py --four-cameras` 会同时订阅前视和左/右/后三路 `/camera/{name}/color/image_raw`，按仿真时间戳对齐并写入 `camera_{name}_jpeg/valid`。当前 OmniVLA 适配器仍只消费 `current_front` 与 `target_front`，左右后作为契约保留数据。2026-12-18 已在远端 V8 A 场景完成 29 帧四相机短采和 1 步 OmniVLA 冒烟；该短轨迹状态为 timeout，仅验证接口。

- 容器网络走 `127.0.0.1:7891` 代理，Kit 的 omni.client 不认这个代理，**任何远程 USD 都会挂起**。所以资产必须走本地镜像（`scripts/fetch_assets.py`）。
- 传感器/相机必须挂在刚体 prim（`chassis_link`）下；挂到 articulation 根 prim（`/NovaCarter`）会得到静止视角。
- headless 下必须给 `SimulationCfg` 设 `enable_scene_query_support=True`（默认 False，GUI 下才会强制打开），否则 PhysX raycast 永远返回空，`/scan` 全是 inf。
- `robot.data.root_pose_w` 的四元数实测顺序是 `(x, y, z, w)`，直接给 ROS 用，不需要重排。
- 给 ROS 2 消息字段赋值必须用原生 `float`；numpy 标量会让 geometry_msgs 的 C 扩展断言崩溃。
- Nova Carter 的轮半径 0.14 m、轮距 0.4132 m（drive 轮在 USD 里 y=±0.2066 m，caster 是被动轮）。轮距用错会让转向速度整体偏 1.4 倍，表现为 Nav2 原地打转、报成功却走偏；桥接只给 `joint_wheel_left/right` 下发速度，别把 `joint_caster_*` 也算进去。轮子执行器阻尼用 1e6 保持 USD 原厂的紧跟踪。
- 当前 Isaac Sim 是 RC 构建；若出现黑屏、相机不出图、渲染异常，换成正式版 `6.0.1.0` 即可，IsaacLab 3.0 不需要动。

### V4 当前进度（2026-12-18）

已完成 V8 A 三条不同通道的四相机成功专家采集，并按 `v4.episode.v1` 导出 12/6 训练验证样本。真实 OmniVLA LoRA 训练 2 轮，验证 L1 为 0.7094 → 0.7031。该结果属于同一布局的轨迹隔离工程冒烟，不能作为跨布局泛化结论。采集器已对 ROS publisher context 失效增加失败留痕和进程级恢复入口。

### 2026-12-21：V4 大规模采集与受控训练

200 回合采集与冻结数据已形成。使用 3,644 个 A 训练窗和 514 个 B 验证窗完成 4,000 步全量适配实验，均衡 A（2,031 窗）对照也完成 4,000 步。B 最佳验证 L1 分别为 0.2514 与 0.2380。训练仅作离线验证；C / 05 闭环尚未评估。详见[回放与质量评估报告](file:///home/kk/桌面/nav-vla/回放/V4大规模采集与质量评估/index.html)和[项目报告索引](file:///home/kk/桌面/nav-vla/项目报告索引.html)。
