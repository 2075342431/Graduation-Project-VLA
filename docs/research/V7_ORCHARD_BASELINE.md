# V7 果园导航基线

V7 场景基线使用 `Agri_VLN_IsaacSim_V7(1).zip` 里的平地布局 `Orchard_A.usda`。A 属于 V7 训练划分。当前接入精修果园 V2 的 T1 通道跟随与停稳判定，生成五条 24 m 行间任务，正向沿世界坐标 +Y。场景默认出生点为 `(0, -14)`，T1 通过回合重置进入各自行间起点。

场景适配器保留 V7 的地面、作物、地标和光照，沿用项目的 PhysX Ranger Mini、前视 RGB/深度、雷达和 ROS 2 桥接。USD 引用层会关闭附件自带的两台展示车及 PhysicsScene。适配器从 54 株苹果树实例的坐标生成树干碰撞体，将树干与路边障碍箱纳入接触遥测。原有其他碰撞体继续由 PhysX 处理。

## 准备场景

在容器 `/workspace/nav-platform` 中执行。把附件里的 `Agri_VLN_V7/scenes/` 和 `Agri_VLN_V7/layouts.json` 按原目录结构放在 `assets/agri_vln_v7/source/`。场景、场景依赖和运行产物保存在本机。原始附件 SHA-256 为 `ec311a71616cbec5a9011260a06a3f1eb4ab9668bfcf4b8a100c2426ddb9d435`。

```bash
cd /workspace/nav-platform
/isaac-sim/python.sh scripts/prepare_v7_baseline.py
```

该命令生成 `assets/agri_vln_v7/orchard_a/{scene.usd,metadata.json,tasks.json}`。任务文件与元数据绑定同一场景 ID。生成器拒绝覆盖已有输出目录。

## 复现 T1 中心线基线

批量验证时在同一空闲 ROS 域分别启动桥接和采集，避免与现有桥接连接。示例中的域号 196 用于首次验证。

```bash
ROS_DOMAIN_ID=196 scripts/step2_run.sh --robot ranger --headless \
  --scene-dir assets/agri_vln_v7/orchard_a
```

```bash
umask 022
out=$(python3 scripts/new_experiment_dir.py v7_orchard_a_baseline_)
ROS_DOMAIN_ID=196 scripts/collect_episodes.sh --expert centerline --fps 3 --speed 0.50 \
  --tasks assets/agri_vln_v7/orchard_a/tasks.json --task-name v7_a_lane_03_follow \
  --out "$out/collection"
```

需要看画面时，按仓库的 WebRTC 启动命令传入同一 `--scene-dir`。训练、验证和留出的成绩分别记录各自的场景 ID 和协议。V7 原生的灌溉站与物资棚顺序、路口选择和装卸区停车任务须用随包的多阶段评分另行评测。

## 2026-12-03 验证记录

在 `act` 的 `isaac-sim-601` 容器中完成 `v7_a_lane_03_follow` 中心线专家回合。场景 ID 为 `agri_vln_v7_orchard_A_t1_a64638275f47`。仿真用时 53.3 秒，保存 161 帧 640×360 RGB、360 线雷达及同步里程计。终点误差 0.084 m，平均绝对横向误差 0.050 m，接触遥测未记录树干或路边障碍箱碰撞。精修果园 V2 的七项已有回归通过。

原始日志和 HDF5 位于 `/workspace/nav-platform/data/qa/v7_orchard_a_baseline_xYHzqsSN/`，逐回合记录见 `collection/summary.json`。当前验证规模为中央车道的一条训练回合，Nav2、学习策略和其他车道待分别评测。

## 2026-12-03 单地标停靠

[任务配置](../../configs/tasks/research/v7_a_supply_park_v1.json)绑定上述场景 ID 和世界坐标系。目标为 `/World/Supply` 下的蓝顶棚体，中心为 `(11.85, 4.69)`。Ranger 从南侧地头 `(2.0, -9.0, 0°)` 朝东起步，转入最东果行，停于棚西侧行内的工程停靠区，中心为 `(9.25, 4.40, 90°)`。

几何检查覆盖约 19.9 m 的参考路线。起点的棚体最近方位角为 47.5°，前向相机水平半视角为 30.2°。实拍首帧未见棚体，约 31 仿真秒的关键帧可见蓝顶与货箱。棚体和同一 USD 节点下的路牌、路桩分别核验，碰撞净空检查包含沿线的路桩。

中心线专家以 0.40 m/s 巡航设定完成一次闭环停车，保存 219 帧，耗时 58.1 仿真秒。末端误差 0.162 m、航向误差 7.3°，连续停稳观测 2.067 s。沿途有效雷达最小距离 1.25 m，桥接接触遥测未报告受监控障碍接触。该回合使用手工参考路线和仿真位姿，V7 专用 Nav2 地图、定位与导航另行验收。

在隔离 ROS 域启动上述 V7 桥接后运行。

```bash
umask 022
out=$(python3 scripts/new_experiment_dir.py v7_a_supply_park_)
ROS_DOMAIN_ID=197 scripts/collect_episodes.sh --expert centerline --fps 4 --speed 0.40 \
  --tasks configs/tasks/research/v7_a_supply_park_v1.json \
  --task-name v7_a_supply_park_v1 --out "$out/collection"
```

原始记录位于 `/workspace/nav-platform/data/qa/v7_a_supply_park_9tvo6whv/`。其中 `geometry.json` 为坐标与通行检查，`episode_metrics.json` 为停车结果，`collection/` 为同步 RGB、雷达和里程计，`v7-a-supply-parking.html` 为可离线播放的 56 帧回放。

## 2026-12-03 Nav2 到达与停稳

复用蓝顶物资棚任务的起点和终点。工程先验地图用上一轮测绘回合中的 218 帧雷达和仿真真值里程计反投影，场景原始道路范围约束通行区域，未观测格保持未知。栅格分辨率为 0.05 m。地图覆盖果行主区及地头的已观测部分。AMCL 在已知起点初始化，运行期间根据雷达和里程计估计地图位姿。真值里程计另用于闭环验收。

NavFn 在代价地图上规划，Regulated Pure Pursuit 负责跟踪。评测仅向 Nav2 提交任务终点。全局代价地图按 0.45 m 机器人半径检查并膨胀未知边界，局部避障使用在线雷达。首次配置已到达并停稳，实测轨迹在果行入口经过若干未知栅格。加入边界膨胀后复跑，首次全局路径中心距非自由格最小 0.70 m，实测轨迹中心最小 0.71 m，本轮实测轨迹中心均处于已知自由格。

保守配置通过一条完整的独立闭环。Nav2 导航耗时 47.7 仿真秒，里程计路径长 18.51 m，终点误差 0.150 m、航向误差 9.1°，连续停稳 2.50 s。有效雷达最小距离 1.20 m，受监控障碍接触为 0。AMCL 与同时间真值位姿的平面误差中位数为 0.044 m。

### 复现命令

从 Isaac 容器的 `/workspace/nav-platform` 生成地图与启动参数。使用与实测相同的测绘数据。

```bash
umask 022
out=$(python3 scripts/new_experiment_dir.py v7_a_nav2_park_)
survey=data/qa/v7_a_supply_park_9tvo6whv/collection/v7_a_supply_park_v1_20261203_202518.h5
/isaac-sim/python.sh scripts/research/v7_nav2/prepare.py --survey "$survey" --out "$out"
printf '%s\n' "$out"
```

在同一隔离域分别启动 V7 桥接和 Nav2。在 Nav2 容器中将 `out` 设为上一步打印的绝对路径。

```bash
# Isaac 容器
ROS_DOMAIN_ID=198 scripts/step2_run.sh --robot ranger --headless \
  --scene-dir assets/agri_vln_v7/orchard_a
```

```bash
# nav2-x11 容器
source /opt/ros/jazzy/setup.bash
export ROS_DOMAIN_ID=198 FASTDDS_BUILTIN_TRANSPORTS=UDPv4
ros2 launch nav2_bringup bringup_launch.py use_sim_time:=true use_composition:=False \
  map:="$out/v7_orchard_a.yaml" params_file:="$out/nav2_v7_orchard.yaml"
```

在 Isaac 容器的新终端加载 ROS 环境并运行评测。评测会确认重置后的新鲜传感器数据及 Nav2 生命周期，再发出停车目标。

```bash
source /isaac-sim/setup_ros_env.sh
export ROS_DOMAIN_ID=198 FASTDDS_BUILTIN_TRANSPORTS=UDPv4
export PYTHONPATH="/isaac-sim/exts/isaacsim.ros2.core/jazzy/rclpy:${PYTHONPATH:-}"
/isaac-sim/python.sh scripts/research/v7_nav2/evaluate.py --out "$out/attempt"
```

最终实测位于 `/workspace/nav-platform/data/qa/v7_a_nav2_park_lexeuhva/attempt_04/`。`nav2_plans.json` 为规划器实际发出的路径，`nav2_metrics.json` 为到达与停车分项指标，`route_metrics.json` 为地图净空对照，`amcl_trace.json` 为定位输出，`collection/` 为同步 RGB、雷达和里程计，`v7-a-nav2-parking.html` 为离线回放。实验地图与最终参数位于 `/workspace/nav-platform/data/qa/v7_a_nav2_park_lexeuhva/conservative/`。

## 2026-12-03 空图自主探索与空间观测

旧版场景历史回合。后续审计发现 5 次行中穿越种植带，数据归入探索链路诊断。复现本节时，桥接使用原 `orchard_a`，探索脚本显式传入 `--config configs/tasks/research/v7_a_exploration_v1.json`。

[外部作业边界](../../configs/tasks/research/v7_a_exploration_v1.json)限定 V7 A 主果园和南侧入口附近，纵向与横向边界分别为 `y∈[-15,22.5]` 和 `x∈[-11,11]` 米。SLAM Toolbox 从空图订阅实时雷达与里程计。为缓解单次扫描的离散角束间隙，在线规划栅格把相邻束的较短量程内区域加入自由证据，按 SLAM 位姿累积，并保留 SLAM 的占据障碍。原始 SLAM 栅格同步归档。

自主选点考虑已知自由连通区域、障碍净空、周围未知栅格和到已访问视点的距离。Nav2 接收选出的目标，规划并执行。此前的停靠工程地图、手画中心线和地标停靠点均未作为探索器输入。仿真里程计参与 SLAM 运动估计，V7 的原始果行坐标仅用于事后核对穿行范围。

本轮运行 300.5 仿真秒，走行 107.62 m，发出 18 个自主导航目标，实际到达 16 处。规划器未能到达的目标有 1 个。结束条件为达到仿真时间预算并取消在途目标，受监控障碍接触 0 次。融合地图的已知栅格从首帧激光增量后的 28.8% 增至 99.98%，原始 SLAM 已知栅格为 91.5%，融合地图仍有 0.17 m² 未知。有效栅格包括观测到的自由格和占据格。

按原始场景五条果行的 1 m 分段核对实际经过范围，总计 24.2%。1 号行 0/24、2 号行 5/24、3 号行 4/24、4 号行 9/24、5 号行 11/24。栅格观测覆盖和车体经过范围分别统计。漏扫区域及未经过的分段记录在 `coverage.json` 与最终地图中。

第一版空间观测保存 601 帧相机图像，连同 360 线雷达、图像与雷达时间戳、地图中的车体位置和朝向以及对应地图版本。原始记录共有 367 版栅格。图像与雷达最大对齐差为 0.000 s。在 1 m 位置格上有 3 个格包含相差至少 120° 的观测。该角度统计仅用于检查视角多样性，地标身份、文字标签和视觉向量由后续任务验证。

### 复现命令

在 Isaac 容器从同一 V7 A 场景启动桥接，以 2 Hz 仿真频率保存相机观测。在同一空闲 ROS 域启动在线 SLAM 与 Nav2。

```bash
# Isaac 容器，准备参数
umask 022
out=$(python3 scripts/new_experiment_dir.py v7_a_empty_explore_)
/isaac-sim/python.sh scripts/research/v7_exploration/prepare.py --out "$out/params"

# Isaac 容器，独立终端
ROS_DOMAIN_ID=199 scripts/step2_run.sh --robot ranger --headless --headless-sparse-camera \
  --scene-dir assets/agri_vln_v7/orchard_a
```

在 `nav2-x11` 容器的两个终端分别运行 SLAM 与 Nav2。先将各终端的 `out` 设为上一步的容器内绝对运行目录，并加载 `/opt/ros/jazzy/setup.bash`。

```bash
export ROS_DOMAIN_ID=199 FASTDDS_BUILTIN_TRANSPORTS=UDPv4
ros2 launch slam_toolbox online_async_launch.py use_sim_time:=true \
  slam_params_file:="$out/params/slam_v7_exploration.yaml"
```

```bash
export ROS_DOMAIN_ID=199 FASTDDS_BUILTIN_TRANSPORTS=UDPv4
ros2 launch nav2_bringup navigation_launch.py use_sim_time:=true use_composition:=False \
  params_file:="$out/params/nav2_v7_exploration.yaml"
```

在 Isaac 容器的另一个终端启动探索并生成报告。将该终端的 `out` 设为同一个绝对目录。

```bash
source /isaac-sim/setup_ros_env.sh
export PYTHONPATH="/isaac-sim/exts/isaacsim.ros2.core/jazzy/rclpy:${PYTHONPATH:-}"
export ROS_DOMAIN_ID=199 FASTDDS_BUILTIN_TRANSPORTS=UDPv4
/isaac-sim/python.sh scripts/research/v7_exploration/explore.py --out "$out/exploration" \
  --config configs/tasks/research/v7_a_exploration_v1.json
/isaac-sim/python.sh scripts/research/v7_exploration/report.py --out "$out/exploration"
```

本轮实测位于 `/workspace/nav-platform/data/qa/v7_a_empty_explore_32tvtzoe/attempt_04/`。其中 `memory.h5` 是原始空间观测，`maps/` 保存逐版原始 SLAM 与融合栅格，`exploration_survey_map.yaml` 为融合地图入口，`slam_observed_map.yaml` 为原始 SLAM 栅格入口，`slam_posegraph.posegraph` 和 `slam_posegraph.data` 为 SLAM 原生图，`coverage.json` 为覆盖与漏扫，`exploration.jsonl` 为目标选择和运行记录，`v7-a-exploration.html` 为可离线回放。


## 2026-12-03 跨行约束复测

旧场景 `/World/FieldDetails/Structures` 中的 `rail_mesh`、`steel_mesh` 和 `pipe_mesh` 只有材质绑定，缺少 `PhysicsCollisionAPI`。原包的脚本协议另用可通行路面几何判定越界。接入后的 PhysX 版保留了原始显示几何、树干代理和原生路边障碍，种植带缺少连续阻挡。旧回合有 5 次穿越种植带中线，第 1 次约在 50.7 s、世界坐标 `(-3.10, 10.18)`。旧回放的零接触仅对应其受监控碰撞体。

当前 Ranger 的 2D 雷达扫描面约在地面上方 0.66 m。灌溉管中心高约 0.13 m，最低一道围栏横线高约 0.72 m。碰撞属性与扫描高度是两项独立核对。该桥接用 PhysX 水平射线生成 `/scan`。

新版独立场景 `orchard_a_row_guarded` 在六条种植带生成连续静态碰撞代理，代理高 0.90 m，沿工作段布置，南北地头留通行开口。新版维持相同的场景外观，碰撞代理也参与雷达和接触遥测。以后空图探索默认使用 [修正版任务](../../configs/tasks/research/v7_a_exploration_row_guarded_v2.json)，桥接使用 `--scene-dir assets/agri_vln_v7/orchard_a_row_guarded`。

- **行中阻挡。** 从 `(5.15, 7.68)` 向东直开，修正版 2D 雷达在约 0.95 m 处测到种植带。实际车体中心停在 `x=5.77` m，种植带边缘在 `x=6.10` m。物理接触遥测有触发。
- **地头通行。** 从 `(5.15, 20.0)` 向东到达 `x=9.27` m，受监控障碍接触为零。
- **Nav2 规划。** 使用隔离测试中多处位姿的实测 2D 雷达生成占据栅格。请求从 `(5.15, 7.68)` 去 `(9.25, 7.68)`，NavFn 规划 24.30 m，在北地头 `y=18.29` m 换行。路径按 2.5 cm 采样，种植带内样本为零。

在 Isaac 容器运行 `/isaac-sim/python.sh scripts/prepare_v7_baseline.py --row-guards` 生成独立场景。运行 [跨行复测脚本](../../scripts/research/v7_exploration/check_row_guards.py) 可记录 PhysX 与雷达实测，使用 `--plan-only` 请求正在运行的 Nav2 生成路径。复测产物位于 `/workspace/nav-platform/data/qa/v7_a_row_guard_check_5by0lj33/`。旧探索的穿越审计记录在 `/workspace/nav-platform/data/qa/v7_a_empty_explore_32tvtzoe/attempt_04/traversability_audit.json`。

## 2026-12-03 围栏修正版三维雷达重扫

继续使用 `orchard_a_row_guarded` 的六条连续种植带碰撞代理，南北地头开放。桥接新增可选的 16 线 PhysX 模拟 LiDAR，仰角范围为 −24° 至 +35°。同一次扫描中的 0° 通道提供水平 `LaserScan`，多高度回波作为 `PointCloud2` 以 6 Hz 发布至 `/lidar/points`。Nav2 体素层订阅 2D 扫描和三维点云，在线 SLAM 沿用水平通道。每个相机关键帧保存对应点云及传感器在地图坐标系中的完整位姿。控制器启动日志实测订阅了两个输入。

本轮仅以外部边界启动空图探索。目标排序使用在线可通行栅格的路径距离和视点新颖度。果行和种植带的位置用于事后评估。实测运行 420.6 仿真秒，走行 176.06 m，自主到达 37 处。越出外部范围、行中跨越种植带中线和受监控障碍接触均为 0。果行实际经过的 1 m 分段为 1 号行 24/24、2 号行 24/24、3 号行 24/24、4 号行 24/24、5 号行 24/24，总计 100.0%。

除去种植带后的区域已知栅格比例为 99.1%。含种植带的融合与原始 SLAM 栅格已知比例分别为 72.7% 和 65.9%。连续碰撞代理会遮挡种植带内部，该区域的未知栅格与车体穿行覆盖分开计量。

首版修正版空间记忆有 842 帧相机和点云配对观测、1,118,076 个原始点。将同步回波转换到 SLAM 地图坐标系，得到 20,588 个地面以上 0.10 m 回波体素。体素产物表示确认返回的空间点，二维栅格另行保存。

使用与空图探索相同的三终端启动方式，准备参数时加 `--lidar-3d`，启动桥接时加 `--lidar-3d` 并使用修正版场景。ROS 域为 200，复现时可替换为任意空闲域。

```bash
/isaac-sim/python.sh scripts/research/v7_exploration/prepare.py --lidar-3d --out "$out/params"
ROS_DOMAIN_ID=200 scripts/step2_run.sh --robot ranger --headless --headless-sparse-camera \
  --lidar-3d --scene-dir assets/agri_vln_v7/orchard_a_row_guarded
```

在已加载 Isaac ROS 环境的终端启动探索与报告生成。

```bash
/isaac-sim/python.sh scripts/research/v7_exploration/explore.py \
  --config configs/tasks/research/v7_a_exploration_row_guarded_3d.json --out "$out/exploration"
/isaac-sim/python.sh scripts/research/v7_exploration/report.py --out "$out/exploration"
```

本次运行位于 `/workspace/nav-platform/data/qa/v7_a_guarded_3d_explore_sfap5tf1/exploration/`。`memory.h5` 保存对齐的 RGB、水平扫描和三维点云，`lidar_3d_return_voxels.npz` 是地图坐标系中的三维回波体素，`coverage.json` 记录覆盖和跨行审计，`v7-a-exploration.html` 是带点云图的离线回放。

## 2026-12-03 文本召回与图像匹配对照

使用围栏修正版三维雷达重扫的 842 帧作为参考记忆。每条索引关联场景版本、仿真时间、地图版本、地图位姿、RGB 帧和 2048 维图像向量。同一地标可以对应多个位置与朝向。原始档案中保留对应激光扫描和三维点云。图像向量取自冻结的 Qwen3-VL-2B-Instruct 视觉塔，对图像 token 做均值池化和 L2 归一化。模型描述另行生成。人工核对 22 张地标参考图，关联北侧红谷仓、红色灌溉罐和蓝顶物资棚的词条与描述。

新录 25 个短回合、171 帧。使用完整回合作为划分单位，每回合固定取中间帧。6 个独立回合仅用来校准确认阈值，包含 3 个目标视角和 3 个无可确认索引地标的视角。另有 9 个地标测试回合和 10 个果行测试回合，五条果行各测一条向北和一条向南的观测。参考集与新采集图像的 JPEG 哈希无重合。果行对照的候选来自参考轨迹与场景通道边界，实验位姿使用刚性对齐到参考 SLAM 地图的仿真里程计。

| 对照 | 结果 |
| --- | --- |
| 人工核对词条 | 唯一目标召回 9/10，歧义候选完整 2/2，未索引目标拒绝 2/2。漏掉词表外的「粮食仓库」。 |
| 模型原始图像描述 | 使用同一词表，唯一目标召回 3/10，歧义候选完整 1/2，未索引目标拒绝 2/2。果行类使用共有词条。 |
| 纯图像与文字候选＋图像 | 本轮两者结果相同。有目标排名第一 6/6，通过阈值并确认正确 4/6，无目标拒绝 1/3。 |
| 文字候选＋图像＋位姿 | 有目标排名第一 5/6，通过阈值并确认正确 3/6，无目标拒绝 3/3。灌溉罐的反向查询排到谷仓后面，最终被拒绝。 |
| 相似果行 | 纯图像正确 7/10，向北 3/5、向南 4/5。仅位姿与图像＋位姿均为 10/10。 |

结果适用于同一场景与本批新视角。纯视觉在整幅画面相似时容易误确认。位姿先验在本批果行足够区分路线，加入相似度对当前位姿基线未体现增益。地标先验使用历史相机取景位姿，新方向离历史取景点较远时会降低得分。两组漏确认说明下一轮闭环需要保留未确认状态，实际导航到达与现场视觉确认分别计量。

### 复现命令

配置见 [V7 A 检索对照](../../configs/tasks/research/v7_a_memory_retrieval_v1.json)。在 Isaac 容器用空闲 ROS 域启动围栏修正版的桥接，采集终端使用同一 ROS 域。

```bash
ROS_DOMAIN_ID=201 FASTDDS_BUILTIN_TRANSPORTS=UDPv4 \
  scripts/step2_run.sh --robot ranger --headless --headless-sparse-camera \
  --scene-dir assets/agri_vln_v7/orchard_a_row_guarded
```

```bash
source /isaac-sim/setup_ros_env.sh
export PYTHONPATH="/isaac-sim/exts/isaacsim.ros2.core/jazzy/rclpy:${PYTHONPATH:-}"
export ROS_DOMAIN_ID=201 FASTDDS_BUILTIN_TRANSPORTS=UDPv4
out=$(python3 scripts/new_experiment_dir.py v7_a_memory_retrieval_)
ref=data/qa/v7_a_guarded_3d_explore_sfap5tf1/exploration/memory.h5
/isaac-sim/python.sh scripts/research/v7_retrieval/capture.py --out "$out"
/isaac-sim/python.sh scripts/research/v7_retrieval/encode.py \
  --source "$ref" --out "$out/reference_embeddings.npz" --caption-reference
/isaac-sim/python.sh scripts/research/v7_retrieval/encode.py \
  --source "$out/holdout.h5" --out "$out/holdout_embeddings.npz"
/isaac-sim/python.sh scripts/research/v7_retrieval/evaluate.py --reference "$ref" --out "$out"
/isaac-sim/python.sh scripts/research/v7_retrieval/report.py --reference "$ref" --out "$out"
```

本轮实测位于 `/workspace/nav-platform/data/qa/v7_a_memory_retrieval_b7p9iy1l/`。其中 `memory_index.jsonl` 关联参考帧、向量、文本和位姿，`holdout.h5` 保存新采集数据，`retrieval_results.json` 保存逐例和汇总指标，`v7-memory-retrieval-review.html` 为可离线查看的对照报告。

## 2026-12-04 DeepSeek 单地标闭环

使用围栏修正版、三维重扫生成的原始 SLAM 占据图和第 4 项的冻结记忆。由可复现的 [单地标调度配置](../../configs/tasks/research/v7_a_agent_park_v1.json) 注册三处候选地标。只有蓝顶物资棚关联已验收的工程停靠区。用停车夹具的起终点和附近历史观测局部配准得到地图坐标，误差验收仍参照原世界坐标，因此可以与前序停车对照比较。实时定位由 AMCL 根据雷达与里程计完成，NavFn 规划，Regulated Pure Pursuit 跟踪。局部 Nav2 代价地图订阅水平扫描与三维点云。

固定目标直接检索「蓝顶物资棚」。自然语言回合用 DeepSeek Flash 将「把车稳稳靠在那个堆着货箱的蓝色棚旁」解析为单目标停靠、本地检索词「蓝顶物资棚」。项目用与第 4 项相同的编码器核对实时 RGB，余弦阈值沿用独立校准组的 0.989497。候选必须是图像相似度最高的地标，实时 AMCL 位姿与匹配参考帧的距离不超过 3 m，朝向差不超过 50°，连续三帧通过才确认。任务要求正确目标、行驶中视觉确认、到达和停稳均有证据。仿真真值里程计参与停车验收，不参与实时视觉核对。

| 回合 | 首次视觉确认（自录制起） | Nav2 耗时 | 世界坐标终点误差 | 连续停稳 | 受监控障碍接触 |
| --- | --- | --- | --- | --- | --- |
| 固定目标 | 21.0 s | 48.8 s | 0.042 m | 2.20 s | 0 |
| DeepSeek 自然语言 | 21.5 s | 48.1 s | 0.081 m | 2.37 s | 0 |

两次闭环均从任务起点重新开始，使用同一 V7 布局和同一停靠区。用同一句「就停到右边那个设施旁」做两组无动作方向对照，南侧朝北选择蓝顶物资棚，北侧朝南选择红色灌溉罐。泛指「一个设施」进入澄清，白色温室没有索引候选，含先后任务的指令在当前单地标范围外。灌溉罐暂无经过验证的停靠区。方向对照使用预设地图位姿，作为解析和参照系的证据。

### 复现命令

在共享工作区生成启动配置。选用空闲 ROS 域，分别运行 Isaac Bridge、Nav2 和任务入口。实测用域 202。

```bash
umask 022
out=$(python3 scripts/new_experiment_dir.py v7_a_agent_park_)
/isaac-sim/python.sh scripts/research/v7_agent/prepare.py --out "$out"
export ROS_DOMAIN_ID=202 FASTDDS_BUILTIN_TRANSPORTS=UDPv4
scripts/step2_run.sh --robot ranger --headless --headless-sparse-camera \
  --lidar-3d --scene-dir assets/agri_vln_v7/orchard_a_row_guarded
```

```bash
# nav2-x11，out 为上一步创建的绝对路径
source /opt/ros/jazzy/setup.bash
export ROS_DOMAIN_ID=202 FASTDDS_BUILTIN_TRANSPORTS=UDPv4
mapfile=$(python3 -c 'import json,sys;print(json.load(open(sys.argv[1]))["map"])' "$out/navigation.json")
ros2 launch nav2_bringup bringup_launch.py use_sim_time:=true use_composition:=False \
  map:="$mapfile" params_file:="$out/nav2_agent.yaml"
```

在 Isaac 容器使用相同的 `out`。通过环境变量 `DEEPSEEK_API_KEY` 提供凭据。执行入口可用 `--plan-only --pose-map X Y YAW` 复现无动作方向对照，`YAW` 为弧度。DeepSeek 结构化响应见 [JSON Output 接口](https://api-docs.deepseek.com/guides/json_mode/)。

```bash
source /isaac-sim/setup_ros_env.sh
export PYTHONPATH="/isaac-sim/exts/isaacsim.ros2.core/jazzy/rclpy:${PYTHONPATH:-}"
export ROS_DOMAIN_ID=202 FASTDDS_BUILTIN_TRANSPORTS=UDPv4
/isaac-sim/python.sh scripts/research/v7_agent/run.py --target supply \
  --setup "$out" --out "$out/direct"
/isaac-sim/python.sh scripts/research/v7_agent/run.py \
  --instruction '把车稳稳靠在那个堆着货箱的蓝色棚旁。' --setup "$out" --out "$out/language"
/isaac-sim/python.sh scripts/research/v7_agent/report.py --out "$out" --direct direct --language language
```

实测产物位于 `/workspace/nav-platform/data/qa/v7_a_agent_park_fsk606uw/`，成功回合目录为 `direct_retry/` 和 `language/`。其中 `agent_plan.json` 保存解析与地标召回，`visual_trace.json` 保存每帧的 AMCL 位姿、相似度与确认状态，`nav2_metrics.json` 保存到达、停稳和接触指标，`verified_summary.json` 汇总两次闭环与五个解析对照。早期 `direct/` 记录 AMCL 初始化前 Nav2 规划器激活超时，无行驶动作。修正后 Nav2 带已知初始位姿启动，入口收到新传感器观测后重新初始化 AMCL 并再发目标。

## 2026-12-04 第二轮采集与离线增量训练

继续使用围栏修正版 V7 A、Ranger、前视 RGB 与 16 线三维雷达。按 [第二轮采集配置](../../configs/tasks/research/v7_a_incremental_memory_v1.json) 采集 30 个果行回合、18 个地标回合和 12 个困难无目标回合。五条果行各用三段纵向区间配对采集北向和南向，成对回合放进同一划分。物资棚和灌溉罐各从两个方向观察，红谷仓采两组斜视。困难样本涵盖边缘裁切、遮挡、相邻相似果行、未索引温室及蓝色停车棚等。红谷仓一次前向净空保护触发后缩短同方向接近路线补采，原始中断回合仍可审计。

通过验收的 60 个回合保存 983 帧 RGB、对应二维扫描和 1,369,524 个三维回波。最大图像对时偏差为二维雷达 0.000 s、三维雷达 0.000 s，受监控障碍接触为 0。全组使用脚本目标姿态和通道约束采集，命令、反馈和观测可追溯到同一回合。

训练、校准和留出各 20 个回合，每组 10 个果行、6 个地标和 4 个困难无目标回合。人工核对地标与无目标关键帧。最初四个灌溉罐和物资棚校准回合与上一轮留出视角过近，按位姿距离补采后纳入最终版本。初始校准回合与中间产物归档在 `initial_calibration/`。训练帧相对于校准、留出和上轮回归集做精确图像哈希及近似位姿排除，位姿条件为 0.80 m 与 12°。训练排除 30 帧，校准对测试与上轮留出另排除 14 帧。保留上轮冻结的 19 个回合做回归，同场景共享固定地图与第一次建库的长期记忆。位姿相近的旧建库数据是三组对照的共同先验。

三组使用相同的冻结 Qwen3-VL 图像向量。旧记忆取 121 个已有类别标注的参考帧，新记忆增补 42 帧，其中果行 34 帧，地标 8 帧。原始 842 帧与已上线的匹配入口保留原版本。轻量模型用 2048 到 32 维线性投影学习相似度，用跨观测组正例、相似错误地点和无目标样本训练，校准相似度混合与拒绝阈值。每一组使用同一批最终留出查询。定位对照使用刚性对齐到原地图的仿真里程计，受控偏差试验对每个回合注入固定方向的 2.65 m 横向、0.75 m 纵向与 14° 航向偏差。

### 同场景纯图像留出

| 对照 | 果行正确 | 同行且沿行误差≤2 m | 地标排名第一 | 地标正确确认 | 无目标拒绝 |
| --- | --- | --- | --- | --- | --- |
| 旧记忆＋旧模型 | 18/30 | 14/30 | 18/18 | 15/18 | 8/12 |
| 新记忆＋旧模型 | 18/30 | 14/30 | 18/18 | 18/18 | 8/12 |
| 新记忆＋新模型 | 18/30 | 14/30 | 18/18 | 18/18 | 8/12 |

### 受控定位偏差

| 对照 | 果行正确 | 同行且沿行误差≤2 m | 地标排名第一 | 地标正确确认 | 无目标拒绝 |
| --- | --- | --- | --- | --- | --- |
| 旧记忆＋旧模型 | 9/30 | 9/30 | 15/18 | 9/18 | 9/12 |
| 新记忆＋旧模型 | 9/30 | 9/30 | 15/18 | 9/18 | 9/12 |
| 新记忆＋新模型 | 9/30 | 9/30 | 15/18 | 9/18 | 9/12 |

### 上轮冻结回归

| 对照 | 果行正确 | 同行且沿行误差≤2 m | 地标排名第一 | 地标正确确认 | 无目标拒绝 |
| --- | --- | --- | --- | --- | --- |
| 旧记忆＋旧模型 | 7/10 | 3/10 | 6/6 | 5/6 | 1/3 |
| 新记忆＋旧模型 | 8/10 | 3/10 | 6/6 | 6/6 | 1/3 |
| 新记忆＋新模型 | 8/10 | 3/10 | 6/6 | 6/6 | 1/3 |

纯图像更新权重后，果行正确从 18/30 变为 18/30。可见地标确认从 18/18 变为 18/18，无目标拒绝从 8/12 变为 8/12。 两组余弦模型采用相同的旧阈值 0.975469 时，补记忆前后地标正确确认仍为 15/18 和 18/18。该试验覆盖 V7 A 同一布局中的独立回合。另把 10 条通过通行审核的训练组果行专家动作转换成现有 VLA episode 格式。项目数据加载器能读取 274 个监督样本，供沿行策略训练。

### 复现

参照前序桥接命令启动 Ranger、围栏修正版和 `--lidar-3d`，选择空闲 ROS 域。实测域为 203。采集后生成目视核对图，按本次图像与帧序号核对正负样本。复算本轮冻结采集数据时使用随产物保存的 `reviewed_frames.json`。

```bash
source /isaac-sim/setup_ros_env.sh
export PYTHONPATH="/isaac-sim/exts/isaacsim.ros2.core/jazzy/rclpy:${PYTHONPATH:-}"
export ROS_DOMAIN_ID=203 FASTDDS_BUILTIN_TRANSPORTS=UDPv4
out=$(python3 scripts/new_experiment_dir.py v7_a_incremental_memory_)
/isaac-sim/python.sh scripts/research/v7_incremental/collect.py --out "$out"
/isaac-sim/python.sh scripts/research/v7_incremental/dataset.py --out "$out" --review
/isaac-sim/python.sh scripts/research/v7_incremental/dataset.py --out "$out"   --annotations "$out/reviewed_frames.json"
/isaac-sim/python.sh scripts/research/v7_retrieval/encode.py   --source "$out/incremental_images.h5" --out "$out/incremental_embeddings.npz"
/isaac-sim/python.sh scripts/research/v7_incremental/fit.py --out "$out"
/isaac-sim/python.sh scripts/research/v7_incremental/export_expert.py --out "$out"
/isaac-sim/python.sh scripts/research/v7_incremental/report.py --out "$out"
```

实测位于 `/workspace/nav-platform/data/qa/v7_a_incremental_memory_vl4ftdws/`。 `episodes/` 保存原始采集，`capture_spec.json` 与 `episode_manifest.json` 记录冻结划分及原始档案摘要，`augmented_memory_index.jsonl` 关联参考图、位置、朝向和向量，`place_projection_v1.npz` 保存轻量权重，`incremental_results.json` 保存三组逐帧对照。 `vla_expert_episodes/` 保存可读专家训练回合，`v7-incremental-memory-review.html` 保存本地离线对照。

## 2026-12-04 双地标有序巡检

使用原围栏修正版 V7 A、三维雷达、Nav2 与冻结的第 4 项地标记忆。[双地标任务配置](../../configs/tasks/research/v7_a_ordered_inspection_v1.json) 注册两步有序任务：经过并确认红色灌溉罐，随后在蓝顶物资棚旁停稳。本轮固定任务和 DeepSeek 回合都从同一个南侧地头出发，提前见棚对照从东侧果行起步。

高层生成有序动作和地标检索词，本地匹配目录并落位。DeepSeek 的「先确认经过那个带梯子的红水罐，然后把车停稳在放箱子的蓝棚旁」被解析为相同的动作顺序。倒序话术走无动作对照，处理结果为当前任务范围外。全程同一导航执行入口承担四段：灌溉罐前接近、经过点、物资棚前接近和停车点。先到接近点使相机沿已验证的朝向观察目标。

巡检阶段连续三张新图确认灌溉罐，并在 Nav2 到达后通过仿真世界位姿门槛核对实际经过，之后才允许发送物资棚航点。视觉确认使用相同冻结编码器与 0.989497 阈值，并用 AMCL 位姿检查取景参考的距离和朝向。提前确认物资棚只产生观察事件。进入停车阶段后清空相应连续帧计数，重新确认物资棚。停车以独立的仿真世界位置和速度检查。

| 试验 | 首次确认灌溉罐 | 转入停车阶段 | 停车阶段确认物资棚 | 行驶距离 | 停车误差 | 连续停稳 |
| --- | --- | --- | --- | --- | --- | --- |
| 固定序列 | 42.5 s | 74.0 s | 164.0 s | 65.69 m | 0.015 m | 2.37 s |
| DeepSeek 自然语言 | 43.5 s | 74.7 s | 164.5 s | 65.62 m | 0.134 m | 2.37 s |
| 提前看到物资棚 | 64.0 s | 94.8 s | 180.5 s | 73.46 m | 0.019 m | 2.30 s |

所有时间以回放首帧为零。提前可见试验在 2.5 s 确认物资棚，此时第一个 Nav2 导航目标还未发送。小车随后履行灌溉罐巡检，在 94.8 s 切换至停车。三个回合的受监控障碍接触和落入种植带内部的车体中心采样均为 0。

### 离线对照

复用第 6 项留出的 4 个无目标回合共 12 张图，其中包含容易被纯图像误认为物资棚的棚架。按闭环相同的静态相似度与位姿门槛，没有图像通过单帧确认。位置由仿真里程计对齐到参考地图。

在冻结的 10 个双向果行回合中，继续施加横向 2.65 m、纵向 0.75 m、朝向 14° 的受控偏差。偏差位姿投票判对 3/10。将位姿标为可疑、只在三张图像首选完全一致时提出视觉候选，判对 6，判错 1，保持未确认 3。其中 4 个回合的视觉候选纠正了偏差位姿的误判。该诊断独立于实时导航，候选和失败回合随产物保存。

### 复现

在 Isaac 容器用空闲 ROS 域启动围栏版与三维雷达。实测域为 204。

```bash
umask 022
out=$(python3 scripts/new_experiment_dir.py v7_a_ordered_inspection_)
export ROS_DOMAIN_ID=204 FASTDDS_BUILTIN_TRANSPORTS=UDPv4
scripts/step2_run.sh --robot ranger --headless --headless-sparse-camera   --lidar-3d --scene-dir assets/agri_vln_v7/orchard_a_row_guarded
```

```bash
# nav2-x11
source /opt/ros/jazzy/setup.bash
export ROS_DOMAIN_ID=204 FASTDDS_BUILTIN_TRANSPORTS=UDPv4
prior=/workspace/nav-platform/data/qa/v7_a_agent_park_fsk606uw
mapfile=$(python3 -c 'import json,sys;print(json.load(open(sys.argv[1]))["map"])' "$prior/navigation.json")
ros2 launch nav2_bringup bringup_launch.py use_sim_time:=true use_composition:=False   map:="$mapfile" params_file:="$prior/nav2_agent.yaml"
```

在 Isaac 容器用相同的 `out`，自然语言入口使用环境变量 `DEEPSEEK_API_KEY`。三个行驶试验需要依次运行。

```bash
source /isaac-sim/setup_ros_env.sh
export PYTHONPATH="/isaac-sim/exts/isaacsim.ros2.core/jazzy/rclpy:${PYTHONPATH:-}"
export ROS_DOMAIN_ID=204 FASTDDS_BUILTIN_TRANSPORTS=UDPv4
runner=scripts/research/v7_sequence/run.py
/isaac-sim/python.sh "$runner" --fixed --out "$out/fixed"
/isaac-sim/python.sh "$runner" --instruction '先在蓝棚旁停好，再经过红色水罐。'   --plan-only --out "$out/reversed_order"
/isaac-sim/python.sh "$runner" --instruction '先确认经过那个带梯子的红水罐，然后把车停稳在放箱子的蓝棚旁。'   --out "$out/language"
/isaac-sim/python.sh "$runner" --fixed --start shed_visible --out "$out/early_shed"
/isaac-sim/python.sh scripts/research/v7_sequence/diagnostics.py --out "$out"
/isaac-sim/python.sh scripts/research/v7_sequence/verify.py --out "$out"
/isaac-sim/python.sh scripts/research/v7_sequence/report.py --out "$out"
```

实测位于 `/workspace/nav-platform/data/qa/v7_a_ordered_inspection_bgknnh7f/`。三个试验目录分别保存 `events.json`、`visual_trace.json`、`sequence_metrics.json` 和同步 `collection/*.h5`。顶层保存 `verified_summary.json`、`diagnostics.json` 和 `v7-ordered-inspection-review.html`。
