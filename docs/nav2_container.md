# Nav2 容器安装与第一目标点指南

Isaac 容器里没有 root/sudo，也没有装系统 ROS 2。做法：在**宿主机**上用官方 `ros:jazzy` 镜像起一个 Nav2 容器，与 Isaac 容器共享 host 网络，DDS 直接互通，不需要端口映射和 DDS 配置。

约定路径（容器 `/workspace` 就是宿主机 `/home/xzx/isaac-sim-601/workspace`）：

| | 宿主机 | Isaac 容器 | Nav2 容器 |
|---|---|---|---|
| 项目 | `/home/xzx/isaac-sim-601/workspace/nav-platform` | `/workspace/nav-platform` | `/workspace/nav-platform` |
| 地图输出 | `.../nav-platform/maps` | 同上 | 同上 |

本仓库已提供现成参数：

- `configs/nav2/nav2_warehouse.yaml`：Nav2（AMCL + MPPI + NavFn + 速度平滑 + 碰撞监控）
- `configs/nav2/mapper_params_online_async.yaml`：SLAM Toolbox

## 1. 启动容器

```bash
docker run -it --name nav2 --network host \
  -v /home/xzx/isaac-sim-601/workspace:/workspace \
  ros:jazzy bash
```

以后重进：`docker start -ai nav2`。

## 2. 安装 Nav2 + SLAM Toolbox

容器内：

```bash
source /opt/ros/jazzy/setup.bash
apt update
apt install -y ros-jazzy-nav2-bringup ros-jazzy-slam-toolbox ros-jazzy-teleop-twist-keyboard
# 可选：需要 RViz 看图时再加
# apt install -y ros-jazzy-rviz2 ros-jazzy-nav2-rviz-plugins
```

`ros:jazzy` 的默认 RMW 是 `rmw_fastrtps_cpp`，与 Isaac Sim 自带桥接一致，不用额外配置。

## 3. 连通性检查

先让 Isaac 侧跑起来（Isaac 容器内，不加 `--duration`）：

```bash
cd /workspace/nav-platform
scripts/step2_run.sh --livestream 2
```

Nav2 容器内新开一个 shell（`docker exec -it nav2 bash`，先 `source /opt/ros/jazzy/setup.bash`）：

```bash
ros2 topic list
ros2 topic hz /clock          # 仿真时间；headless 约 20/s，livestream 接近 60/s
ros2 topic hz /scan           # 约 10/s × (仿真/墙钟比)
ros2 topic echo /odom --once
ros2 run tf2_ros tf2_echo odom base_link
ros2 run tf2_ros tf2_echo base_link laser
```

能收到 `/clock /odom /scan /tf /tf_static /camera/...` 即通。收不到看第 9 节。

## 4. 建图（SLAM Toolbox）

Nav2 容器内：

```bash
mkdir -p /workspace/nav-platform/maps
ros2 launch slam_toolbox online_async_launch.py \
  use_sim_time:=true \
  slam_params_file:=/workspace/nav-platform/configs/nav2/mapper_params_online_async.yaml
```

另开一个 shell 遥控建图（速度压到车的能力内）：

```bash
ros2 run teleop_twist_keyboard teleop_twist_keyboard -p speed:=0.3 -p turn:=0.6
```

也可以在 Isaac 容器里用自动路线（里程计闭环，按仿真时间计，前向 <0.8 m 自动中止）：

```bash
# Isaac 容器内
scripts/map_drive.sh --v 0.45 --w 0.6
```

按 `i` 前进、`j/l` 转向、`k` 停车（按住按键连续走，松开即停）。沿中央走廊走完，再进两侧货架通道绕一圈，最后回到出发点附近，让回环闭合。地图每 5 s 更新一次（`/map`）。

注意：

- 桥接对 `/cmd_vel` 有 0.5 s（仿真时间）超时，松键后车会自己停，这是正常的。
- 仿真/墙钟约 0.35×（headless），建一张完整地图要按分钟计；用 `--livestream 2` 会快很多。
- 建图期间**不要**同时起 Nav2（两边都会发 `map->odom`）。

## 5. 保存地图

```bash
ros2 run nav2_map_server map_saver_cli -f /workspace/nav-platform/maps/warehouse
```

得到 `warehouse.yaml` + `warehouse.pgm`，然后 `Ctrl-C` 关掉 slam_toolbox。

地图坐标系约定（重要，发目标点要用）：slam_toolbox 增量建图时 `map->odom` ≈ 单位变换，
**map 系 = odom 系 = 世界系**。世界出生点 `(-0.46, -8.0)` 朝 +Y，所以走廊沿 **map +Y**。
AMCL 初始位姿已按出生位姿写进 `configs/nav2/nav2_warehouse.yaml`（`x=-0.46, y=-8.0, yaw=1.5708`），
并强信任真值里程计（`alpha1..5=0.02`）——这条直走廊两侧是货架墙，若沿用默认 alpha，
AMCL 会沿走廊轴向出现扫描混叠（实测一次漂 ~4.5 m）。运行中若定位跑偏，重发位姿用
`scripts/amcl_reinit.sh`（Isaac 容器内，会同时下发 alpha 参数）。

## 6. 跑 Nav2

先重启 Isaac 桥接，让车回到固定出生点（AMCL 配置成启动即在出生点，省去手动给初始位姿）：

```bash
# Isaac 容器内：Ctrl-C 旧的，重新
scripts/step2_run.sh --livestream 2
```

Nav2 容器内：

```bash
ros2 launch nav2_bringup bringup_launch.py \
  use_sim_time:=true \
  map:=/workspace/nav-platform/maps/warehouse.yaml \
  params_file:=/workspace/nav-platform/configs/nav2/nav2_warehouse.yaml
```

检查都起来了：

```bash
ros2 lifecycle get /controller_server     # active
ros2 lifecycle get /bt_navigator          # active
ros2 topic echo /amcl_pose --once         # 位姿应在出生点 (-0.46, -8.0) 附近
```

## 7. 发第一个目标点

沿走廊前进 6 m（map 系 `x=-0.46, y=-2.0`，终点面朝 +Y）：

```bash
ros2 action send_goal /navigate_to_pose nav2_msgs/action/NavigateToPose \
  "{pose: {header: {frame_id: map}, pose: {position: {x: -0.46, y: -2.0, z: 0.0}, orientation: {z: 0.7071, w: 0.7071}}}}" --feedback
```

`--feedback` 会持续打印 `distance_remaining`，最后返回 `SUCCEEDED`。同时在 Isaac 的画面（WebRTC 客户端）里能看到车动起来。

常见目标示例：

```bash
# 走廊更远处（前方 15 m）
... "position: {x: -0.46, y: 7.0, z: 0.0}" ...

# 走廊右手侧通道（map +X 方向）
... "position: {x: 4.0, y: -4.0, z: 0.0}" ...
```

朝向：`orientation: {z: 0.7071, w: 0.7071}` = 面朝 map +Y（沿走廊）；`{z: 0.0, w: 1.0}` = 面朝 map +X。

## 8. RViz（可选）

宿主机有 X11 时：

```bash
xhost +local:docker
# 重建容器时带上显示参数（已存在的容器可 docker commit 后重建）
docker run -it --name nav2 --network host \
  -e DISPLAY=$DISPLAY -v /tmp/.X11-unix:/tmp/.X11-unix \
  -v /home/xzx/isaac-sim-601/workspace:/workspace \
  ros:jazzy bash
```

然后：

```bash
ros2 launch nav2_bringup rviz_launch.py use_sim_time:=true
```

可以用 `2D Pose Estimate` 修正定位、`Nav2 Goal` 点目标。没有 X11 就直接用上面的 CLI 发目标。

## 9. 常见问题

| 现象 | 处理 |
|---|---|
| `ros2 topic list` 看不到 Isaac 的话题 | 先确认桥接在跑（Isaac 侧 `scripts/probe_ros2.sh --list` 能列出 `/clock /odom /scan`）。两边都 `export FASTDDS_BUILTIN_TRANSPORTS=UDPv4`（容器间 `/dev/shm` 不共享，共享内存传输会失效），然后 `ros2 daemon stop` 再 `ros2 topic list`。仍为空就查两边 `ROS_DOMAIN_ID` 是否都是 0、宿主机防火墙是否拦 UDP 组播 |
| `ros2 multicast receive`/`send` 收不到 | 容器必须用 `--network host` 启动；Docker 默认 bridge 网络下组播发现不通 |
| `/clock` 有、`/scan` 没有 | 检查桥接日志里 `scan=...` 有没有增长；/scan 全 inf 是 `enable_scene_query_support` 没开（本仓库桥接已默认开启） |
| Nav2 节点起不来 / `lifecycle get` 不是 active | 看 launch 输出的报错，多数是参数文件里有未知插件或 YAML 缩进错误 |
| 发目标后车不动 | `ros2 topic info /cmd_vel -v` 类型应为 `geometry_msgs/msg/Twist`；桥接 0.5 s 无指令会停车，Nav2 在规划时可能确实不发指令 |
| 规划失败 / 路径贴墙 | 地图质量差或 AMCL 定位偏；重新建图；确认 `ros2 topic echo /amcl_pose` 与实际位置一致（不一致就重启桥接回出生点） |
| 报 `SUCCEEDED` 但离目标还差几米 | 直走廊扫描混叠，AMCL 沿轴向漂了。`alpha1..5=0.02` 已写进 yaml；桥接/评测脚本重发 `/initialpose`，或手动 `scripts/amcl_reinit.sh` |
| 定位飘、车走歪 | 检查 `base_link -> laser` 的静态 TF；确认 `/scan` 的 `frame_id` 是 `laser` |
| 一切很慢 | headless 渲染 0.35×；Nav2 的超时都按仿真时间算，不影响正确性；切 `--livestream 2` 提速 |

## 10. 后续（阶段 3 衔接）

- 固定任务集：`configs/tasks/baseline_tasks.json`，批量评测脚本 `scripts/eval_nav2.sh`
  （逐任务 `/reset` → 重发 `/initialpose` → `NavigateToPose`，记录成功/耗时/路径/终点误差/`amcl_err`）。
- 因为是仿真时间 + 固定出生点 + 固定地图，同一任务可直接重复运行对比。

## 11. 果园场景（阶段 5）

Isaac 容器内起果园 + Ranger Mini 桥接：

```bash
scripts/step2_run.sh --robot ranger --livestream 2
```

Nav2 容器内：

```bash
ros2 launch nav2_bringup bringup_launch.py use_sim_time:=true \
  map:=/workspace/nav-platform/maps/orchard.yaml \
  params_file:=/workspace/nav-platform/configs/nav2/nav2_orchard.yaml
```

- 地图 `maps/orchard.yaml` 已由容器内离线工具 `scripts/build_map.sh` 产出（也可以在这里用
  slam_toolbox 重新建，参数文件相同）；出生点 `(0.5, 0.5)` 朝 +X，AMCL 初值已写进参数文件。
- 任务集 `configs/tasks/orchard_tasks.json`，评测同前：
  `scripts/eval_nav2.sh --tasks configs/tasks/orchard_tasks.json`。
  已跑通 5/5（基线 `data/eval_20261111_120320.json`，终点误差 ≤ 0.27 m）。
- Ranger 是 4WS，桥接内部做了逆解和转向限位投影，Nav2 侧按差速模型配置即可；
  细节与已知限制见 `docs/baseline_guide.md` §6.9。
