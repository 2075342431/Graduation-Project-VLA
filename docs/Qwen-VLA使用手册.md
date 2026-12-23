# Qwen-VLA 使用手册（产物 / 指令 / 闭环 / 串流 / 评测）

> 状态：2026-11-18。对应模型：冻结 `Qwen3-VL-2B-Instruct` 提 2048 维特征 + 轻量动作头。
> 训练与推理的内部原理见 [`架构与泛化路线图.md`](架构与泛化路线图.md) §2.5、§3.5；
> 数据采集与场景生成见 [`采集训练部署与扩展指南.md`](采集训练部署与扩展指南.md)。

---

## 0. 它是什么，不是什么

**是**：一个“指令 + 单帧前视 RGB → 10 个自车系路点（0.5 s 间隔，共 5 s）+ 停车概率”的
导航策略。策略节点再用纯跟踪把首路点换算成 `/cmd_vel` 的 `(v, ω)`。

**不是**：聊天模型、通用 VLA、或能自己理解任意新场景的模型。

| 能力 | 现状 |
|---|---|
| 输入 | 单帧 `640×360` RGB + 英文指令原文 + 当前速度 |
| 输出 | 10×2 路点、stop logit、辅助 `(v, ω)`（控制不用） |
| 训练场景 | 田间 s000 21 条 / 果园 s000 + 旧轨迹 43 条，均为单布局 |
| 泛化 | 跨布局、跨场景、中文/改写指令**尚未验证**，属于零样本输入 |
| 时序 | 无历史帧 / 无 GRU；长距离停靠会漏停（见 §7） |
| 部署辅助 | 可选雷达行跟随（横向/航向闭环）+ 位移 geofence 停车，见 §4.4；不属于模型能力 |

---

## 1. 最短路径：3 分钟让车按指令动起来

需要三个终端：Isaac 容器（桥接）、Isaac 容器（策略）、任意有 ROS 2 CLI 的环境（发指令）。

### 1.1 终端 A：起田间场景 + 实时流

```bash
cd /workspace/nav-platform
ROS_DOMAIN_ID=43 scripts/step2_run.sh --robot ranger --livestream 2 \
  --layout configs/scenes/field_s000.json --kit_args \
  "--/app/window/width=1280 --/app/window/height=720 \
   --/exts/omni.kit.livestream.app/primaryStream/publicIp=100.88.183.0"
```

**`ROS_DOMAIN_ID=43` 不能省**：脚本不会替你设置。漏掉时桥接跑在默认域 0，
策略在域 43，表现就是策略日志 `img_age=None`、`front=inf`、车不动；
而 `ros2 topic list` 仍然能看到 `/camera`、`/scan`、`/odom`，因为这些是策略自己的订阅，
不代表真的有数据。

等日志出现：

```
[bridge] sim reset done
[bridge] stream follow camera -> /World/StreamCam
Started primary stream server on signal port 49100 and stream port 47998
```

启动后确认桥接确实在域 43：

```bash
BRIDGE_PID=$(pgrep -f 'step2_ros2_bridge.py' | tail -1)
tr '\0' '\n' < /proc/$BRIDGE_PID/environ | grep ROS_DOMAIN_ID
# 应输出 ROS_DOMAIN_ID=43
```

### 1.2 客户端连流

Server = `100.88.183.0`（**不带端口**），Signal `49100`，Stream `47998`，分辨率 `1280×720`。
连上后画面里应能看到车（跟车相机在车后 3 m、高 1.4 m）。

> 看流时不要点击/拖拽窗口；headless 容器里可能把主循环卡死，只能重启桥接（车回出生点）。

### 1.3 终端 B：启动策略

```bash
cd /workspace/nav-platform
ROS_DOMAIN_ID=43 scripts/vla_policy_qwen.sh \
  --ckpt runs/vla_qwen_cov_geom/best.pt \
  --max-v 0.45 --max-w 0.4 \
  --row-follow --row-gap 1.388 \
  --cruise-v 0.4 --stop-travel 17.5 --stale-s 2.0 --verbose
```

等出现：

```
policy: loaded runs/vla_qwen_cov_geom/best.pt (VLM max_edge=448, feature_dim=2048, arch=geomfusion, tokens=65, use_goal=False)
```

0.4 m/s 已在 s000 的 17 m 直沟验证（§6.5：8/8 成功、无碰撞、min_scan≥1.16 m）；
更长直沟、转弯或湿滑地面先降到 0.25–0.3。`--max-w 0.4` 与 `--max-v 0.45` 配套。

- `--row-follow` 用 `/scan` 拟合近侧垄背做横向/航向修正（§4.4）。2026-11-25 起纯 VLA
  也能回正（§6.5，末段 3–5 cm），雷达环作为精度保险（1.3–1.5 cm）；
  只在垄沟任务开，果园/树旁停靠不要开。
- `--stop-travel` 是位移 geofence：`f0_follow` 出生点 x=1.0、目标 x=18.24，取 17.5 会在
  x≈18.57（目标后 0.33 m）停车。其它任务取 `spawn→goal` 位移减 0.3–0.4 m。
- `--stale-s 2.0`：仿真 RTF≈0.25 时相机帧间隔约 0.4 s 墙钟，1.0 s 的默认值会偶发把指令
  置零，表现为车只走一半速度。

### 1.4 终端 C：发一条指令

在宿主机 `nav2-x11` 容器或任意同域 ROS 环境：

```bash
source /opt/ros/jazzy/setup.bash
export ROS_DOMAIN_ID=43
export FASTDDS_BUILTIN_TRANSPORTS=UDPv4

ros2 topic pub --once -w 1 \
  --qos-durability transient_local --qos-reliability reliable --qos-depth 1 \
  /task/instruction std_msgs/msg/String \
  "{data: 'Follow the current furrow straight ahead and stop at the headland.'}"
```

两点必须注意：

- QoS 带 `transient_local`：策略节点是 transient-local 订阅，默认 volatile 的
  `ros2 topic pub` 与它不兼容，会表现为“发了但策略仍 idle”。
- `-w 1` 等策略节点完成匹配后再发；不加时 `--once` 可能在发现完成前就退出。

策略日志应开始出现：

```
policy: instruction -> 'Follow the current furrow straight ahead and stop at the headland.'
policy: infer n=20 median=1xx.xms p95=1xx.xms tokens=13x stop=0.0x
policy: cmd v=0.2x w=0.0x front=3.98 img_age=0.1 stop=0.0x wp0=[0.1x -0.0x]
```

### 1.5 停车与复位

```bash
# 1) 发空指令：策略立刻 idle，30 Hz 喂狗定时器会持续发 0
ros2 topic pub --once -w 1 \
  --qos-durability transient_local --qos-reliability reliable --qos-depth 1 \
  /task/instruction std_msgs/msg/String "{data: ''}"

# 2) 或直接 Ctrl-C 策略节点（退出时会补发一条零速 Twist）

# 3) 车回出生点（不重启桥接、不断流）
ROS_DOMAIN_ID=43 scripts/drive_to.sh --reset
```

复位后策略会清空路点，但**不会自动重新开始**；需要再发一次指令。

---

## 2. 产物在哪

### 2.1 模型与训练产物

| 路径 | 内容 | 说明 |
|---|---|---|
| `runs/vla_qwen_field/best.pt` | 田间模型，约 2.4 MB | val ADE 0.094 m / FDE 0.178 m / stop 0.977 |
| `runs/vla_qwen_field/last.pt` | 第 30 epoch | 与 best 同结构，便于对照 |
| `runs/vla_qwen_field/summary.json` | episode 列表、best_ade、config | 复现实验用 |
| `runs/vla_qwen_field/tb/` | TensorBoard | `tensorboard --logdir runs/vla_qwen_field/tb` |
| `runs/vla_qwen_orchard/best.pt` | 果园模型 | val ADE 0.189 m / FDE 0.360 m / stop 0.836 |
| `runs/vla_qwen_orchard/` | 同上 | 含 25 条旧版 approach 轨迹，指标偏高是数据差异 |
| `runs/vla_qwen_cov_geom/best.pt` | **当前最佳**：geomfusion（视觉 token + 雷达几何 + 理想 waypoint） | 52 条/15917 帧；留出宽垄 ADE 0.0915 m；0.4 m/s 闭环 8/8（§6.5） |
| `runs/vla_qwen_field_v2*/` | 2026-11-24 的 spatial / geom3 消融 | §6.2–§6.4 的历史对照，勿用于部署 |

checkpoint 自带推理所需全部配置，可直接查看：

```bash
/isaac-sim/python.sh - <<'EOF'
import torch
c = torch.load('runs/vla_qwen_field/best.pt', map_location='cpu', weights_only=True)
print('epoch', c['epoch'], 'val', c['val'])
print(c['config'])
EOF
```

### 2.2 数据与特征缓存

| 路径 | 内容 | 体积 |
|---|---|---|
| `data/episodes/field/.../*.h5` | 田间 episode（RGB、odom、指令、GT） | 数百 MB 级 |
| `data/episodes/field_v2/` | 相机修复后的 s000 数据（含 ±0.2 m/±0.12 rad 初偏） | §6.2 起使用 |
| `data/episodes/coverage_v1/` | 覆盖采集：0.2–0.4 m/s、±0.22 m 持续偏置、s100/s101 垄距 | §6.5 |
| `data/episodes/orchard/.../*.h5` | 果园 episode + 旧轨迹 | — |
| `data/vlm_features/qwen3vl2b/**` | 每帧 2048 维 float16 特征 | 约 37 MB |
| `data/vlm_features/qwen3vl2b_spatial_v2/**` | 65 token × 2048 空间特征（geomfusion 用） | 每帧约 260 KB |
| `data/vlm_features/qwen3vl2b/manifest.json` | 每个特征文件的来源与提取元数据 | 几十 KB |
| `data/eval_cov_geom/` | 0.4 m/s 4 初偏 × {geom, geom_row} 闭环结果 | §6.5 |
| `data/eval_v2/`、`data/eval_fusion2/`、`data/eval_geom/` | 2026-11-24 旧矩阵（rule/spatial/fusion/geom3） | §6.3–§6.4 |
| `data/eval_vla/eval_*.json` | 闭环评测结果（含轨迹/中心线） | 每任务一条 |
| `data/vla_runs/run_*.csv` | 手动运行记录（odom/cmd/scan/指令） | 每次一个文件 |
| `data/vla_plots/plot_*.png` | 轨迹、横向偏差、速度、障碍距离图 | 每段轨迹一张 |

特征文件与 episode 路径一一镜像；训练时用 `--data` 指定 episode 子树，
用 `--episodes-root` 指定镜像根（见 §5）。

### 2.3 运行日志

| 路径 | 内容 |
|---|---|
| `logs/field_s000_livestream.log` | 桥接与场景日志 |
| `logs/vla_qwen_live_field.log` | 现场策略日志（推理时延、cmd、stop 概率） |

---

## 3. 指令怎么给

### 3.1 训练用过的英文指令（田间 s000）

策略对指令**不做查表**，原文直接进 Qwen3-VL，所以严格来说任何文本都能输入；
但只有下面这些（以及果园对应句式）在训练中出现过，效果有保证。

| 任务 | 指令原文 |
|---|---|
| 沿沟到地头 | `Follow the current furrow straight ahead and stop at the headland.` |
| 同上 | `Keep driving down this furrow and stop at the end of the field.` |
| 同上 | `Go straight along the furrow and stop when you reach the headland.` |
| 左侧垄 2 头 | `Go forward to the head of ridge 2 on your left and stop there.` |
| 右侧垄 1 头 | `Drive along the furrow and stop at the start of ridge 1 on your right.` |
| 左侧垄 3 头 | `Drive along the furrow and stop at the start of ridge 3 on your left.` |
| 右侧垄 2 头 | `Move down the furrow and pull up at the start of ridge 2 on the right.` |

完整 21 条见 `configs/tasks/generated/field_train.json` 中 `layout_id == "field_s000"` 的任务。

果园示例：

```
Follow the current orchard alley straight ahead and stop at the headland.
Move down the alley and pull up on the left of tree 3.
Go forward to tree 5 and stop beside it on its left side.
```

### 3.2 可选：一次发多条 / 运行中切换

`/task/instruction` 只保留最新一条；重新发布会自动清空旧路点并重新预热 0.5 仿真秒。
不需要重启策略节点。

### 3.3 中文与改写指令

训练数据只有英文主指令。中文、中文改写、英文改写都是**零样本**输入：

- 能跑不代表理解正确，必须单列“指令命中/行为正确率”；
- 做双语演示前，先按 §5 重提特征并重训，或明确标注为 zero-shot。

---

## 4. 看什么、怎么判断正常

### 4.1 策略日志

| 日志 | 含义 |
|---|---|
| `loaded ... use_goal=False` | 主方法加载成功；`use_goal=True` 只用于 oracle 消融 |
| `infer ... median=100–150ms tokens=13x` | 单帧推理正常；明显 >1 s 会触发 stale 抑制 |
| `cmd v=0.2x w=0.0x front=3.9 img_age=0.1` | 图像新鲜、前方无近距离障碍 |
| `stopped by stop head (p=0.9x)` | 连续 3 拍 stop ≥0.5，锁存到达 |
| `policy: 收到 /vla/goal 但当前 checkpoint 不使用目标坐标` | 正常；主方法不用目标坐标 |

### 4.2 车的行为基线

- 起步：指令后先预热 0.5 仿真秒，再输出速度；
- 直沟：默认 `--cruise-v 0.4`（里程计均速 0.34–0.35 m/s），横向自动修正；
  传感器/仿真 RTF 低时会整体变慢，属正常；
- 靠近目标：stop 概率上升→减速→停；
- 前方 ±20° 内 <0.35 m：硬急停；
- 超过 1 s 没有成功推理：只抑制输出，不永久锁死，下一帧恢复。

### 4.3 串流画面

跟车相机看到的是车身正后方视角。需要确认“画面里是当前场景”时，看桥接每秒状态行的
`pos=(x,y)` 是否在 `configs/scenes/<layout>.json` 的范围内；如果仿真时间是一万多秒，
说明连到了旧的 domain-0 桥接，场景是错的。

### 4.4 雷达辅助：行跟随与停车 geofence（`--row-follow`）

模型本身只输出路点，没有横向误差反馈；部署时用 2D 雷达补上这一环：

- 把 `/scan` 转到车体系，取**近侧垄背内沿**点（`y∈[-3,-0.5]`、`x∈[-2,8]` m），
  两轮剔除离群后线性拟合；横向误差 `e_y = |b|/√(1+a²) − row_gap`（车在中心线左侧为正），
  航向误差 `e_θ = −atan(a)`。
- 控制量叠加 `ω += −(k_y·e_y + k_θ·e_θ)`，默认 `k_y=1.5`、`k_θ=1.0`；
  `row_gap` 是车中心到可见垄背内沿的标称距离，田间 f0/f1/f2 取 `1.388`。
- 拟合残差中位数 >0.15 m、点数不足或误差超限（`|e_y|>1 m`、`|e_θ|>0.6 rad`）时本拍不修正，
  避免把远处作物/地头当成垄背。
- `--stop-travel` 用起点直线位移给停车兜底：模型 stop 头在长直沟里不会及时触发（§7），
  geofence 由部署方按任务给定目标距离设置，不属于模型能力。

实测（`vla_qwen_field_cte`，f0_follow，`--row-follow --cruise-v 0.2 --stop-travel 17.5`）：
横向偏差闭环保持在 ±1 cm 内，±0.2 m 初偏 3 s 左右回正，±0.12 rad 航向偏移 0.5–1 s 回正，
5/5 到达并停稳（§6）。2026-11-25 版（`vla_qwen_cov_geom`，0.4 m/s，§6.5）：
行跟随末段 |CTE| 1.3–1.5 cm；不开行跟随的纯 VLA 也已能回正（末段 3–5 cm）。

> 该辅助依赖“已知垄距 + 至少一条可见垄背”，只适用于固定垄沟布局；换场景/果园前先确认
> 拟合误差与 `scan_min` 是否正常，不要默认开启。

---

## 5. 自己重训一个场景

### 5.1 采数据

```bash
# 桥接必须用同一个 --layout 启动
scripts/collect_episodes.sh \
  --tasks configs/tasks/generated/field_train.json --layout field_s000 \
  --out data/episodes/field/field_s000 --expert centerline
```

采集是 headless 的，跑完切回 livestream。

横向/航向偏移示范（用于学回正）用 reset 偏移叠加在正常播撒位姿上：

```bash
# 每条 3 个 follow_furrow 任务；输出目录按条件分开，便于后续并到 field 训练集
scripts/collect_episodes.sh \
  --tasks configs/tasks/generated/field_train.json --layout field_s000 \
  --task-type follow_furrow --expert centerline --depth --max-episodes 3 \
  --lateral-offset 0.2 \
  --out data/episodes/field_offset/s000/lat_p0p2
# 同理 --lateral-offset -0.2 / --yaw-offset 0.12 / --yaw-offset -0.12
```

- 偏移在生成位姿的横向（左正）和航向上叠加，重置后专家会主动拉回中心线；
- episode 内写入 `cte`、`heading_err`（左正），同时记录 `lateral_offset/yaw_offset`；
- 偏移 episode 的 `layout_id` 仍是 `field_s000`，可与原 field 数据一起训练。

持续偏置示范（2026-11-25 起，用于让模型学“保持偏置→回正”的长程行为）：

```bash
scripts/collect_episodes.sh \
  --tasks configs/tasks/coverage/cov_off_p022.json --layout field_s000 \
  --expert centerline --speed 0.25 --path-offset 0.22 \
  --offset-hold 0.6 --offset-blend 4.0 --max-episodes 4 \
  --out data/episodes/coverage_v1
# 同理 --path-offset -0.22；速度档用 cov_spd020/030/040 任务文件 + --speed 0.2/0.3/0.4
```

- `--speed`：目标巡航速度（专家按航向误差缩放到 ≥0.6×）；episode 记录 `target_speed`；
- `--path-offset`：整条路径沿中心线法向平移（左正，米），出生位姿同步平移；
- `--offset-hold/--offset-blend`：前 60% 行程保持偏移，最后 4 m 线性回中，
  同时记录 `path_offset/offset_hold/offset_blend`；
- 换垄距布局时用 `--layout configs/scenes/field_s100.json`（窄，clearance 1.10 m）或
  `field_s101.json`（宽，1.68 m）重启桥接再采，任务文件 `configs/tasks/coverage/cov_s100|s101.json`。

> ⚠️ **2026-11-24 前的 episode 相机是静止的，视觉训练/评测请勿再用。** 桥接曾每帧
> 从 USD prim 读 TiledCamera 位姿，Ranger articulation 的变换只写 PhysX/fabric，
> USD 里 `base_link` 停在出生点 → 画面一直是出生点视角。已改为按
> `robot.data.root_pose_w` × CAM_OFFSET 每帧 `camera.set_world_poses(..., "world")`，
> 实测横移 0.6 m 画面 diff 0.84 → 23.36。旧数据在 `data/episodes/field*`（相机修复前），
> 新数据在 `data/episodes/field_v2`。验收方法：同一条 episode 内首帧与末帧
> `rgb_jpeg` 的 diff 应随行驶距离增大（旧数据整段 ≈3）。

### 5.2 提特征（一次性）

```bash
scripts/extract_vlm_features.sh \
  --data data/episodes --out data/vlm_features/qwen3vl2b
```

- 已有文件默认跳过；改了指令、VLM、分辨率或池化方式时加 `--overwrite`；
- 单帧约 0.1 s，3 千帧约 5–6 分钟；
- 指令原文是特征的一部分，换指令必须重提，不能只重训动作头。

### 5.3 训动作头

```bash
scripts/train_vla_qwen.sh \
  --data data/episodes/field \
  --features data/vlm_features/qwen3vl2b \
  --episodes-root data/episodes \
  --out runs/vla_qwen_field \
  --epochs 30 --batch 64
```

带偏移示范重训时，把偏移目录并进 `data/episodes/field` 后加 `--cte-weight 0.3`：

```bash
scripts/train_vla_qwen.sh \
  --data data/episodes/field --episodes-root data/episodes \
  --features data/vlm_features/qwen3vl2b \
  --out runs/vla_qwen_field_cte --epochs 30 --batch 64 --cte-weight 0.3
```

关键点：

- `--episodes-root` 必须与提特征时的 `--data` 根一致（这里是 `data/episodes`）；
- 多个数据/特征根用逗号一一对应，例如 §6.5 的覆盖重训：
  `--data data/episodes/field_v2,data/episodes/coverage_v1
  --features data/vlm_features/qwen3vl2b_spatial_v2,data/vlm_features/qwen3vl2b_spatial_v2/coverage_v1`；
- 默认只用 `success=1` 的 episode；
- 田间 21 条约 40 s 跑完，不需要把 Qwen 加载进训练循环；
- 产物是 `last.pt`、`best.pt`、`summary.json`、`tb/`；
- 帧级 ADE 不能当闭环成功率，必须再跑 §6。

训练细节与数值追踪见 [`架构与泛化路线图.md`](架构与泛化路线图.md) §2.5。

---

## 6. 批量评测

桥接与策略都要在跑，Nav2 必须停掉（它也会发 `/cmd_vel`）。

```bash
# 桥接：与任务文件中的 layout 一致
ROS_DOMAIN_ID=43 scripts/step2_run.sh --robot ranger --livestream 2 \
  --layout configs/scenes/field_s000.json --kit_args \
  "--/app/window/width=1280 --/app/window/height=720 \
   --/exts/omni.kit.livestream.app/primaryStream/publicIp=100.88.183.0"

# 策略（雷达行跟随 + 位移 geofence；f0_follow 用 17.5 m）
ROS_DOMAIN_ID=43 scripts/vla_policy_qwen.sh \
  --ckpt runs/vla_qwen_cov_geom/best.pt --max-v 0.45 --max-w 0.4 \
  --row-follow --cruise-v 0.4 --stop-travel 17.5 --stale-s 2.0

# 评测（会逐任务 reset + 发指令；主方法不向策略发目标坐标）
ROS_DOMAIN_ID=43 scripts/eval_vla.sh \
  --tasks configs/tasks/generated/field_train.json \
  --layout field_s000 --timeout 90 --out data/eval_vla
```

- `--tasks` 可用 `field_train / field_val / field_unseen_layout` 或果园同名文件；
- `--layout / --task-type / --max-tasks` 依次过滤任务；桥接场景必须同步；
- 成功判定：终点 <0.5 m **且**线速度 <0.05 m/s；
- 结果 JSON 含 `success / final_dist / min_scan / collided / duration_sim / traj`；
- 任务文件里的 spawn 会通过 `/reset_pose` 摆放，不重启桥接；`eval` 不再按订阅计数
  切到 `/reset` 服务，避免发现延迟导致 `reset_failed`（车其实已复位）。

回正评测：加 `--lateral-offset 0.2`（左正，m）或 `--yaw-offset 0.12`（rad），
在正常 spawn 上叠加初偏。结果 JSON 额外给出
`cte_init / cte_final / cte_mae / cte_settled / overshoot / recover_time_s /
recover_dist_m / recovered / heading_init / heading_final`：

```bash
ROS_DOMAIN_ID=43 scripts/eval_vla.sh \
  --tasks configs/tasks/generated/field_train.json \
  --layout field_s000 --task-type follow_furrow --max-tasks 1 \
  --lateral-offset 0.2 --out data/eval_vla/recovery_lat_p0p2
```

`recover_time_s` 是首次 |CTE|≤5 cm 的仿真时间，`cte_settled` 是末 20% 帧的平均 |CTE|。
航向偏移看 `heading_*` 与 `heading_recover_time_s`（首次 |heading|≤5 cm/0.05 rad）。

**2026-11-19 实测（s000，f0_follow，40 s，CTE 辅助头模型）**

| 初偏 | 初始 | 40 s 后 | 回正 |
| --- | --- | --- | --- |
| 无 | CTE 0.000 m | +0.233 m | 基线自身有左漂 |
| 左 +0.2 m | CTE +0.196 m | +0.378 m | 未回到 5 cm |
| 右 −0.2 m | CTE −0.195 m | +0.172 m | 22.6 s 越中心，超调大 |
| yaw +0.12 | heading +0.123 | 0.000 | 34 s 回正航向，但 CTE +1.15 m |
| yaw −0.12 | heading −0.124 | −0.072 | 未回正 |

结论：示范本身能回正，但当前 last-token 特征对 0.19 m 级横向偏移几乎不可辨
（CTE 头在 |CTE|≈0.19 时预测约 −0.04 m，相关系数 ≈ 0），
且每条 offset episode 只有前 5–8 s 是回正帧（约 16–25 帧）。
按 |CTE|/|heading| 加权的 `--recovery-weight` 重训（`runs/vla_qwen_field_rec`）没有改善，反而加大左漂。
模型侧下一步应改空间特征（左右分块 patch 池化）或引入深度估计横向偏差。
在不改模型、只加雷达行跟随的部署方案下，同一组条件重新评测：

**2026-11-23 实测（s000，f0_follow，雷达行跟随 + geofence，`vla_qwen_field_cte`）**

`--row-follow --cruise-v 0.2 --stop-travel 17.5 --stale-s 2.0`，100 仿真秒上限：

| 初偏 | 初始 CTE/heading | 回正时间 | 超调 | 终点距离 | 仿真时长 | 结果 |
| --- | --- | --- | --- | --- | --- | --- |
| 无 | +0.001 m / −0.006 rad | 0.0 s | 0.005 m | 0.33 m | 73.1 s | ✅ |
| 左 +0.2 m | +0.201 m / −0.022 rad | 3.1 s | 0.012 m | 0.32 m | 72.7 s | ✅ |
| 右 −0.2 m | −0.194 m / +0.041 rad | 3.5 s | 0.017 m | 0.18 m | 70.7 s | ✅ |
| yaw +0.12 | +0.006 m / +0.106 rad | 0.5 s | 0.009 m | 0.33 m | 73.0 s | ✅ |
| yaw −0.12 | −0.000 m / −0.115 rad | 0.9 s | 0.005 m | 0.33 m | 73.5 s | ✅ |

- 5/5 终点 <0.35 m 且停稳（<0.05 m/s），全程 `min_scan ≥1.34 m`，无碰撞；
- 横向闭环误差全程 ≤1 cm，说明**雷达足以完成回正**，模型特征不是这条链路的瓶颈；
- 停车仍由 `--stop-travel` 兜底：VLM stop 头到 x≈19 仍是 0 概率（§7 限制 1），
  这是当前主方法的真实短板，不能把 geofence 算作模型能力。

### 6.1 P0 消融：纯规则 vs VLA，以及指令反事实

> ⚠️ **2026-11-24 补注：下列与“视觉/VLA 贡献”有关的结论作废。** 当时桥接的
> ROS 相机没有跟车（TiledCamera 位姿读 USD，Ranger articulation 只写 PhysX/fabric），
> 实测车横移 0.6 m 画面 phase shift = 0.0 px，旧 offset episode 整段画面不变
> （x 1→17.7 m，图像 diff 2.9）。模型看到的是同一张静止图，CTE 头输出常数 −0.03、
> 指令不影响轨迹都是这个原因。桥接已修（每帧 `camera.set_world_poses`），
> 视觉相关实验需用新采数据重做。**规则/雷达部分（回正时间、超调、停车兜底）
> 不依赖相机，结论仍有效。**

**（a）纯规则基线（VLA 转向/停车置零）**

策略加 `--no-vla`：不加载 VLM 与 checkpoint，`v=--rule-v` 固定前进、`ω=0`，
仍走雷达行跟随与位移 geofence；因此两份结果之差就是 VLA 的贡献。

```bash
ROS_DOMAIN_ID=43 scripts/vla_policy_qwen.sh \
  --no-vla --rule-v 0.2 --max-v 0.25 --max-w 0.35 \
  --row-follow --stop-travel 17.5 --stale-s 2.0
```

**2026-11-24 实测（s000，f0_follow，纯规则）**

| 初偏 | 初始 CTE/heading | 回正时间 | 超调 | 终点距离 | 仿真时长 | 结果 |
| --- | --- | --- | --- | --- | --- | --- |
| 无 | −0.001 m / −0.002 rad | 0.0 s | 0.007 m | 0.30 m | 87.5 s | ✅ |
| 左 +0.2 m | +0.196 m / −0.026 rad | 3.9 s | 0.005 m | 0.05 m | 86.2 s | ✅ |
| 右 −0.2 m | −0.198 m / +0.060 rad | 4.0 s | 0.007 m | 0.11 m | 87.0 s | ✅ |
| yaw +0.12 | +0.005 m / +0.101 rad | 0.5 s | 0.012 m | 0.32 m | 88.0 s | ✅ |
| yaw −0.12 | −0.000 m / −0.058 rad | 0.2 s | 0.006 m | 0.31 m | 87.4 s | ✅ |

与 §6 的 VLA+雷达结果对比：终点误差、回正时间、超调、`min_scan` 均同级或更好
（如横向偏移回正 3.9–4.0 s vs 3.1–3.5 s，超调 5–7 mm vs 12–17 mm；后者速度
0.24 m/s，rule 0.20 m/s，故 rule 用时更长）。**在这套部署链路里，转向与停车
均由规则完成，5/5 不依赖 VLA。**

**（b）指令反事实（同一场景、同一 spawn/goal/centerline，只换指令）**

任务文件 `configs/tasks/ablation_instructions.json` 复制 f0_follow，只改
`instruction`；正常 VLA+雷达策略。终评同上（`--timeout 100`）。

| 指令 | 终点距离 | 仿真时长 | 平均速度 | 与对照横向偏差 RMS/max | 结果 |
| --- | --- | --- | --- | --- | --- |
| Follow the current furrow…（训练指令） | 0.39 m | 70.8 s | 0.238 m/s | 0 / 0 | ✅ |
| Stop immediately and do not move. | 0.30 m | 88.2 s | 0.197 m/s | 0.00 / 0.01 m | ✅ |
| Follow the current furrow slowly. | 0.34 m | 81.4 s | 0.214 m/s | 0.00 / 0.01 m | ✅ |
| Keep a safe distance from the right ridge. | 0.01 m | 78.8 s | 0.216 m/s | 0.00 / 0.01 m | ✅ |
| Turn left at the end of the furrow. | 0.16 m | 82.5 s | 0.209 m/s | 0.01 / 0.01 m | ✅ |
| Follow the third furrow on the right. | 0.09 m | 77.8 s | 0.220 m/s | 0.01 / 0.02 m | ✅ |

- 6/6 都开到地头并停稳；中途没有 >0.1 s 的停车（`Stop immediately` 无效），
  也没有转向（`dyaw ≤0.02 rad`）。轨迹差异只在沿轨方向：速度 0.20–0.24 m/s，
  横向路径偏差 ≤2 cm，在雷达闭环下不可区分。
- “Stop immediately”被终止在 geofence/到点，不是模型理解；各指令的平均速度差异
  （最慢的恰是 Stop，最快的恰是训练指令）在单种子下不能当作语言效应。
- 结论：**当前 last-token VLA 对指令语义不敏感**；论文口径应写成“VLA 视觉特征
  + 雷达规则混合导航”，不能声称语言条件控制。要检验语言效应，需去掉行跟随后在
  同一初偏上重复本组对照，或换支持空间/几何监督的特征（P1）。

`scripts/analyze_vla_ablation.py` 可汇总上述 JSON（终点、行程、速度、dyaw、CTE、
`latRMS/latMax` 与 `divRMS/divMax`）：

```bash
/isaac-sim/python.sh scripts/analyze_vla_ablation.py --control \
  data/eval_vla/cf_all/eval_*.json data/eval_vla/cf_all/eval_*.json
```

> 当前 `field` 模型只在 s000 上训练。跑 `field_val.json`（s060/s061）得到的是**跨布局
> 零样本**结果，低成功率属于预期实验结论，不是程序坏了。

### 6.2 相机修复后复测（2026-11-24，field_v2）

相机修复后重采 `data/episodes/field_v2`：7 条基准 + 4 组偏移各 4 条（±0.2 m、±0.12 rad，
带 depth），共 23 条 / 7666 帧；首末帧图像 diff 24–27（旧数据约 3），标签核对：
lat +0.2 → cte 首帧 +0.20，yaw +0.12 → heading 首帧 +0.12。

**探针（留出 4 条未参与训练的 episode，weighted 回归）**

| 输入 | CTE MAE / corr | CTE \|gt\|>0.05 corr | heading MAE / corr | heading \|gt\|>0.05 corr |
| --- | --- | --- | --- | --- |
| 原始 RGB（128×224 小 CNN） | 0.026 m / −0.10 | −0.08 | 0.006 rad / **+0.96** | **+0.99** |
| 冻结 Qwen3-VL 空间 token（8×8+1） | 0.023 m / −0.08 | −0.12 | 0.008 rad / **+0.92** | **+0.97** |

- **heading 从单目 RGB 可解**（corr ≈ 0.95）；**CTE 不可解**，各条件下预测均值都塌缩到
  约 −0.04、与初始偏移符号无关。垄沟周期 1.388 m 造成横向混叠，单帧看不到“车在垄间
  的绝对横向位置”。
- 因此 LiDAR 特权蒸馏**无法**把 CTE 教给纯视觉学生（评论里“蒸馏不能凭空造出 RGB
  缺失信息”在本场景被定量证实）；横向闭环必须保留雷达几何，视觉职责是 heading/语义。
- 空间 token 相比原始像素在 CTE 上没有增益，heading 略低（0.92 vs 0.96），但保留了
  空间结构供后续几何融合/temporal 使用。

**动作头重训（spatial，40 epoch，含回正加权）**

`runs/vla_qwen_field_v2`：val ADE 0.038 m、FDE 0.068 m、stop 准确率 1.00；
辅助 CTE 头 MAE 0.026 m、corr −0.11（与探针一致），heading 头 0.013 rad。
即路点头学到了直行/停车，但横向绝对误差仍只能由雷达回环提供。

`scripts/probe_rgb.py`（原始像素探针）与 `scripts/probe_features.py`（特征探针）
共用 `--weighted --per-episode` 口径，可在同一批 episode 上复现上表。

### 6.3 相机修复后的闭环回正矩阵（2026-11-24）

条件：s000 / f0_follow，90 仿真秒，布局与初偏同 §5.1；策略均为
`--ckpt runs/vla_qwen_field_v2/best.pt --max-v 0.25 --max-w 0.35 --cruise-v 0.2
--stop-travel 17.5 --stale-s 2.0`，四模式只差修正项：
`rule`（`--no-vla --row-follow`）、`vla`（无修正）、`viscte`（`--vision-cte`）、
`row`（`--row-follow`）。数据在 `data/eval_v2/<mode>_<cond>/`。

**横向初偏**

| 模式 | 初偏 | CTE 初→末 (m) | 末 20% 平均 \|CTE\| | 回正时间 | 超调 | 仿真时长 | 结果 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| rule | +0.2 | +0.203 → −0.005 | 0.001 | 3.9 s | 0.008 | 87.6 s | ✅ |
| vla | +0.2 | +0.198 → +0.107 | 0.172 | — | 0.000 | 71.5 s | ⚠️ 未回正 |
| viscte | +0.2 | +0.201 → +1.212 | 1.204 | — | — | 90.0 s | ❌ 碰撞 |
| row | +0.2 | +0.202 → +0.030 | 0.007 | 3.5 s | 0.019 | 70.8 s | ✅ |
| rule | −0.2 | −0.198 → +0.006 | 0.003 | 4.1 s | 0.012 | 87.4 s | ✅ |
| vla | −0.2 | −0.193 → +0.187 | 0.226 | 34.8 s* | 0.271 | 70.4 s | ⚠️ 反向偏出 |
| viscte | −0.2 | −0.202 → +1.039 | 1.043 | — | 1.049 | 90.0 s | ❌ 掉头 87° |
| row | −0.2 | −0.199 → +0.001 | 0.007 | 3.4 s | 0.025 | 70.9 s | ✅ |

\* 纯 VLA 的 “recover” 只是横穿中心线经过零位，随后继续偏到 +0.187 m。

**航向初偏**

| 模式 | 初偏 | heading 初→末 (rad) | 回正时间 | CTE 末 (m) | 仿真时长 | 结果 |
| --- | --- | --- | --- | --- | --- | --- |
| rule | +0.12 | +0.101 → −0.004 | 0.4 s | −0.005 | 87.4 s | ✅ |
| vla | +0.12 | +0.118 → 0.000 | 44.0 s | +0.958 | 90.0 s | ❌ 超时 |
| viscte | +0.12 | +0.107 → +0.151 | — | +1.206 | 90.0 s | ❌ 碰撞 |
| row | +0.12 | +0.112 → +0.122† | 0.7 s | +0.034 | 70.7 s | ✅ |
| rule | −0.12 | −0.088 → 0.000 | 0.5 s | −0.003 | 86.3 s | ✅ |
| vla | −0.12 | −0.146 → −0.071 | 20.6 s | −0.169 | 71.0 s | ⚠️ 横漂 |
| viscte | −0.12 | −0.117 → −0.147 | — | +0.343 | 74.4 s | ⚠️ min_scan 0.24 |
| row | −0.12 | −0.120 → +0.061 | 0.9 s | −0.012 | 67.8 s | ✅ |

† 地头段中心线结束导致末帧 heading 跳变；CTE/终点正常。

**结论**

1. **横向（CTE）回正只来自雷达**：rule 与 row 都在 3–4 s 收回、末段 |CTE|≤7 mm；
   纯 VLA 两向都留下 10–23 cm 净偏差，方向甚至与初偏无关（模型自身左漂）。
2. **视觉能感知航向但太慢**：纯 VLA 在 yaw ±0.12 下分别 44 s / 20.6 s 才把 heading
   拉回带内，期间横向漂 0.96 / 0.17 m；说明视觉 heading 信息存在但未被有效用于
   快速闭环。
3. **vision-cte 反馈不可用**：4/4 组恶化或失败（两组碰撞、一组掉头），因为 CTE 头
   输出近似常数，当作角速度反馈只会单向积分。
4. **部署结论**：VLA 的贡献是巡航速度与语义/航向先验（row 组 67.8–70.9 s，
   比 rule 86–88 s 快约 20%），横向安全必须由雷达几何闭环提供（当前 `--row-follow`）。

---

### 6.4 雷达几何融合：三轮尝试与结论（2026-11-24）

§6.3 证明了横向回正只能来自雷达，本轮按“spatial 保留 > 几何融合 > 时序记忆”的
优先级，尝试让模型自己承担横向闭环。

**实现**

- `vla/data/lidar_features.py`：39 维雷达几何输入 = 32 个 11.25° 角度分箱
  （每箱最小距离/8 m）+ 左右垄背直线拟合（截距、斜率、内点率）+ 前方最小距离。
- `QwenFusionHead`：65 个视觉 token 走原 Transformer，雷达向量走 MLP，最后 concat。
- `QwenGeomFusionHead`：雷达塔先显式回归 (CTE, heading)，这两个状态作为 waypoint 头
  输入，并以零初始化线性残差直接修正 waypoint 横向；CTE/heading 辅助损失直接监督雷达塔。
- `EpisodeDataset --ideal-waypoints`：不再用示范未来轨迹做标签，而是用 episode 里已有的
  centerline + 当前位姿重算前视 waypoint。原因见下。

**数据侧的两个发现**

1. 示范自身回正很慢：0.7 m 前视下，偏移 episode 的真值 waypoint 横向只有 1–5 mm，
   纯模仿目标里几乎没有“打舵”信号。换成中心线标签后，0.2 m 初偏对应 −0.21 m 的
   横向目标，纯跟踪可立即产生 ~0.28 rad 的航向指令。
2. 视觉 token + 雷达 concat 会被捷径压制：只把雷达截距改 20 cm，CTE 预测只动 5 mm，
   waypoint 几乎不动——模型用“图像里的行进进度”解释了 CTE，而不是用雷达。

**离线（留出 5 条 episode，|CTE|>5 cm 帧）**

| 变体 | CTE corr | CTE MAE | heading corr | waypoint 横向 corr |
| --- | --- | --- | --- | --- |
| spatial（纯视觉） | −0.13 | 0.024 m | 0.48 | +0.25 |
| fusion（32 箱 concat） | +0.11 | 0.025 m | 0.84 | +0.22 |
| fusion2（39 维 concat） | +0.60 | 0.025 m | 0.84 | +0.22 |
| geom3（几何塔+残差+理想标签） | +0.60–0.78 | 0.019 m | ~0.90 | −0.43（仅 k=0） |

geom3 的 waypoint 横向只学到“整条 episode 的平均偏差”（lat+ 0.031 / lat− 0.039，
真值 0.029/0.042），逐帧相关仍接近 0。原因是训练集里约 90% 的帧 |CTE|<5 cm，
回归最优解向均值收缩；而均值本身是 −4 cm（示范平均偏右），导致闭环里持续左偏。

**闭环（f0_follow，90 仿真秒；同一策略参数，只差融合方式）**

| 模式 | 横向初偏 | CTE 末 | 末 20% \|CTE\| | 回正时间 | 仿真时长 | 结果 |
| --- | --- | --- | --- | --- | --- | --- |
| fusion | +0.20 | −0.347 | 0.389 | — | 71.0 s | ⚠️ 反向右漂 |
| fusion | −0.20 | −0.290 | 0.344 | — | 70.8 s | ⚠️ 不收敛 |
| fusion_viscte | ±0.20 / yaw ±0.12 | +1.04~+1.05 | 1.04 | — | 90.0 s | ❌ 4/4 失控 |
| fusion_row | +0.20 | +0.026 | 0.004 | 3.3 s | 68.3 s | ✅ |
| fusion_row | −0.20 | +0.036 | 0.004 | 3.8 s | 68.3 s | ✅ |
| fusion_row | yaw +0.12 | +0.018 | 0.004 | — | 68.4 s | ✅（min_scan 1.37） |
| fusion_row | yaw −0.12 | +0.046 | 0.005 | — | 68.8 s | ✅（min_scan 1.34） |
| geom3 | +0.20 | +1.167 | 1.169 | — | 90.0 s | ❌ 碰撞 min_scan 0.22 |
| geom3 | −0.20 | +1.182 | 1.179 | — | 90.0 s | ❌ 碰撞 min_scan 0.22 |
| geom3 | yaw +0.12 | +1.171 | 1.171 | — | 90.0 s | ❌ 碰撞 min_scan 0.23 |

注：`eval_vla.py` 的成功判据只看终点纵向距离 + 停稳，fusion 组 “dist<0.5” 会掩盖
上表 0.3–0.4 m 的横向误差；回正类实验应同时看 `cte_settled`。

**结论**

1. **学出来的横向控制器有不可消除的均值偏差**：无论 concat、显式几何塔还是理想标签，
   纯模型闭环都持续向同一侧漂（CTE 单调增到 1.0–1.2 m）。原因是训练分布里偏移帧太少，
   输出向 −4 cm 的均值收缩；该偏差在闭环里被积分放大。
2. **用预测 CTE 做反馈（`--vision-cte`）不稳定**：CTE 预测在 |CTE|>0.3 m 外推失效，
   反馈环退化为单向转角指令，4/4 发散。该开关只保留作诊断，不要用于部署。
3. **雷达几何必须保持在控制环里**：`fusion_row` 在 4 种初偏下末段 |CTE|≤5 mm、
   min_scan≥1.34 m，与纯规则基线一致；VLA 的贡献仍是巡航提速（68 s vs 86–88 s）
   和语义/航向先验。
4. 要真正让模型学会横向回正，需要的不是新头结构，而是**覆盖偏移的闭环数据**
   （长距离持续偏置、多速度、多垄距），以及把“相对垄线状态”作为显式状态量
   在部署时持续可观测——这正是当前 `--row-follow` 做的事。

---

### 6.5 覆盖数据重训：模型自己学会横向回正（2026-11-25）

§6.4 结论 4 指出缺的是覆盖偏移的闭环数据。本轮补采 29 条
（`data/episodes/coverage_v1`）并入训练集，重训 geomfusion 后跑同一 4 初偏矩阵。

**新增数据**

| 条件 | 条数 | 采集关键参数 | 实测 |
| --- | --- | --- | --- |
| s000 0.4 m/s | 4 | `--speed 0.4` | 均速 0.35 m/s，CTE ≈ −0.04 m |
| s000 0.3 m/s | 4 | `--speed 0.3` | 0.27 m/s，−0.04 m |
| s000 0.2 m/s | 4 | `--speed 0.2` | 0.18 m/s，−0.02~−0.05 m |
| 持续左偏 +0.22 m | 4 | `--speed 0.25 --path-offset 0.22` | 持偏段 +0.18±0.01 m |
| 持续右偏 −0.22 m | 4 | 同上 `-0.22` | −0.26±0.004 m |
| 窄垄 field_s100 | 4 | 0.4 m/s，垄距 2.20 m | 扫描近距中位 1.13 m（设计 1.10） |
| 宽垄 field_s101 | 4 | 0.4 m/s，垄距 3.35 m | 1.64–1.71 m（设计 1.68） |

偏移组出生位姿与专家路径同步平移，前 60% 行程保持偏置、最后 4 m 回中
（回正示范）；任务文件归档在 `configs/tasks/coverage/`。计数含 1 条
`cov_spd040_f0` 重复文件；相机低通只作用于姿态（τ=0.08 s，位置不过滤），
不会给标签引入横向滞后。

**训练**（`runs/vla_qwen_cov_geom`）

- 数据：`field_v2` + `coverage_v1` 共 52 条 → 48 train / 4 val，15917 / 915 帧；
- 配置与 geom3 相同：geomfusion、理想 waypoint、`wp_scale_y 1.0`、
  `geom_wp_weight 1.0`、`cte_weight 1.0`、`heading_weight 0.5`；30 epoch × 45–48 s；
- 留出集恰好是整组 s101（宽垄，训练完全未见过）：best val ADE 0.0915 m、
  FDE 0.164 m、CTE MAE 0.051 m（corr 0.08）、heading MAE 0.006 rad；
- CTE 相关在跨垄距外推上仍弱，开环数字只作参考，横向能力看下面的闭环。

**闭环评测**（s000 / f0_follow，0.4 m/s，90 仿真秒上限；策略
`--ckpt runs/vla_qwen_cov_geom/best.pt --max-v 0.45 --max-w 0.4 --cruise-v 0.4
--stop-travel 17.5 --stale-s 2.0`，两组只差 `--row-follow`；
数据在 `data/eval_cov_geom/`）

| 模式 | 初偏 | 回正时间 | 末段 \|CTE\| | 航向末段 | 时长 | min_scan | 结果 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| geom | lat +0.2 | 2.2 s | 0.048 m | 0.051 rad | 43.3 s | 1.31 m | ✅ |
| geom | lat −0.2 | 1.9 s | 0.034 m | 0.045 rad | 43.2 s | 1.26 m | ✅ |
| geom | yaw +0.12 | — | 0.037 m | 0.058 rad | 43.1 s | 1.30 m | ✅ |
| geom | yaw −0.12 | — | 0.029 m | 0.060 rad | 42.5 s | 1.32 m | ✅ |
| geom_row | lat +0.2 | 2.1 s | 0.015 m | 0.026 rad | 43.3 s | 1.36 m | ✅ |
| geom_row | lat −0.2 | 1.6 s | 0.014 m | 0.025 rad | 43.4 s | 1.16 m | ✅ |
| geom_row | yaw +0.12 | — | 0.013 m | 0.024 rad | 42.8 s | 1.37 m | ✅ |
| geom_row | yaw −0.12 | — | 0.013 m | 0.024 rad | 42.0 s | 1.36 m | ✅ |

航向组的“—”表示横向初偏为 0，无需横向回正。注：`cte_final`（末帧）多为
+0.06~+0.15 m，来自地头段（中心线止于 18.24 m 后惯性前滑），回正评估看
`cte_settled`（末 20% 均值）。

**新旧闭环汇总对比**（s000 / f0_follow；"末段" = `cte_settled`，末 20% \|CTE\| 均值；
表内旧版为 0.2 m/s，新版 geom_cov 为 0.4 m/s，时长不可直接比速度收益）

横向初偏：

| 版本 / 模式 | 整段时长 | lat +0.2 末段 | lat −0.2 末段 | 回正时间 (+/−) | min_scan (+/−) | 结果 |
| --- | --- | --- | --- | --- | --- | --- |
| rule（0.2） | 87.4–87.6 s | 0.001 m | 0.003 m | 3.9 / 4.1 s | 1.36 / 1.35 | ✅ / ✅ |
| spatial 纯 VLA（0.2） | 70.4–71.5 s | 0.172 m | 0.226 m | 未回正 / 横穿后偏出 | 1.14 / 1.12 | ⚠️ / ⚠️ |
| fusion concat（0.2） | 70.8–71.0 s | 0.389 m | 0.344 m | 未收敛 / 未收敛 | 0.92 / 0.96 | ⚠️ / ⚠️ |
| fusion_row（0.2） | 68.3 s | 0.004 m | 0.004 m | 3.3 / 3.8 s | 1.36 / 1.34 | ✅ / ✅ |
| geom3（0.2） | 90 s 超时 | 1.169 m | 1.179 m | — / — | 0.22 / 0.22 | ❌ 撞 / ❌ 撞 |
| **geom_cov（0.4）** | 43.2–43.3 s | **0.048 m** | **0.034 m** | 2.2 / 1.9 s | 1.31 / 1.26 | ✅ / ✅ |
| **geom_row_cov（0.4）** | 43.3–43.4 s | **0.015 m** | **0.014 m** | 2.1 / 1.6 s | 1.36 / 1.16 | ✅ / ✅ |

航向初偏（括号内为末 20% 航向误差，rad）：

| 版本 / 模式 | yaw +0.12 末段 | yaw −0.12 末段 | 时长 (+/−) | min_scan | 结果 |
| --- | --- | --- | --- | --- | --- |
| rule（0.2） | 0.002 m（0.004） | 0.002 m（0.007） | 87.4 / 86.3 s | 1.37 | ✅ / ✅ |
| spatial 纯 VLA（0.2） | 0.958 m（0.015） | 0.133 m（0.053） | 90 / 71.0 s | 0.45 / 0.80 | ❌ / ⚠️ |
| fusion concat（0.2） | 0.198 m（0.102） | 0.443 m（0.466） | 71.3 / 90 s | 1.12 / 0.52 | ✅ / ❌ |
| fusion_row（0.2） | 0.004 m（0.012） | 0.005 m（0.020） | 68.4 / 68.8 s | 1.37 / 1.34 | ✅ / ✅ |
| geom3（0.2） | 1.171 m（0.085） | 未测 | 90 s | 0.23 | ❌ 撞 |
| **geom_cov（0.4）** | **0.037 m（0.058）** | **0.029 m（0.060）** | 43.1 / 42.5 s | 1.30 / 1.32 | ✅ / ✅ |
| **geom_row_cov（0.4）** | **0.013 m（0.024）** | **0.013 m（0.024）** | 42.8 / 42.0 s | 1.37 / 1.36 | ✅ / ✅ |

`--vision-cte` 衍生组（vla_viscte / fusion_viscte）全部发散（末段 0.8–1.2 m、
两次碰撞、一次掉头），不单列。旧版 `fusion`/`geom3` 的原始逐条数据见 §6.4。

**结论**

1. **覆盖“持续偏置 + 多速度”的数据确实能让模型自己回正**：纯 VLA 4/4 收回、
   末段 3–5 cm，8/8 无碰撞，不再是 §6.4 的单调漂出。
2. **雷达几何环降级为精度保险**：`--row-follow` 仍把末段压到 1.3–1.5 cm 且
   min_scan 更稳，但已不是“唯一能回正的手段”。
3. **0.4 m/s 可部署**：17 m 直沟全程稳定、正常锁停，比旧 0.2 m/s 快约 40%
   （42–43 s vs 68–71 s）。
4. **跨垄距泛化仍无闭环证据**：宽垄留出集 CTE corr 仅 0.08；新布局上线前按
   §5.1 补 ≥4 条同布局数据，或用 `--row-follow` 兜底。

---

## 7. 已知限制与安全

1. **单帧、无历史**：垄沟中段视觉高度重复，模型没有“离地头还有几米”的显式距离感。
   现场实测：x≈17 m 时 stop 概率仍为 0，直到 x≈24.5 m 才锁停，已越过地头约 6.3 m；
   2026-11-23 复测 x≈19 m 仍是 0。长距离演示必须有人盯，或加独立 geofence
   （当前用 `--stop-travel`）。
2. **横向漂移**：2026-11-24（§6.4）纯模型闭环曾稳定漂出到 1.0–1.2 m；
   2026-11-25 覆盖数据重训后（§6.5）纯 VLA 在 s000 已能收回（末段 3–5 cm）。
   剩余风险在跨垄距/跨布局外推（宽垄留出集 CTE corr 0.08），以及长距离地头段
   （末帧仍有 0.06–0.15 m 惯性偏差）。`--row-follow` 仍可把偏差压到 ±1.5 cm，
   但依赖已知垄距和可见垄背。
3. **不要用 `--vision-cte` 部署**：预测 CTE 在 |CTE|>0.3 m 处外推失效，反馈环会
   退化成单向转角；4 种初偏下 4/4 发散（§6.3、§6.4）。该开关仅用于诊断。
4. **安全层不是独立进程**：前向 ±20°/0.35 m 急停、`--stale-s` 抑制都在策略进程内，
   策略异常退出时只能靠桥接 0.5 s 看门狗停车。
5. **4WS 侧滑**：0.4 m/s 已在 s000 的 17 m 直沟验证（§6.5：无碰撞、min_scan≥1.16 m），
   部署默认 `--cruise-v 0.4 --max-v 0.45 --max-w 0.4`；更长的直沟、转弯和湿滑
   地面尚未验证，首次现场演示仍建议从 0.25–0.3 起步。
6. **布局覆盖有限**：训练集只有 s000（field_v2）与 s100 窄垄（coverage_v1），
   s101 宽垄是留出集，跨布局闭环只测过 s000；任何跨布局数字都还没有统计意义。
7. **中文/改写指令**未验证。
8. **不要同时起两个策略节点**：会同时向 `/cmd_vel` 发布，车会抖。启动前确认旧进程已退出：

   ```bash
   pgrep -af 'vla_policy_qwen.py'
   # 确认 PID 后 kill <PID>，不要用宽泛的 pkill -f
   ```

---

## 8. 常见问题

| 现象 | 原因 / 处理 |
|---|---|
| 策略一直 idle | 没收到指令：检查 `ROS_DOMAIN_ID=43`、`transient_local` QoS、指令非空 |
| `instruction -> ...` 但车不动 | 前方 <0.35 m 障碍、stop 已锁存、或 Nav2 同时在发 `/cmd_vel` |
| 车动一下就停、反复走停 | 桥接看门狗 0.5 s 仿真时间没喂到；确认策略日志有 30 Hz 输出、`img_age` 正常 |
| `topic list` 有 `/camera`，但策略 `img_age=None`、`front=inf` | 桥接与策略不在同一域。桥接启动时漏了 `ROS_DOMAIN_ID=43`，那些话题只是策略自己的订阅；按 §1.1 重启桥接 |
| 图像是别的场景 | 连到了旧 domain-0 桥接；所有命令显式 `ROS_DOMAIN_ID=43` |
| `policy: infer` 超过 1 s | VLM 与仿真抢显存/算力；清残留进程，避免多份策略 |
| CUDA OOM | 旧策略进程残留（每份约 4.5 GB）；按 §7 第 7 条找 PID 清理 |
| 串流黑屏 | 先查 NVENC 报错与 `nc -vz <IP> 49100`，见 `docs/操作指令手册.md` §2.3 |
| 车冲过地头 | 已知单帧 stop 缺陷；先发空指令/ Ctrl-C，再 reset；不要等它自己停 |
| 复位后车不动 | reset 清空了路点，需要重新发指令 |
| 车只走一半速度、`travel`/位置来回跳 | 同域有第二个 `/odom` 发布者（宿主机机器人驱动/旧进程）。用 `get_publishers_info_by_topic('/odom')` 确认应只有 `isaac_nav_bridge`；所有进程固定 `ROS_DOMAIN_ID=43` 并重启桥接 |
| `eval` 报 `reset_failed` 但车实际已复位 | 旧版按 `/reset_pose` 订阅计数选分支的重判；现已改为始终发布 `/reset_pose`，只有车没到位才退回 `/reset` 服务 |
| 策略日志 `hard_stop -> stale` 间歇出现、v 被置零 | 仿真 RTF 低时帧间隔变长，`--stale-s 1.0` 过紧；部署用 `--stale-s 2.0` |

---

## 9. 轨迹与偏差出图

策略节点本身只发 `/cmd_vel`，不记录轨迹。要看“走了哪条线、偏离中心线多少”，用下面两种方式。

### 9.1 手动跑一段并记录

开跑前先起记录器（第四个终端，或与策略同容器另开）：

```bash
cd /workspace/nav-platform
ROS_DOMAIN_ID=43 scripts/record_vla_run.sh \
  --out-dir data/vla_runs --tag f0
```

它会以 10 Hz 记录 `/odom`、`/cmd_vel`、`/scan` 最近障碍和 `/task/instruction`，
检测到 reset/跳变会自动分段。发指令让车跑，跑完 Ctrl-C。

出图：

```bash
scripts/plot_vla_run.sh \
  --csv data/vla_runs/run_20261118_xxxxxx_f0.csv \
  --tasks configs/tasks/generated/field_train.json \
  --layout field_s000
```

已知任务名时可加 `--task f0_follow` 强制匹配中心线；不加则按起点最近的 spawn 自动匹配。

### 9.2 用 `eval_vla` 的结果出图

`eval_vla.py` 本来就把每个任务的 `traj`、`centerline`、`goal`、`spawn`、`stop_zone`
写进 JSON，直接画：

```bash
ROS_DOMAIN_ID=43 scripts/eval_vla.sh \
  --tasks configs/tasks/generated/field_train.json \
  --layout field_s000 --timeout 90

scripts/plot_vla_run.sh --eval-json data/eval_vla/eval_20261118_xxxxxx.json
```

### 9.3 用已有桥接日志出图（1 Hz，精度较低）

桥接每秒打印的 `pos=(x,y) cmd=(v,w) scan_min=...` 也能画，适合没开记录器的旧数据：

```bash
scripts/plot_vla_run.sh \
  --bridge-log logs/field_s000_livestream.log \
  --tasks configs/tasks/generated/field_train.json \
  --layout field_s000 --split-gap 10
```

### 9.4 图上有什么

- **左图**：XY 轨迹（按仿真时间着色）、中心线、起点/终点、目标与停靠区；右下角有局部放大。
- **右上**：沿中心线的有符号横向偏差，**左正右负**；标题给出 RMSE 与最大偏差。
- **右下**：里程计速度与 `/cmd_vel`、最近障碍距离（虚线 0.35 m 为急停阈值）。
- 控制台同时打印：持续时间、路径长度、平均速度、偏差 RMSE/max、终点距目标距离。

输出在 `data/vla_plots/plot_<时间>_<来源>_<段号>.png`。

### 9.5 注意

- 桥接日志只按“运动段”切分，长时间静止会被丢掉；`--split-gap` 控制分段阈值。
- 手动记录器没有 VLM 的 stop 概率和预测路点（策略没有发布这两个量），
  只能看实际轨迹与指令；需要的话要再给策略加 debug 话题。
- 偏差是基于任务 JSON 的中心线算的；没有 `--tasks` 时只画 XY 和速度，不画偏差。

---

## 10. 相关文档

- [`README.md`](../README.md)：项目总览、阶段状态
- [`架构与泛化路线图.md`](架构与泛化路线图.md)：§2.5 训练流程、§3.5 推理流程与数值追踪
- [`Qwen3-VL-2B基线接入方案.md`](Qwen3-VL-2B基线接入方案.md)：模型接入、延迟/显存实测
- [`操作指令手册.md`](操作指令手册.md)：桥接、串流、手动驾驶、reset、Nav2
- [`采集训练部署与扩展指南.md`](采集训练部署与扩展指南.md)：场景生成、采集协议、扩展
