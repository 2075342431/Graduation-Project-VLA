# VLA 最小闭环：果园单相机、Nav2 专家、树干旁停车

> **2026-11-18 更新**：本文描述的是已退役的 ResNet18 + MiniLM 版本；`vla/model.py`、`vla/text.py`、
> `scripts/train_vla.py`、`scripts/vla_policy.py` 已删除。当前主方法（冻结 Qwen3-VL-2B + 轻量动作头）
> 见 [`Qwen3-VL-2B基线接入方案.md`](Qwen3-VL-2B基线接入方案.md) 与
> [`架构与泛化路线图.md`](架构与泛化路线图.md)。本文保留的是仍然适用的采集协议、动作表示与评测口径。

目标：在现有 Isaac 果园（3 棵树）里，用 Nav2 当专家采集示范，训练一个**单前视相机 + 语言指令 + 目标点 → 局部路点**的小型 VLA，并让它替代 Nav2 直接输出 `/cmd_vel` 完成闭环导航。先跑通“采集 → 训练 → 仿真部署 → 评测”，再逐步换 AutoVLA、加多场景与语言泛化。

这不是完整复现 3B 自动驾驶 VLA。第一版刻意做小：数据效率高、训练分钟级、闭环容易调，适合作为论文里逐层递进的实验底座。模型接口（RGB、指令、目标、未来局部轨迹）与 AutoVLA 的输入输出语义一致，后续可替换主干/动作头。

---

## 1. 系统拓扑

```
宿主机 Nav2 (nav2-x11 容器)                 Isaac 容器
┌──────────────────────┐          ┌───────────────────────────┐
│ NavigateToPose       │          │ step2_ros2_bridge.py      │
│  └─ controller ──/cmd_vel──►     │  ├─ /odom /scan /camera   │
│                      │◄──/odom──│  ├─ /reset                │
└──────────────────────┘          │  └─ Ranger Mini 4WS        │
                                  └───────────────────────────┘
        ▲                                      ▲
        │ /navigate_to_pose                    │ /camera /odom /scan /cmd_vel
        │                                      │
┌───────┴──────────────┐          ┌────────────┴──────────────┐
│ collect_episodes.py  │          │ vla_policy.py             │
│ 逐任务 reset→goal→录 │          │ 模型→路点→纯跟踪→/cmd_vel │
└──────────────────────┘          └───────────────────────────┘
                                             ▲
                                  eval_vla.py 发指令/目标、统计成功率
```

**关键约束**：训练/推理阶段 Nav2 不能再往 `/cmd_vel` 发指令，否则会和策略打架。评测前停掉 Nav2 bringup（或至少停 controller server）。

---

## 2. 文件与命令

| 文件 | 作用 |
|---|---|
| `configs/tasks/orchard_approach.json` | 6 条“到树干旁停车”任务 + 中英文指令 |
| `scripts/collect_episodes.py` / `.sh` | Nav2 专家采集，写 HDF5 |
| `vla/data/episode_dataset.py` | HDF5 → (RGB, 指令, 目标, 速度, 未来路点) |
| `vla/model.py` | **已删除**：旧 ResNet18 + MiniLM + MLP 路点策略 |
| `vla/text.py` | **已删除**：旧 MiniLM 指令嵌入 |
| `scripts/train_vla.py` / `.sh` | **已删除**：旧行为克隆训练，现用 `train_vla_qwen.py` / `.sh` |
| `scripts/vla_policy.py` / `.sh` | **已删除**：旧闭环推理节点，现用 `vla_policy_qwen.py` / `.sh` |
| `scripts/eval_vla.py` / `.sh` | 逐任务闭环评测 |

采集前确认三件事：

```bash
# 1) Isaac 桥接（无画面，一直跑）
cd /workspace/nav-platform
scripts/step2_run.sh --robot ranger --headless

# 2) 宿主机 Nav2 容器里 bringup（地图/参数与阶段 5 相同）
ros2 launch nav2_bringup bringup_launch.py use_sim_time:=true \
  map:=/workspace/nav-platform/maps/orchard.yaml \
  params_file:=/workspace/nav-platform/configs/nav2/nav2_orchard.yaml

# 3) 冒烟：先采 1 条，确认 HDF5 有图、有 /cmd_vel
scripts/collect_episodes.sh --tasks configs/tasks/orchard_approach.json \
  --out data/episodes/orchard --max-episodes 1
```

### 采集完整数据

```bash
# 6 任务 × 5 轮；任务间不回出生点，起始位姿更多样；目标点 ±0.15 m 抖动
scripts/collect_episodes.sh \
  --tasks configs/tasks/orchard_approach.json \
  --out data/episodes/orchard \
  --repeat 5 --continuous --goal-jitter 0.15
```

- 想每轮都回出生点：去掉 `--continuous`。
- 每个任务带 3 条英文/中文改写，采集时按轮次轮换，用来增加语言多样性。
- 想先小规模验证：`--repeat 1`（6 条，几分钟）。
- 超时默认每任务 90 仿真秒；headless 墙钟约 ×0.35，实际更久。
- 输出：`data/episodes/orchard/<task>_<时间>.h5` + `summary.json`。
- 只保留 `success=1` 的 episode 参与训练（默认行为）。

### 训练

```bash
scripts/train_vla.sh \
  --data data/episodes/orchard \
  --out runs/vla_bc_$(date +%m%d_%H%M) \
  --epochs 30 --batch 32
```

- 首次会下载 ResNet18（44 MB）与 MiniLM（约 90 MB）。
- 6×5 条约 3000 帧，RTX 5090 上每 epoch 几秒，30 epoch 通常 1–2 分钟。
- 产物：`best.pt`（按验证 ADE 选）、`last.pt`、`text_embeds.pt`、`summary.json`、`tb/`。
- 验证集按 episode 划分，避免相邻帧泄漏；指令按固定表嵌入并缓存在 checkpoint 里。
- 主方法默认 goal-free（不输入目标坐标，见 `scripts/train_vla.py`）；`--use-goal` 只用于 oracle 上界消融。

### 闭环评测

```bash
# 停掉 Nav2（关键：不能让 Nav2 继续发 /cmd_vel）
# 桥接保持运行

# 终端 1：策略节点（指令/目标由 eval 驱动发）
scripts/vla_policy.sh --ckpt runs/vla_bc_XXXX/best.pt --verbose

# 终端 2：逐任务评测
scripts/eval_vla.sh --tasks configs/tasks/orchard_approach.json \
  --out data/eval_vla --success-dist 0.5
```

单任务手动跑：

```bash
scripts/vla_policy.sh --ckpt runs/vla_bc_XXXX/best.pt \
  --instruction "Go to the middle apple tree and stop next to the trunk." \
  --goal 4.5 1.2
```

评测输出 `data/eval_vla/eval_<时间>.json`，逐任务记录：成功、终点误差、仿真耗时、最近雷达距离、是否碰撞（`min_scan < 0.30 m`）。

---

## 3. 数据格式（HDF5）

每条 episode 默认 5 Hz 采样图像，其他传感器保持原始频率，落盘时按图像时间做最近邻对齐。

| 字段 | 形状/类型 | 说明 |
|---|---|---|
| `rgb_jpeg` | `N` × vlen uint8 | 前视 RGB，JPEG q=88，解码后 640×360 |
| `depth_png` | `N` × vlen uint8 | 可选（`--depth`），16-bit 毫米 PNG，1×1 空图表示缺失 |
| `t` | `N` float64 | 图像仿真时间戳 |
| `goal_ego` | `N×3` | 目标在车体系 `(dx, dy, dist)`，米 |
| `odom_at_img` | `N×4` | 图像时刻的 `(x, y, yaw, v)` |
| `cmd_at_img` | `N×2` | 图像时刻的专家 `(v, ω)`（Nav2 `/cmd_vel`） |
| `odom` | `M×6` | 全速率 `(t, x, y, yaw, v, ω)`，用于生成未来路点 |
| `cmd` | `K×3` | 全速率专家指令 `(t, v, ω)` |
| `scan` | `N×360` | 对齐到图像时刻的雷达（可选 `--no-scan`） |
| attrs | — | `instruction`、`instruction_zh`、`task_type`、`target`、`success`、`goal_global`、相机内参等 |

训练标签由 `odom` 插值得到：当前时刻后 0.5、1.0、…、5.0 s 共 10 个未来位姿，变换到当前车体系。停车标签：距目标 < 0.35 m，或 episode 尾声且距目标 < 0.5 m。

---

## 4. 模型与训练目标

- **视觉**：ImageNet 预训练 ResNet18，输入 224×128（宽×高），输出 512 维。
- **语言**：冻结 `sentence-transformers/all-MiniLM-L6-v2`，对每条指令做 mean-pool + L2 归一化，得到 384 维；训练/推理共用同一张指令表。
- **状态**：车体系目标 `(dx, dy, dist)/5`、当前速度 `v`。
- **融合/输出**：512+256+3+1 → 256 → 10×2 路点 + 停车 logit + 辅助 `(v, ω)`。
- **损失**：路点 SmoothL1（按 5 m/2 m 归一化，近端权重更高）+ 0.5×停车 BCE + 0.2×辅助指令 SmoothL1。
- **推理控制**：在 10 个路点组成的折线上取 0.7 m 前视点做纯跟踪，速度由第一个路点位移得到并限幅；距目标 <0.5 m 时停车（停车头概率仅记录，用于诊断）；前向 ±20° 雷达 <0.35 m 立即急停。

这套结构是“VLA-lite”：语言和视觉直接进策略，动作是局部轨迹而非离散 token。它和 AutoVLA 的差别只在主干与动作表示，数据/评测协议可以复用。

---

## 5. 评测指标

第一版先看四个量（与论文中的任务指标对齐）：

| 指标 | 定义 | 当前实现 |
|---|---|---|
| 任务成功率 | 终点误差 < 0.5 m 且未碰撞 | `eval_vla.py` |
| 终点误差 | 结束时到目标点的欧氏距离 | `final_dist` |
| 碰撞代理 | 全程最小雷达距离 < 0.30 m | `min_scan` / `collided` |
| 效率 | 仿真耗时 | `duration_sim` |

后续再加：横向偏差（相对树行中心线）、停车精度、指令互换成功率（同一目标换不同说法）、无语言/无目标消融、跨场景（换树行间距/光照/树数）成功率。

---

## 6. 已知限制与下一步

当前限制：

- 只有 3 棵树、6 条任务；数据量和语言多样性都很少，第一版模型主要验证闭环可行性。
- 早期版本输入目标点向量，语言不是唯一条件；现在主方法已改为 goal-free（RGB + 指令 + 速度），oracle-goal 仅作上界对照。
- 采集依赖 Nav2 地图与 AMCL；起始位姿只能靠 `/reset` 或连续任务间接变化，没有任意 teleport。
- 单前视相机、无深度、无历史帧；AutoVLA 原版是 3 相机 × 4 帧 × 2 Hz。
- 训练只用成功 episode；失败/恢复数据暂未利用。
- 策略与 Nav2 共用 `/cmd_vel`，评测时必须停 Nav2。

建议顺序：

1. **把数据量做上去**：`--repeat 10 --continuous --goal-jitter 0.2`，先到 60 条；记录每条成功率。
2. **语言消融**：goal-free 主方法与 `--use-goal` oracle 对比，并评测同一目标换 3 种说法时成功率是否保持。
3. **加起点/目标多样性**：给桥接加 `/teleport`（PoseStamped），采集随机起点；或增加树行/树数。
4. **换动作表示**：把 10 个连续路点换成 Ranger codebook 的离散 token（`vla/autovla/` 已有 256-token 码本与解码器），接 Qwen2.5-VL-3B + LoRA。
5. **跨场景**：仓库/果园/新增树行做 zero-shot 与少样本微调对比。

---

## 7. 常见问题

- **采集时没有 `/cmd_vel` 数据**：Nav2 没在发指令，或 topic 被 remap；先在宿主机 `ros2 topic hz /cmd_vel` 确认。
- **HDF5 帧数很少**：桥接没开相机（缺 `--enable_cameras`）或 `/reset` 后没等定位稳定；看采集日志的“帧数不足，丢弃”。
- **训练报 `no usable frames`**：episode 全失败（默认过滤 success=1），加 `--include-failed` 或检查采集日志。
- **策略不动**：检查 `/task/instruction` 是否在训练指令表里（会打印 cosine 最近匹配）、`/vla/goal` 是否发布、`/cmd_vel` 是否被 Nav2 占用、雷达前方是否 <0.35 m。
- **策略画龙**：先降 `--max-v 0.25`、增大 `--lookahead 0.9`；仍不行说明训练数据/标签有偏，回看 `val ADE/FDE` 与采集轨迹。
