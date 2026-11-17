# 架构规划：面向多场景农业环境的 VLA 融合自主导航

> 对应论文题目：**面向多场景农业环境的视觉语言动作融合自主导航方法研究**
> （Vision-Language-Action Fusion for Autonomous Navigation Across Agricultural Environments）
> 平台：nav-platform（Isaac Sim 6.0.1 + IsaacLab 3.0 + ROS 2 Jazzy 桥接 + Ranger Mini 4WS）
> 状态：阶段 1/2/3/5 已完成（Nav2 基线可用、果园 5/5），本规划覆盖阶段 4（数据）与阶段 6（算法/训练）。

---

## 0. 任务与指标口径（先定死，后面全部围绕它）

### 0.1 任务定义

机器人接收 **前视 RGB + 语言指令 + 短时历史**，输出 **局部目标点（或速度指令）**，
在田地/果园/温室等农业场景中完成：

| 任务 | 描述 | 判定 |
|---|---|---|
| T1 通道跟随 | “沿通道前进到尽头”，从 A 开到 B | 终点 ≤0.3 m、朝向 ±15°、全程无碰撞/无急停 |
| T2 路口转向 | “到前方路口左转/右转” | 进入指定分支通道并继续行驶 ≥2 m |
| T3 目标停靠 | “停在左侧第三棵树旁” | 距指定地标 ≤0.5 m，静止 ≥2 s，朝向合理 |
| T4（可选）避障 | “绕过前方倒伏树干” | 通过障碍区且最近距离 ≥0.25 m |

### 0.2 指标定义（论文口径）

| 指标 | 定义 | 采集方式 |
|---|---|---|
| 通道跟随成功率 | T1/T2 成功任务数 / 总数 | 评测脚本判定 |
| 目标停靠成功率 | T3 成功任务数 / 总数 | 地标距离判定 |
| 路径横向偏差 | 到通道中心线的平均/最大距离（m） | 任务文件中的中心线折线 + `/odom` 轨迹 |
| 跨场景泛化成功率 | 在未见布局/未见光照/未见作物排列上的成功率 | 留出集评测 |
| 人工接管次数 | 安全层急停/人工覆盖次数 | `/safety/events` 计数 |
| 路径效率 | 实际路径长 / 中心线长度 | `/odom` 轨迹 |
| 推理频率 | 策略端到端 Hz（5090，bf16） | 节点内计时 |

### 0.3 平台现状（已具备 vs 缺口）

| 已具备 | 缺口（本规划要补） |
|---|---|
| 果园场景 + Ranger 4WS + 树干碰撞 | **只有 1 类场景**（缺田间垄道、温室过道） |
| ROS 桥接：`/clock /odom /tf /scan /camera/color /depth /cmd_vel /reset` | **阶段 4 数据记录未做**（无 HDF5/episode） |
| 相机内参（fx≈549.75，640×360）、仿真时间统一 | **无语言指令通道/指令体系** |
| SLAM 地图（warehouse/orchard）、Nav2 基线 5/5 | **无横向偏差指标、无安全层** |
| 评测框架 eval_nav2（任务 JSON + 逐任务 reset + 指标） | **无模型训练/推理代码** |
| 实时流 + 跟车相机（演示用） | 长跑时流会触发 Kit 建窗风暴，需避免 |

---

## 1. 总体架构

```
┌──────────────────────────── 场景层（Isaac Sim / IsaacLab） ────────────────────────────┐
│  果园(已有)  田间垄道(新)  温室过道(新)                                                 │
│  参数随机化：布局种子 / 行距树距 / 作物排列 / 光照(太阳角,强度,色温) / 材质 / 雾尘       │
│  确定性：固定 seed + 固定出生点 + 仿真时间驱动 → 可复现                                  │
└──────────────────────────────────────────┬─────────────────────────────────────────────┘
                                           │ PhysX / RTX
┌──────────────────────────── 接口层（ROS 2 桥接，已有） ────────────────────────────────┐
│  /clock  /odom  /tf /tf_static  /scan  /camera/color/image_raw  /depth  /cmd_vel  /reset │
│  新增：/task/instruction (std_msgs/String)   /cmd_vel_raw (策略输出)                     │
└───────────────┬───────────────────────────┬────────────────────────────┬───────────────┘
                │ 录制                       │ 在线推理                    │ 控制
┌───────────────▼──────────┐   ┌────────────▼───────────┐   ┌────────────▼─────────────┐
│ 数据层（阶段 4）         │   │ 模型层（VLA）          │   │ 控制与安全层              │
│ record_episodes.py       │   │ VLM(冻结/LoRA)         │   │ 安全节点：限速/急停/看门狗 │
│ episode.h5 + meta.json   │   │ + 时序融合 + 动作头    │   │ waypoint→pure pursuit     │
│ 指令模板/地标 GT         │   │ → waypoint / (v,w)     │   │ → 4WS 逆解（桥接已有）    │
│ 数据集划分 JSON          │   │ 5~10 Hz 推理           │   │ 接管事件记录              │
└───────────────┬──────────┘   └────────────┬───────────┘   └────────────┬─────────────┘
                │                           │                            │
┌───────────────▼───────────────────────────▼────────────────────────────▼─────────────┐
│ 评估层：eval_vla.py（复用 eval_nav2 框架）                                             │
│ 任务 JSON（含 instruction/goal/centerline/场景种子）→ 成功率/横向偏差/停靠/泛化/接管   │
│ 对照组：Nav2 基线 · 纯视觉 BC · 无语言 · 无历史 · 无增强 · 无特征对齐（消融矩阵）       │
└───────────────────────────────────────────────────────────────────────────────────────┘
```

**离线数据流**：场景 seed → 专家控制器（沿中心线的 pure pursuit + 语言任务）开一遍 → `record_episodes.py` 存 episode →
训练（行为克隆 + 辅助损失）→ 导出 checkpoint → 在线节点加载 → 闭环评测。

---

## 2. 场景与任务设计

### 2.1 场景清单（至少两类，建议三类）

| 场景 | 来源 | 关键要素 | 随机化维度 |
|---|---|---|---|
| 果园 | 现有 `assets/orchard` + 参数化扩展 | 成行果树、行间通道、地标（树序号/左右侧） | 行距 2.5–3.5 m、树距 1.5–3.0 m、树冠尺寸、3–6 行、光照 |
| 田间垄道 | 新增（primitive 程序化） | 作物垄（玉米/大豆简化植株）、地头转弯区、土壤纹理 | 垄宽 0.6–0.9 m、垄距、株距、作物高度、天空 |
| 温室过道 | 新增（primitive + 半透明顶棚） | 窄通道 1.2–1.8 m、两侧种植床、地标（花盆/床号） | 过道宽、床高、顶棚透光率、湿雾 |

实现方式：全部走 IsaacLab 场景配置 + 程序化生成（种子驱动），资产不够的部分用 primitive/现有作物资产拼装；
每个场景输出 `layout.json`（树/垄位置、光照参数、seed），保证复现与地标 GT 可计算。

### 2.2 数据划分（泛化测试的硬约束）

| 划分 | 用途 | 规则 |
|---|---|---|
| train | 训练 | 布局种子 0–79，光照 = 正午/多云 |
| val | 调参/早停 | 布局种子 80–99，同光照分布 |
| unseen_layout | 泛化测试 | 布局种子 100–119（新行距/新树距组合） |
| unseen_light | 泛化测试 | 训练布局 × 未见光照（低太阳角/逆光/黄昏/高雾） |
| unseen_scene | 跨场景测试 | 训练集不含温室（或田间）时，在整类新场景上测 |

### 2.3 指令体系（语言通道的“标注”来源）

指令由 **任务模板 × 场景 GT** 自动生成，保证语言与空间可对应：

1. 通道跟随：`沿当前通道一直向前，到尽头停下` / `沿着左侧果树行间前进`
2. 路口转向：`到前方路口左转` / `在下一个路口右转进入第二行`
3. 目标停靠：`停在左侧第三棵树旁` / `在右侧第二个种植床前停下`
4. 改写增强：离线用 LLM 对模板做同义改写（3–5 条/模板），训练集只保留模板+部分改写，测试集用未见的改写语句。

关键点：**指令里的地标（第几棵/左还是右）直接取自场景 GT**，评测时能精确判定停靠位置，不受语言歧义影响。

---

## 3. 数据采集与组织（阶段 4）

### 3.1 采集链路

```
场景(seed) → /reset → 专家控制器（沿中心线 pure pursuit，速度 0.2–0.6 m/s）
          → 桥接发布 /clock /odom /scan /camera... → record_episodes.py 订阅并落盘
          → 结束条件：到达终点/超时/碰撞 → episode.h5 + meta.json
```

- 时间同步：所有消息头时间戳都来自同一 `/clock`（仿真时间），记录时按仿真时间戳对齐，**不用墙钟**。
- 相机标定：`/camera/color/camera_info` 已有内参；记录时把内参写进 episode attrs，并做一次重投影自检。
- 专家数据来源：现有 `map_drive.sh` 的里程计闭环控制器改造为“沿任务中心线行驶”，保证横向偏差小、动作平滑。

### 3.2 episode 数据结构（HDF5）

```
episode.h5
  attrs: scene, layout_seed, lighting, instruction, goal(x,y,yaw), task_type,
         split, expert, version, camera_info(json)
  /t        (N,)      float64  仿真时间
  /rgb      (N,)      bytes    JPEG 编码帧（q=85，取用时解码）
  /depth    (N,360,640) float16 可选
  /odom     (N,7)     float64  x,y,z,qx,qy,qz,qw
  /cmd      (N,2)     float32  v,w（专家指令，已过安全限幅）
  /scan     (N,360)   float32  可选（安全层/消融用）
  /waypoint (N,K,3)   float32  机器人系 lookahead 路点（K=4：0.5/1.0/1.5/2.0 m）
  /speed    (N,)      float32  期望巡航速度标签
```

数据量估算：单 episode 20–40 s × 15 Hz ≈ 300–600 帧 × ~50 KB(JPEG) ≈ 15–30 MB；
**目标首批 600–1000 episodes（约 20–30 GB）**，覆盖 3 场景 × 多布局 × 两档光照。

### 3.3 新增脚本（落地清单）

| 脚本 | 作用 |
|---|---|
| `scripts/record_episodes.py/.sh` | 按任务文件批量采集，落 HDF5，自动切分 |
| `scripts/gen_tasks.py` | 由场景 seed + 指令模板生成任务 JSON（含中心线折线） |
| `scripts/gen_instruction.py` | 指令模板与改写（离线生成词表/增强集） |
| `scripts/make_splits.py` | 生成 train/val/unseen_* 划分 JSON |

---

## 4. 模型架构（VLA）

### 4.1 输入 / 输出

- 输入：前视 RGB（640×360，**策略降至 5–10 Hz**）、语言指令（token）、历史 K=8 帧（含上一帧动作）；
- 输出（推荐）：**机器人系局部路点序列** `{(x_k, y_k)}`（k=0.5/1.0/1.5/2.0 m）+ 巡航速度 `v`；
- 备选输出：直接 `(v, ω)`（更简单，但 4WS 限位下不如路点稳）。

选择路点的理由：与 Nav2 的局部规划范式一致、可复用纯跟踪控制器、动作头更轻、便于与纯视觉/Nav2 对照。

### 4.2 主干三档（按算力/时延取舍，论文主线用 A）

| 方案 | 组成 | 时延（5090 bf16，估） | 定位 |
|---|---|---|---|
| **A 主方案** | 预训练 VLM（Qwen2.5-VL-3B 或 SmolVLM-2B/PaliGemma-3B）**冻结**取多模态特征；跨模态注意力输出 → 轻量动作头 | VLM 特征 20–40 ms（5 Hz 降采样 + 缓存），动作头 <5 ms | 满足“预训练 VLM + 轻量动作模块” |
| B 备选/基线 | 双塔：CLIP/SigLIP 图像 + 文本编码（冻结）+ 融合 transformer | <15 ms | 低延迟强基线 |
| C 探索 | VLM + LoRA 微调，直接输出离散动作 token | 训练成本高 | 作对比/创新点补充 |

实现建议：A 方案先**离线预计算图像特征**（冻结主干）用于快速迭代动作头；闭环时在线跑 VLM，
用 KV/图像 token 缓存 + 降采样控制时延；必要时蒸馏到 B 方案做实时版本。

### 4.3 结构细节

```
RGB(t-K..t) ──冻结 VLM 视觉/多模态编码──► Z_v (K × d)
instruction ──冻结文本编码──────────────► Z_l (L × d)
                                   │
        ┌── 时序融合（GRU 或 2 层 Transformer，含动作历史）──┐
        └── 跨模态融合（指令 token 对视觉 token 的 cross-attn / FiLM）──┐
                                   ▼
               轻量动作头（2 层 MLP / 小型 Transformer）
                ├─ 路点头：K=4 路点 + 额外“到尽头/到达”分类
                └─ 速度头：v ∈ [0.2, 0.6] m/s（sigmoid 缩放）
```

- 历史观测：解决“单帧不稳定”，实现导航连续性（论文难点 3）；K 可做 1/4/8 消融。
- 语言条件：cross-attn 比 concat 更利于“第几棵树/左还是右”的空间指代；用 FiLM 作为轻量对照。
- 辅助任务（提升泛化）：可通行区域分割头（用深度/碰撞 GT 自动标注）、场景分类头（域对抗，消融用）。

### 4.4 训练

- 主目标：行为克隆（路点 L1 + 速度 L1 + 到达分类 BCE）；
- 增强：颜色抖动、Gamma、模糊、阴影/雾、随机裁剪（模拟光照/传感器差）；
- 跨场景对齐：同一指令在不同场景/光照下的视觉特征做 InfoNCE 对齐（创新点 2 的落地形式）；
- 进阶：DAgger（策略 rollout 中由专家纠偏）缓解协变量偏移；
- 规模：单卡 5090（32 GB）可训动作头；VLM LoRA 需梯度检查点/bf16。

### 4.5 推理节点（在线）

`vla_policy_node`：订阅 `/camera/color/image_raw` + `/task/instruction`（+ `/odom` 取速度），
以 5–10 Hz 输出 `/cmd_vel_raw`；不直接控制底盘，全部经安全层。

---

## 5. 控制与安全层

### 5.1 路点 → 底盘指令

```
vla_policy_node → /cmd_vel_raw (v, w) [或 waypoint]
        → safety_node（独立进程）
        → /cmd_vel → 桥接（4WS 逆解 + 转向限位投影 + 0.5 s 看门狗）→ 轮速
```

路点控制器：纯跟踪（lookahead 0.8–1.2 m）+ 速度规划（曲率大降速），输出 `(v,w)`；
4WS 的逆解与限位投影已在桥接内实现（`configs/step5_config.py` + `step2_ros2_bridge.py`）。

### 5.2 安全节点（独立、策略不可绕过）

| 功能 | 规则 |
|---|---|
| 限速 | v ∈ [-0.2, 0.6] m/s，|ω| ≤ 0.8 rad/s |
| 雷达急停 | 前向 ±30° 扇区最近距离 < 0.35 m → v=0（保持 ω=0），记录事件 |
| 看门狗 | 策略 0.4 s（仿真时间）无新指令 → 停车 |
| 人工接管 | 服务 `/safety/estop`、`/safety/reset`；所有触发写 `/safety/events` |
| 指标 | 接管次数 = 急停/覆盖次数（论文指标之一） |

---

## 6. 评估体系

### 6.1 评测协议

- 任务 JSON（扩展现有 schema）：

```json
{
  "name": "orchard_stop_tree3",
  "scene": "orchard", "layout_seed": 103, "lighting": "dusk",
  "instruction": "停在左侧第三棵树旁",
  "task_type": "stop",
  "spawn": [0.5, 0.5], "spawn_yaw": 0.0,
  "goal": {"x": 5.43, "y": 1.2, "yaw": 1.2},
  "centerline": [[0.5,0.5],[2.0,0.5],[4.0,0.5],[5.43,1.2]],
  "timeout_sim": 120.0
}
```

- 每格（场景 × 划分 × 任务）≥20 次；固定 seed、仿真时间超时；报告均值±std + 成功率 Wilson 置信区间。
- 复用 `eval_nav2.py` 的逐任务 `/reset` → 指令下发 → 记录轨迹 → 指标计算，新增 `eval_vla.py`。

### 6.2 对照组与消融矩阵

| 组 | 说明 |
|---|---|
| Nav2 基线 | 现有 MPPI + AMCL（已 5/5），作为“传统规划”对照 |
| 纯视觉 BC | 无语言输入（指令置空），检验语言贡献 |
| VLA（无历史） | K=1，检验时序连续性 |
| VLA（无增强/无对齐） | 检验跨场景泛化手段 |
| VLA 完整 | 主线 |

另加：VLM 冻结 vs LoRA、路点头 vs 直接速度、CLIP 双塔 vs VLM 主干（时延/成功率权衡）。

---

## 7. 仓库落地结构

```
configs/
  scenes/        orchard.py field.py greenhouse.py（参数化 + seed）
  tasks/         orchard_tasks.json field_tasks.json greenhouse_tasks.json
  vla/           policy.yaml（主干/频率/路点参数）、safety.yaml
scripts/
  record_episodes.py|.sh   gen_tasks.py   gen_instruction.py   make_splits.py
  vla_policy_node.py|.sh   safety_node.py|.sh
  eval_vla.py|.sh          （复用 eval_nav2 的框架）
vla/                          # 模型与训练代码（Python 包）
  dataset.py   model.py      # 编码器/融合/动作头
  train_bc.py  eval_offline.py
data/
  episodes/<scene>/<split>/<episode>.h5
  splits/{train,val,unseen_layout,unseen_light,unseen_scene}.json
models/  checkpoints（不入库，只记录版本）
docs/    架构规划（本文）、操作指令手册
```

接口契约（新增）：

| 话题/服务 | 类型 | 说明 |
|---|---|---|
| `/task/instruction` | std_msgs/String | 语言指令，任务开始时下发（可加 `std_msgs/Header` 版本） |
| `/cmd_vel_raw` | geometry_msgs/Twist | 策略输出（未经安全层） |
| `/cmd_vel` | geometry_msgs/Twist | 安全层输出 → 桥接（已有） |
| `/safety/events` | std_msgs/String(JSON) | 急停/接管事件（指标统计） |
| `/safety/estop` `/safety/reset` | std_srvs/Trigger | 人工急停/恢复 |

---

## 8. 里程碑与风险

### 8.1 里程碑（按论文节奏）

| 阶段 | 内容 | 产出 | 预估 |
|---|---|---|---|
| M0 | 基线固化 + 长跑稳定性（采集/训练用 headless，避免建窗风暴） | 稳定采集环境 | 3–5 天 |
| M1 | 场景扩展 + 指令/任务体系 + 划分 | 3 场景、任务 JSON、指令模板 | 2–3 周 |
| M2 | 阶段 4 数据记录器 + 首批数据集 | 600–1000 episodes、HDF5、划分 | 2 周 |
| M3 | 模型 v1（VLM 冻结 + 动作头）+ 离线评估 | checkpoint、离线误差表 | 3 周 |
| M4 | 闭环集成（策略节点 + 安全层）+ 在线评测 | 实时推理、seen 场景成功率 | 2 周 |
| M5 | 泛化实验 + 消融 + 对比 | 未见布局/光照结果、消融表、视频 | 2–3 周 |
| M6 | 论文与复现包 | 代码/数据说明/实验视频 | 2 周 |

### 8.2 主要风险与对策

| 风险 | 影响 | 对策 |
|---|---|---|
| 客户端连入触发 Kit 建窗（无 X11）→ 主循环卡死/进程被杀 | 演示中断 | 采集/训练一律 headless；演示开流时不点击窗口；崩溃即重启（车回出生点） |
| VLM 端到端时延高 | 达不到实时 | 5–10 Hz 降采样 + 冻结特征/缓存 + 轻量动作头；必要时蒸馏到双塔方案 |
| 场景资产工作量 | 拖慢 M1 | 优先 primitive 程序化 + 复用现有作物资产；先两类场景跑通再扩 |
| 语言-空间对应歧义 | 停靠判定争议 | 指令由场景 GT 生成；地标序号/左右侧显式；测试集用改写语句 |
| 4WS 转向限位/倒车弧线 | 急弯失败 | 路点控制器限曲率 + 降速；桥接已有可行域投影 |
| 行为克隆协变量偏移 | 闭环失败率高于离线 | DAgger + 多布局数据 + 安全层兜底 |
| 数据量/过拟合 | 泛化差 | 布局/光照随机化 + 留出集 + 增强/对齐消融 |

---

## 9. 立即可做的 5 件事（下一步）

1. **阶段 4 记录器**：`scripts/record_episodes.py`（HDF5 + JPEG 帧 + 仿真时间戳 + 指令字段），先用现有果园跑通 20 个 episode。
2. **场景参数化**：把果园的布局/光照做成 seed 参数；新增田间垄道 primitive 场景骨架。
3. **任务 schema 扩展**：任务 JSON 加 `instruction`、`task_type`、`centerline`；`eval_nav2.py` 增加横向偏差指标。
4. **安全节点**：`scripts/safety_node.py` + `/cmd_vel_raw` 通道，先接管现有 Nav2 的 `/cmd_vel` 做回归测试。
5. **VLM 选型基准**：在 5090 上测 Qwen2.5-VL-3B / SmolVLM-2B / SigLIP 的端到端时延与显存，确定主方案 A 的具体主干。

---

## 10. 与论文设计内容的对应关系

| 论文设计内容 | 本架构落点 |
|---|---|
| 1 传感器/通信/底盘接口，相机标定、时间同步、数据记录 | 接口层（已有桥接）+ §3 数据层（阶段 4 记录器、sim 时间戳、camera_info） |
| 2 至少两类可复现场景 + 示范数据 + 未见条件测试 | §2 场景与划分（果园/田间/温室，seed 化，unseen_layout/light） |
| 3 预训练 VLM 特征 + 轻量动作模块 + 增强/对齐 + 无语言基线 | §4 模型（方案 A/B、动作头、增强、InfoNCE、纯视觉对照组） |
| 4 接入四转四驱 + 安全层 + 同场景/跨场景实验与消融 | §5 控制与安全 + §6 评估（成功率/横向偏差/停靠/泛化/接管） |

---

## 11. 基线接口审计：现在能接什么、缺什么、怎么接

### 11.1 现在就可用（不改仿真代码）

| 通道 | 类型 | 频率 | 用途 |
|---|---|---|---|
| `/camera/color/image_raw` | Image rgb8 640×360 | 15 Hz（仿真时间） | 视觉输入 |
| `/camera/depth/image_rect_raw` | Image 32FC1（米） | 15 Hz | 深度/障碍 |
| `/camera/{color,depth}/camera_info` | CameraInfo | 15 Hz | 内参（fx≈549.75, cx=320） |
| `/odom` | Odometry | 30 Hz | 真值位姿、速度 |
| `/tf` `/tf_static` | TFMessage | — | odom→base_link→laser/camera |
| `/scan` | LaserScan 360 线 0.15–25 m | 10 Hz | 安全层/传统导航 |
| `/cmd_vel` | Twist | 订阅，0.5 s 仿真秒看门狗 | 策略输出 |
| `/clock` | Clock | 每物理步 | 仿真时间 |
| `/reset` | Trigger | 服务 | 回出生点（episode 边界） |

结论：**闭环已经完整**，外部策略节点即可在仿真里做推理（对应代码：
`step2_ros2_bridge.py:445` 图像发布、`:258` cmd_vel 订阅、`:310` 轮速下发）。
策略节点用与桥接相同的环境（`step2_run.sh` 的 ROS 环境 + `/isaac-sim/python.sh`，rclpy 内置）。
注意看门狗按**仿真时间**计，推理慢时要≥3 Hz 重发最新指令，否则车会间歇停车。

### 11.2 尚缺、需要补的接口（按依赖顺序）

| 缺口 | 现状 | 补在哪 | 量级 |
|---|---|---|---|
| 数据记录（阶段 4） | 无 | 桥接主循环写 HDF5（图像 JPEG、深度、odom、cmd、scan、路点、指令） | 1–2 天 |
| 语言指令 | 无 | `/task/instruction`（std_msgs/String），桥接订阅并写入 episode | 半天 |
| 安全层 | 无 | `/cmd_vel_raw` → `safety_node.py` → `/cmd_vel` | 1 天 |
| 场景参数化 | 单个 USD、固定 3 棵树 | 新 USDA 布局层 + 树 prim 复制 + 碰撞体表 | 1–2 天/场景 |
| 训练脚手架 | 无 | 新建 `vla/` 包，纯 PyTorch（本机 torch 2.10+cu128 已验证） | 周级 |
| 横向偏差指标 | 无 | `eval_nav2.py` 对比任务 centerline GT | 半天 |

### 11.3 三种介入方式

- **A 外部 ROS 节点（推荐起步，零改仿真）**：订阅图像/深度/odom，发布 `/cmd_vel`。
  与真机部署路径一致，可直接换成实车。
- **B 桥接内钩子（小时级）**：在 `step2_ros2_bridge.py` 主循环加记录、指令缓存、
  `/cmd_vel_raw` 分流。适合采集与安全层落地。
- **C 进程内端到端（天级）**：策略直接吃 `camera.data.output["rgb"]` 的 GPU 张量，
  输出 (v,w) 调 `write_cmd`，不经 DDS/CPU 拷贝。适合闭环训练/DAgger 提效，
  但不代表真机部署形态，论文实验主口径仍用 A。

### 11.4 基于现有果树扩场景（已验证的 prim 结构）

- 树：`/World/Crops/AppleTree_01..03`，Xform 带 `translate=(3.03/5.53/8.03, 1.78, 0.024)`、
  `scale=0.2616`；子树 `Asset` 引用 `./apple_tree_asset/Apple_tree.usd`。
- 新布局：新建 `assets/orchard/orchard_rows.usda` 引用现有包装层，复制树 prim（或新 Xform +
  同一 Asset 引用）并改 translate；同步扩充 `step5_config.TRUNK_POSITIONS` 以补树干碰撞体。
- 光照：`/Environment/defaultLight`（DistantLight）、`/World/ExternalObservation/ObservationFillLight`
  （DomeLight），改强度/朝向即得 unseen_light。
- 指令地标：直接用树序号、左右侧、第几行生成模板，保证指令与 GT 可判定。
- 划分：布局/光照/树列数三个维度做 seen / unseen。

### 11.5 显存与实时性现实（5090 32 GB，与其他容器共享）

- 当前：本容器仿真进程约 5.9 GB，全卡已用 26.9 GB，**可用约 5.7 GB**（其余被其他容器占用）。
- 结论：仿真渲染 + 3B VLM fp16 同时跑**放不下**。同机推理优先 ≤2 GB 的模型
  （SigLIP/CLIP 双塔 + 动作头、SmolVLM-500M 级），或 4-bit 量化小 VLM；
  大模型离线训练/提特征时先停仿真。采集与训练一律 headless，避免建窗卡死。

### 11.6 学习顺序（每步都有可验证交付物）

1. 外部节点跑通"图像→固定指令"闭环 + `/reset` 循环，确认时间戳/频率一致。
2. 阶段 4 记录器 + 20 个 episode（脚本专家：`map_drive` 或 Nav2 目标），HDF5 回放校验。
3. 离线 BC（图像/深度→(v,w) 或路点），仿真内闭环评测（seen 布局）。
4. 加 `/task/instruction` 与指令字段，做"有语言 vs 无语言"对比（双塔/小 VLM）。
5. 新布局/光照 + DAgger + 安全层，出 unseen 结果。

先不要碰 3B 微调：数据和闭环链路没跑通之前，模型规模不是瓶颈。
