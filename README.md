# nav-platform · 农业 VLA 导航

**当前研究主线见 [V5 纯模型导航总方案](docs/V5纯模型导航总方案.html) 和 [V5.0 实验说明](docs/V5纯模型导航.md)**。采用学习式时序记忆和分层视觉语言驾驶。推理不使用显式地图、拓扑、传统路径搜索或地点检索。原有 SLAM、Nav2 和 V4 文档保留供基线对照。

[V5.1–5.4 首轮开发与 AwareVLN 参考](docs/V5分层导航首轮实验.md)

历史本地实验代码归档于 `codex/archive-pre-v5`。主线保留仿真平台、驾驶基线与复现实验所需的依赖。

面向果园、田间和温室的视觉语言动作导航科研平台。项目在 Isaac Sim 中使用 Ranger Mini 四轮转向底盘，研究通道跟随、地标停靠、空间记忆和有序巡检。历史巡检路线以 **V7 Orchard A 围栏修正版**为基线，学习策略沿用精修果园 V2 的独立数据协议。

[巡检架构](docs/research/INSPECTION_ARCHITECTURE.md) · [执行清单](docs/research/INSPECTION_EXECUTION_PLAN.md) · [V7 实测和复现](docs/research/V7_ORCHARD_BASELINE.md) · [操作手册](docs/操作指令手册.md)

## 当前进展

以下为 V7 A 同一布局下的仿真结果。每个环节的起点、阈值、样本数和原始产物位置见 V7 基线记录。

| 环节 | 已有结果 |
| --- | --- |
| [自主探索与建库](docs/research/V7_ORCHARD_BASELINE.md#2026-12-03-围栏修正版三维雷达重扫) | 连续种植带碰撞体与 16 线模拟雷达接入。空图探索到达 37 个自主目标，采集 842 帧同步空间观测，实际经过五条果行的 120/120 个 1 m 分段。 |
| [地标检索](docs/research/V7_ORCHARD_BASELINE.md#2026-12-03-文本召回与图像匹配对照) | 核对后的关键词召回命中 9/10。地标文字召回、现场图像确认和无目标拒绝分别评测。 |
| [单地标停靠](docs/research/V7_ORCHARD_BASELINE.md#2026-12-04-deepseek-单地标闭环) | 固定目标与 DeepSeek 自然语言两次物资棚闭环均通过，分别连续停稳 2.20 s 和 2.37 s。 |
| [离线增量训练](docs/research/V7_ORCHARD_BASELINE.md#2026-12-04-第二轮采集与离线增量训练) | 第二轮采集 60 个回合、983 帧 RGB。共用相同阈值时，补记忆使地标正确确认从 15/18 提到 18/18。新增的匹配权重在这批留出数据上没有进一步提高成绩。 |
| [双地标有序巡检](docs/research/V7_ORCHARD_BASELINE.md#2026-12-04-双地标有序巡检) | 固定序列、自然语言和提前看到终点三组均通过。提前见棚回合在 2.5 s 识别物资棚，经过灌溉罐后在 94.8 s 转入停靠。 |

下一项验收是让指定果行的**本轮实际覆盖**决定何时转入停靠。进度及验收条件见[巡检执行清单](docs/research/INSPECTION_EXECUTION_PLAN.md)。

## 系统怎么工作

~~~mermaid
flowchart LR
    Sensors["相机、雷达与里程计"] --> Survey["SLAM 与空间观测采集"]
    Survey --> Map["地图与多视角记忆"]
    Request["自然语言任务"] --> Agent["Agent 解析有序子任务"]
    Agent --> Search["本地检索与地标落位"]
    Map --> Search
    Sensors --> Confirm["现场图像与定位核对"]
    Search --> Gate["阶段执行与确认"]
    Confirm --> Gate
    Gate --> Nav["Nav2 规划、跟踪与停靠"]
    Nav --> Bridge["ROS 2 桥接与 Ranger"]
~~~

记忆保存历史图像、描述或关键词、视觉向量、位姿和对应的雷达观测。DeepSeek 解析任务阶段与检索词，本地代码选择已登记的目标和航点。当前有序巡检由 AMCL、Nav2 和阶段门控执行。VLA 训练链使用冻结的 Qwen3-VL-2B 特征和轻量动作头，单独评测局部路点与停车预测。详见[架构与模块职责](docs/research/INSPECTION_ARCHITECTURE.md)和[项目术语](GLOSSARY.md)。

## 快速开始

### 进入运行环境

项目常驻 `act` 工作站。该工作站的环境入口如下。其他机器的 Isaac Sim、Isaac Lab、ROS 2 Jazzy 和 Nav2 安装见[基线环境](docs/baseline_guide.md)、[Nav2 容器说明](docs/nav2_container.md)及[版本快照](env/versions.txt)。

~~~bash
ssh act
bash isaac.sh
source vla.sh
cd /workspace/nav-platform
~~~

### 准备 V7 场景并验证传感器

按[原始资产目录约定](docs/research/V7_ORCHARD_BASELINE.md#准备场景)放置 V7 附件中的场景和布局文件。以下命令生成围栏修正版场景。

~~~bash
/isaac-sim/python.sh scripts/prepare_v7_baseline.py --row-guards
~~~

选择空闲 ROS 域，启动桥接做 12 仿真秒的冒烟验证。该入口发布相机、雷达、里程计与 `/clock`。

~~~bash
export ROS_DOMAIN_ID=220
scripts/step2_run.sh --robot ranger --headless --headless-sparse-camera \
  --lidar-3d --duration 12 --scene-dir assets/agri_vln_v7/orchard_a_row_guarded
~~~

闭环实验中，Isaac 桥接、Nav2 和评测入口使用同一 ROS 域，Nav2 使用仿真时间。每个域保持一个控车指令源。实时画面用 `--livestream 2` 启动，客户端按宿主机 IP、Signal 49100、Stream 47998 和 1280×720 配置。启动和黑屏排查见[操作手册](docs/操作指令手册.md)。

## 复现实验

| 想跑什么 | 脚本与说明 |
| --- | --- |
| 从空图重新探索 | [V7 探索与三维重扫](docs/research/V7_ORCHARD_BASELINE.md#2026-12-03-围栏修正版三维雷达重扫)，入口在 [v7_exploration](scripts/research/v7_exploration/)。 |
| 做地标匹配或增量训练 | [文本与图像匹配](docs/research/V7_ORCHARD_BASELINE.md#2026-12-03-文本召回与图像匹配对照)和[第二轮采集与离线增量训练](docs/research/V7_ORCHARD_BASELINE.md#2026-12-04-第二轮采集与离线增量训练)。 |
| 跑有序巡检和回放 | [双地标有序巡检复现](docs/research/V7_ORCHARD_BASELINE.md#2026-12-04-双地标有序巡检)，包含地图与记忆依赖、固定序列、自然语言和提前见棚三组命令。自然语言入口从环境变量读取 `DEEPSEEK_API_KEY`。 |
| 采集、训练和评测 VLA | [精修果园 V2 协议](docs/research/REFINED_ORCHARD_V2.md)、[Qwen-VLA 使用手册](docs/Qwen-VLA使用手册.md)及[历史实验](docs/research/EXPERIMENTS.md)。 |
| 生成新环境或复现其它方法 | [AgriGen 场景生成](agri_scene_generator/README.md)与[第三方复现入口](experiments/third_party/README.md)。 |

每个实验记录场景 ID、配置、回合划分与产物版本。大体积资产、原始 HDF5、生成地图、特征、模型权重和离线 HTML 保存在工作站的 `assets/`、`data/` 和 `runs/`。Git 归档代码、配置、实验说明和精选结果。数据字段、落盘规则和归档位置见[实验数据](docs/research/DATA.md)。

## 仓库目录

| 目录 | 职责 |
| --- | --- |
| [configs/](configs/) | 场景、任务、桥接、Nav2 和 SLAM 参数 |
| [scripts/](scripts/) | 运行、采集、训练、评测和可视化入口 |
| [scripts/research/](scripts/research/) | 项目内实验及可复现评测 |
| [vla/](vla/) | 视觉编码、监督数据、动作头与策略 |
| [agri_scene_generator/](agri_scene_generator/) | AgriGen 场景构建和几何验收 |
| [experiments/third_party/](experiments/third_party/) | 外部方法复现记录与协议差异 |
| [docs/research/](docs/research/) | 研究约定、基线、数据协议和实验结果 |
| [tests/](tests/) | 数据和任务协议回归测试 |

在仓库根目录运行协议回归。

~~~bash
/isaac-sim/python.sh -m unittest discover -s tests
~~~
