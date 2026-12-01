# 农业导航实验记录

本文汇总 2026-11-30 的田间视觉诊断和果园停靠实验，以及 2026-12-01 的 AgriGen 工程验收。每轮报告保留数据来源、量化指标、失败记录和复现命令。[数据索引与字段说明](DATA.md)

## 田间视觉与池化

1. 在 `field_s000` 和 `field_s101` 的入口、中段、地头采集 30 组独立静态观测。30 组完整，RGB 与扫描最大时差 33.4 ms，实际与请求位置的最大差 6.15 mm。边界梯度峰的横移符号随路段变化，下半图的左右梯度能量差对横移及航向均敏感。
2. 用 `s000` 的 44 条完整 episode 训练现有 RGB 和 Qwen 探针。`s100`、`s101` 的 episode 与 30 组静态图只用于评估。`s101` 的 15 张静态图上，完整、近场、远场 RGB 的 CTE MAE 分别为 0.0964、0.0976、0.0946 m，Qwen 全局和空间分别为 0.1031、0.1115 m，零预测为 0.0799 m。非零 CTE 方向仅有 6 组用于判分，RGB 探针三种子平均方向准确率为 72–78%。固定扫描仅替换图像时，几何融合基线的横向路点响应小于只替换扫描时的响应。[静态报告](results/field_static/report.txt) · [探针指标](results/field_static/probes.json) · [完整性与区域响应](results/field_static/integrity_and_regions.json)
3. 对两布局重新采集 108 张静态图。每布局两条沟、三个纵向站点，横移与航向各三档全组合。Qwen 的 2048 维特征来自第 28 个解码块之后的最终归一化层。全局模式使用提示最后一个 token；空间模式取图像 token 恢复 8×14 网格，经自适应平均池化得到 8×8，再附加最后一个提示 token。池化消融从同次前向获取两种网格，使用等容量探针，训练只使用历史 `s000` 的 170 张图。[联合扰动与池化报告](results/field_joint/report.txt) · [原始指标和训练索引](results/field_joint/pooling.json)

| `s101` 评估范围 | 样本 | 零预测 CTE MAE | 8×14 CTE MAE | 8×8 CTE MAE |
| --- | ---: | ---: | ---: | ---: |
| 全样本 | 54 | 0.1334 m | 0.1447 m | 0.1460 m |
| CTE 与航向同时非零 | 24 | 0.1993 m | 0.1978 m | 0.2020 m |

旧 HTML 将全样本数字标成联合扰动子集，现按实际分母记录。两种空间表示在全样本上均高于零预测的 CTE MAE。静态结果支持有限的横移方向线索，目前仍无法区分编码器、聚合、训练覆盖和动作头各自的影响。`s101` 曾用于历史选模，因此这里的留出布局诊断仅针对本轮探针。

## 果园语言与 Stop 监督

| 阶段 | 实验过程 | 有效结果与失败 |
| --- | --- | --- |
| 成对示范 | 在 `orchard_s000` 的共享起点录制三对左右停靠，6 条轨迹、709 帧。比较中性提示、Task ID 和自然语言，任务目标与左、右参照在入场时固定。 | 17 个共享训练锚点乘三个种子，左右方向正确为 0/51、51/51、51/51。错误任务条件下的终点 Stop 仍频发，自然语言组为 18/18。[过程和失败记录](results/orchard_language/report.txt) · [拟合数据](results/orchard_language/fit_and_audit.json) |
| Stop 标签审计 | 拆分物理零速、专家制动意图、任务完成和安全停车。加入四条错误侧恢复及通道低速未完成示范，并在明确完成的同一观测上比较两种指令。 | 同布局留出的终点帧，Task ID 与语言的正确条件命中均为 18/18，错误条件均为 0/18。自然语言闭环三次均进正确区，其中一次区内停靠、一次晚停、一次超时。[语义和控制审计](results/orchard_stop/report.txt) · [阈值数据](results/orchard_stop/thresholds.json) · [冒烟记录](results/orchard_stop/closed_loop.json) |
| 动态聚合 | 从原模型的真实闭环状态无重置切给专家。六次成功接管、1,146 帧，提取新增 43 条制动和 13 条继续监督。 | 两组均能区分历史专家终点的正确和错误任务条件。聚合组在历史两次回归和一个独立左任务中进区前锁停。[流程](results/orchard_dynamic/report.txt) · [样本审计](results/orchard_dynamic/dataset_audit.json) · [闭环](results/orchard_dynamic/closed_loop.json) |
| 困难负样本 | 复用动态接管，冻结控制参数，分别训练原样本池再平衡组和困难负样本组。四次尝试中三次真实接管，一次模型自行停靠。703 帧中提取 53 条带真实后续动作的继续监督。 | 24 次可比较回合，其中 16 次新跑、8 次引用历史归档。困难负样本组提前锁停从聚合组的独立 2/4 降至 0/4，成功均为 2/4。[完整报告和命令](results/orchard_hard_negative/report.txt) · [采集审核](results/orchard_hard_negative/capture_audit.json) · [逐回合判分](results/orchard_hard_negative/closed_loop.json) · [闭环轨迹图](results/orchard_hard_negative/closed_loop.png) |

### 困难负样本对照

| 组别 | 每轮制动／继续 | 回归成功 | 独立进区 | 独立提前锁停 | 独立越界 | 独立成功 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| A 原始模型 | 198／304 | 0/2 | 4/4 | 0/4 | 3/4 | 1/4 |
| B 动态聚合 | 241／317 | 0/2 | 2/4 | 2/4 | 0/4 | 2/4 |
| C 原池再平衡 | 226／332 | 0/2 | 1/4 | 3/4 | 0/4 | 0/4 |
| D 增加困难负例 | 226／332 | 1/2 | 4/4 | 0/4 | 1/4 | 2/4 |

B 的 Stop 正类 BCE 权重为 `317/241`，加权后的名义正负样本总量均为 317。C 与 D 均以同样的 Stop 权重和每轮 558 行训练，D 将 C 中一半的动态继续抽样换为真实误停附近的专家继续样本。固定同一批历史误停观测，在距目标 0.45–0.60 m 的 18 帧上，A/B/C/D 的 Stop 过阈分别为 0/9/8/0 帧，首路点前向距离中位数为 9.07/3.26/6.10/10.30 cm。C 与 D 的路点监督也有差异，当前闭环结果无法单独归因于 Stop 分支。

控制器使用 0.50 阈值、连续三个新预测与 0.7 m 前视。成功要求模型主动锁停并在正确区内达到停稳标准。四组都没有错误目标停靠。D 的三次失败分别发生在区内无过阈、区内仅连续两帧过阈后出区、以及区内成功锁停但未在规定窗口内停稳。两个独立起点均属于 `orchard_s000`，每起点每侧各一次，C/D 各一个训练种子。本轮证据支持困难负样本改善过早锁停，完整停车及跨布局结论仍待验证。

## 果园闭环干预与控制感知监督

- 上一轮闭环干预保存在本机 `data/qa/lawanle_interventions_uBvmYvwT`。用同一跟踪器替换精修果园第三通道模型路点，空干预、全专家路径和前四点替换分别推进 4.53、21.17、21.07 m，最大横偏分别为 1.91、0.16、0.16 m。两条替换回合都在地头前被模型锁停。在 s000 左侧停靠的交叉对照中，提前锁停随 B 的 Stop 输出出现。两条真值辅助制动回合均区内停稳，单列为诊断。
- 同位姿复算 2,369 帧的十个路点。第三通道推进约 0.46 m 时，模型仍给出左侧前视点，专家参考已改为右侧收角。推进 2 m 后的 112 帧，在横偏 ±0.10 m、航向 ±3°、速度 ±0.10 m/s 的联合邻域内均无训练帧。[逐路点分阶段误差图](results/control_aware_waypoints/t1_waypoint_errors.png)
- 固定近段权重为前四点 1.3、后六点 0.8，平均权重与等权组相同。T1 的 6 个闭环回合两组均为 0/3。精修果园未见起点两组均碰撞，未见苹果园布局两组均在入口锁停。T3 未见布局 s075 的左右任务，等权 Bmatched 通过 1/2，Near 通过 0/2。[T1 轨迹](results/control_aware_waypoints/t1_closed_loop.png) · [T3 轨迹](results/control_aware_waypoints/t3_closed_loop.png)
- Stop 严格对照每种子使用 1,440 次更新、48 条完整批次和相同正类权重 1.31535。延长零速后的记录，右侧复测 Bmatched 区内连续静止 2.90 s，距目标 0.334 m。两个旧起点上，Bmatched、平衡采样 Cmatched、困难负样本 Dmatched 的自主停靠分别为 1/2、2/2、0/2。Dmatched 降低旧观测的高 Stop 概率帧数，仍出现提前锁停及进区后超时。C/D 的闭环结果仅覆盖旧起点。[闭环与训练统计](results/control_aware_waypoints/closed_loop.json) · [Stop 同观测分段](results/control_aware_waypoints/stop_probability_bands.json) · [复现命令](results/control_aware_waypoints/REPRODUCE.txt)

## AgriGen 工程验收

- V0.1 的 seed 42 果园完成三条中心线专家任务，共 478 帧。PhysX 接触探针捕获主动触树，旧果园 VLA checkpoint 的单条冒烟提前停车，终点距任务目标 4.39 m。[导航结果](results/agrigen_v01/navigation.json) · [触树](results/agrigen_v01/contact_probe.json) · [VLA 失败记录](results/agrigen_v01/vla_checkpoint_smoke.json)
- V0.2 的平地果园完成沿行、地头换行和左右停靠四项专家任务。接触探针捕获端柱触碰，seed 0–31 均通过几何和导航净空校验。[场景配置与验收步骤](../../agri_scene_generator/MODERN_ORCHARD.md) · [导航结果](results/agrigen_v02/navigation.json) · [立柱接触](results/agrigen_v02/trellis_contact_probe.json) · [种子校验](results/agrigen_v02/seed_sweep.json)
- 精修果园、大田与温室各在 seed 0–7 完成几何校验。温室中心通道有一次专家进出记录，244 帧，平均绝对 CTE 0.032 m、终点误差 0.141 m，无障碍物接触。[三类环境与复现步骤](../../agri_scene_generator/ENVIRONMENTS_V02.md) · [通行结果](results/agrigen_v02_refined/greenhouse_navigation.json) · [种子校验](results/agrigen_v02_refined/seed_sweep.json)
- 大田 51 m 作业道完成一次专家沿行，318 帧，平均绝对 CTE 0.039 m、终点误差 0.106 m，无 PhysX 障碍物接触。该回合未记录有效的水平雷达最小距离。单独驶向垄坡时，接触计数从 0 增至 1。[大田通行](results/agrigen_v02_refined/field_navigation.json) · [垄坡接触](results/agrigen_v02_refined/bed_contact_probe.json)

## 复现入口

在仓库根目录运行。离线分析读取原始归档并将结果写入临时目录。各阶段报告提供采集、训练和闭环命令。闭环复跑需要 [Isaac 和 ROS 2 环境](../baseline_guide.md)及本机场景资产、缓存和 checkpoint。[任务文件与本机依赖](DATA.md#任务配置与本机依赖)

```bash
out=$(mktemp -d /tmp/nav-research.XXXXXX)
/isaac-sim/python.sh scripts/diagnose_field_vision.py static \
  --root data/qa/field_diagnostics_20261130074213 --out "$out/field_static.json"
/isaac-sim/python.sh scripts/analyze_orchard_hard_negatives.py \
  --root data/qa/orchard_hard_negative_20261130 \
  --baseline data/qa/orchard_stop_pilot_20261130 \
  --previous data/qa/orchard_dynamic_20261130 --out "$out/orchard_abcd.json"
```
