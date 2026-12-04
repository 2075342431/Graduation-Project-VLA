# 实验数据与归档

Git 保存实验脚本、任务配置、可发布的指标 JSON、报告与精选派生图。原始观测、示范和闭环 HDF5、JSONL 遥测、权重、Qwen 缓存、批量评测、生成场景和运行日志保存在仿真工作站。现有已经跟踪的历史评估文件仍可从 Git 读取。[成果目录](results/) · [本机归档清单与 SHA-256](results/MANIFEST.json)

创建实验目录时，从仓库根目录运行以下命令。脚本打印挂载区中的新目录绝对路径，可直接传给 `--out`。目录沿用挂载区的属组继承，本机账户能列目录和读产物。

```bash
umask 022
out=$(python3 scripts/new_experiment_dir.py orchard_t1_)
```

原始 `mktemp -d` 目录默认为 `0700`。如果宿主机能看到历史目录名却打不开，可由目录所有者为该实验目录补齐读取和遍历权限。

## 本机数据位置

以下路径均相对仓库根目录。完整采集失败记录也保留在各自的目录内。

| 本机目录 | 数据与规模 | 仓库结果 |
| --- | --- | --- |
| `data/qa/field_diagnostics_20261130074213/` | 两布局各 15 组 RGB、扫描、位姿、CTE 和航向真值 | [静态完整性、区域响应与探针](results/field_static/) |
| `data/qa/joint_pilot_20261130/` | 两布局各 54 组联合扰动观测，另有左右果园专家可达性试跑 | [联合扰动与池化](results/field_joint/) |
| `data/qa/orchard_language_visible_20261130/` | 三对左右专家，6 条 HDF5、709 帧 | [配对检查与训练内拟合](results/orchard_language/) |
| `data/qa/orchard_stop_pilot_20261130/` | 4 条补充专家轨迹、Stop 训练、三个闭环遥测及原模型 A | [阈值与闭环](results/orchard_stop/) |
| `data/qa/orchard_dynamic_20261130/` | 6 条动态接管轨迹、A/B 对照闭环与模型 B | [新增标签与闭环](results/orchard_dynamic/) |
| `data/qa/orchard_hard_negative_20261130/` | 4 次采集尝试、16 次新增闭环及模型 C/D | [困难负样本与 24 回合判分](results/orchard_hard_negative/) |
| `data/qa/agrigen_v01/`、`data/qa/agrigen_v02/`、`data/qa/agrigen_v02_refined/` | 专家、接触探针、静态拍摄和三场景验收，生成场景位于 `agri_scene_generator/generated/` | [V0.1](results/agrigen_v01/) · [V0.2](results/agrigen_v02/) · [三类环境](results/agrigen_v02_refined/) |

## 格式与判分

- 静态样本包含 640×360 车载 RGB、360 束扫描、里程计实际位姿和对照中心线计算的真值。布局 JSON 与 CameraInfo 提供采样和相机基准。30 组样本的内容哈希和对齐检查见[静态完整性报告](results/field_static/integrity_and_regions.json)。
- 专家 HDF5 以 RGB 时间戳 `t` 对齐 `rgb_jpeg`、`odom_at_img`、`cmd_at_img`；记录文件可包含 `scan` 和深度。`odom` 和 `cmd` 保留源时间序列，`cte`、`heading_err`、`goal_ego` 提供辅助真值。目标坐标用于专家与评测，果园语言实验的模型输入为 RGB、指令、车速及扫描特征。
- 动态轨迹归档同时保留完整扫描、RGB 和每步遥测。可从 `ticks` 复核控制权、Stop 分数、原始和实际追踪路点、速度指令、里程计及安全终止。新增五秒路点监督限于一段完整的专家控制时域。
- 果园的 `closed_loop.json` 中 `regression` 对应历史起点，`independent` 对应本轮拟合未使用的两个同布局起点。`ever_in_correct_zone`、`premature`、`overshot`、`wrong_stop` 和 `success` 可独立检索。同回合可能先入区再越界。完整的判分阈值见[困难负样本报告](results/orchard_hard_negative/report.txt)。

## 任务配置与本机依赖

[版本化任务配置](../../configs/tasks/research/)与原采集配置逐字节一致。报告的命令保留原归档路径。新采集可以直接使用仓库中的对应 JSON；按 `--root` 读取任务文件的脚本需要将对应配置放到新工作目录下的 `tasks.json` 或 `eval_tasks.json`，并提供实际的 `episodes/` 等依赖。[原路径对应表](results/MANIFEST.json)

- 田间探针复现还需要 `data/episodes/field_v2/`、`data/episodes/coverage_v1/` 及对应的 `data/vlm_features/` 缓存；动作响应诊断需要 `runs/vla_qwen_cov_geom/best.pt`。联合池化脚本复用历史 `s000` 示例和本机 Qwen 模型。
- 果园 A/B 使用 `orchard_stop_pilot_20261130/language_seed0.pt` 与 `orchard_dynamic_20261130/weights/language_seed0.pt`。C/D 保存在 `orchard_hard_negative_20261130/C/` 和 `D/`。需要重训时使用新的输出目录，具体命令见[实验记录](EXPERIMENTS.md#复现入口)。

## 新实验入库

记录场景 ID、布局 ID、起点、种子、采集次数、训练与评估的 episode 划分、控制参数、指标和全部失败类别。任务配置写入 `configs/tasks/research/`。从本机归档挑选可发布的结果放入 `docs/research/results/`，并在清单中附上原路径和原始轨迹哈希。提交前用 `git diff --cached --stat` 审核范围，用 `git check-ignore -v <路径>` 核对运行产物。
