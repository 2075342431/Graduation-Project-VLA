# 精修果园 V2 回合、标签与产物协议

V2 配置为 `configs/tasks/research/refined_orchard_baseline_v2.json`。默认的旧版采集计划、旧任务 JSON、既有 V1 快照与实验结果仍按各自协议使用。V2 采集使用独立根目录，旧回合不会通过 V2 协议重新验收。现有脚本 `orchard_dataset.py` 的默认协议仍为 V1，运行 V2 时显式指定配置。Qwen 的主干与动作头结构沿用。

## 协议变化

| 项目 | V2 行为 |
| --- | --- |
| T2 地头转向 | 进入指定通道并继续至少 2 m 表示任务达标。示范可继续到录制终点。采集在开始人工停录制动时记录 `supervision_end_sim`。有效行驶段的 Stop 标签为 0，停录尾段屏蔽 Stop 和指令监督。未来时刻不在有效记录内的路点逐个屏蔽，理想中心线超出末端的路点也屏蔽。路点、几何及平滑损失和离线指标按同一掩码计算，FDE 使用最后一个有效路点。 |
| T3 目标停靠 | 在线与入库共用区域、航向、速度、里程计位移速率、角速度和连续时长。在线记录首次达标时刻、令策略保持空闲并再观察 0.5 仿真秒，单独记录停车是否维持。专家入库检查录制尾段连续停稳。 |
| 回合状态 | `task_reached` 记录达标，`stop_intent` 记录任务是否要求停车，`termination_reason` 记录结束原因，`safety_stop` 记录独立安全停车。初始化失败单列，采集记录在回合目录的 `summary.json`，评测记录在逐项结果和总数。 |
| 起点 | 桥接在应用带令牌的重置并推进一步物理后返回确认。采集和评测等待重置后的 RGB、Scan 与 odom，要求位置误差 ≤0.06 m、航向误差 ≤0.06 rad、低速连续 ≥0.35 仿真秒，RGB 和 Scan 与最新 odom 的时间差均 ≤0.15 仿真秒。评测开始前确认策略清空历史并空闲。 |
| 产物 | 提取、训练、推理使用同一套校验规则。缓存清单将 episode 字节、指令、帧时刻、帧号、特征内容与编码主干绑定。训练清单固定划分和标签协议，checkpoint 绑定该清单、实际张量和编码主干。历史缓存和 checkpoint 可在相应训练或策略入口显式加 `--legacy-artifacts`，可证实的冲突仍报错。V2 评测旧权重时，评测入口也需要同一显式标志。使用新输出目录保护历史产物。 |

## 复现命令

进入挂载了仓库的 Isaac Sim 容器，在 `/workspace/nav-platform` 执行。下例使用独立 ROS 域 186 和一个新目录。用于批量验证的无窗口桥接可在专用终端运行，结束后停止该测试桥接。

```bash
/isaac-sim/python.sh -m unittest discover -s tests -p test_refined_orchard_v2.py -v

export ROS_DOMAIN_ID=186
scripts/step2_run.sh --robot ranger --headless \
  --scene-dir agri_scene_generator/generated/modern_orchard_refined_seed_42_final
```

另一个容器终端采集和导出。下列命令分别采集一个 T2、T3 训练回合和一个 T1 验证回合，并使用导出的固定划分训练。

```bash
export ROS_DOMAIN_ID=186
out=data/qa/refined_orchard_v2_repro
mkdir -p "$out"
dataset=(/isaac-sim/python.sh scripts/orchard_dataset.py \
  --config configs/tasks/research/refined_orchard_baseline_v2.json --root "$out/dataset")
"${dataset[@]}" update --ros-domain "$ROS_DOMAIN_ID" --only T2 --limit 1
"${dataset[@]}" update --ros-domain "$ROS_DOMAIN_ID" --only T3 --limit 1
mkdir "$out/val-collection"
/isaac-sim/python.sh - "$out" <<'PY'
import sys
from pathlib import Path
from vla.data.orchard_baseline import OrchardPlan, json_bytes

target = Path(sys.argv[1]) / "val-collection"
plan = OrchardPlan("configs/tasks/research/refined_orchard_baseline_v2.json", Path.cwd())
tasks, metadata = plan.collection_documents([plan.slots["T1/lane_02/right_offset"]])
(target / "tasks.json").write_bytes(json_bytes(tasks))
(target / "metadata.json").write_bytes(json_bytes(metadata))
PY
scripts/collect_episodes.sh --expert centerline --fps 3 --speed .50 \
  --lateral-offset -.31 --yaw-offset -.11 --tasks "$out/val-collection/tasks.json" --out "$out/val-collection"
"${dataset[@]}" ingest "$out/val-collection"
snapshot=$("${dataset[@]}" snapshot)
"${dataset[@]}" export "$snapshot" "$out/export"
"${dataset[@]}" tasks "$out/eval-tasks"

/isaac-sim/python.sh - "$out" <<'PY'
import json
import sys
from pathlib import Path

config = json.loads(Path("configs/vlm_qwen3vl_2b.json").read_text())
config["max_edge"] = 224
(Path(sys.argv[1]) / "backbone-224.json").write_text(json.dumps(config))
PY
scripts/extract_vlm_features.sh --data "$out/export" --out "$out/features" --max-edge 224 --device cuda:0
scripts/train_vla_qwen.sh --data "$out/export" --features "$out/features" \
  --orchard-manifest "$out/export/manifest.json" --backbone-config "$out/backbone-224.json" \
  --out "$out/model" --epochs 1 --batch 16
```

另一个容器终端启动策略，等策略日志显示已加载 checkpoint，再启动评测。按任务筛选可控制验证规模。

```bash
export ROS_DOMAIN_ID=186
out=data/qa/refined_orchard_v2_repro
scripts/vla_policy_qwen.sh --ckpt "$out/model/best.pt" --agri-observations --device cuda:0 --max-v .40
# 以下命令在独立终端运行
manifest=$(/isaac-sim/python.sh -c 'import json,sys; from vla.data.artifacts import manifest_sha256; print(manifest_sha256(json.load(open(sys.argv[1]))))' "$out/model/artifact_manifest.json")
scripts/eval_vla.sh --tasks "$out/eval-tasks/tasks.json" \
  --task-name lane_01_to_lane_02_headland --task-name lane_01_stop_left_03 \
  --timeout 14 --checkpoint-manifest-sha256 "$manifest" --out "$out/eval"
```

### 初始化负例与停车保持夹具

把导出任务中的 `lane_01_stop_left_03` 单独复制到一个测试任务包，在 `tasks.json` 和配套 `metadata.json` 的同名任务中把 `spawn` 改为 `goal`。保持场景 ID 与其余字段。先在无策略发布者时运行下列评测，应记录 `policy_idle_not_confirmed`。再在同一 ROS 域启动停车规则策略并重跑，应看到 `task_reached`、`idle_confirmed` 和 `parking_maintained`。夹具从目标位姿起步，用于验证 ROS 重置、评分、结束和保持停车，学习策略闭环另测。

```bash
scripts/eval_vla.sh --tasks "$out/park-hold-fixture/tasks.json" --timeout 6 --out "$out/init-negative"
# 在策略终端执行
scripts/vla_policy_qwen.sh --no-vla --rule-v 0
# 在评测终端执行
scripts/eval_vla.sh --tasks "$out/park-hold-fixture/tasks.json" \
  --allow-rule-policy --timeout 6 --out "$out/park-hold"
```

## 2026-12-01 验证记录

实际产物保存在 Isaac 容器仓库下的 `data/qa/refined_orchard_v2_validation_20261201/`。固定快照 ID 为 `92302bb6e0e2b528f0c81b61678dd2e8553a2bfc7fcfe80ef4b9e46d7ec0fce7`。

| 检查 | 实测结果 |
| --- | --- |
| 回归 | V2 合成回归 7/7，AgriGen 既有测试 13/13。旧果园 checkpoint 默认拒绝缺失元数据，显式兼容时保留缺失的两个可选 CTE 参数。 |
| 真实采集 | 3 个回合完成重置确认并通过入库，共 551 帧。T1 验证槽位终点误差 0.091 m；T2 进入指定分支后行驶 4.87 m；T3 录制尾段连续停稳 3.03 s。 |
| T2 标签回放 | 294 帧有效 Stop 监督全为继续行驶，另有 13 帧 Stop 标签和 265 个未来路点槽被屏蔽。 |
| 初始化与停车保持 | 缺少策略应答用例单列 1 个初始化失败。T3 停车夹具达标用时 2.03 仿真秒，结束后确认策略空闲并维持停车。 |
| 严格产物链 | 冻结 Qwen 以 224 图像边长缓存 551 帧。训练一轮使用 400 个训练样本和 147 个验证样本，离线 ADE 为 0.882 m。在线加载与评测核对了同一产物清单 `fcbc3f1889f6ea8ad50a4862f17af4540d42b010e23c1bb8cf31c47cab693776`。 |
| 学习策略闭环 | 两个回合均通过初始化并在结束时确认策略空闲。14 仿真秒限时的小样本冒烟中，T2 在 8.60 s 触发安全停车，T3 于 14.03 s 超时，结果 0/2。 |

学习策略遥测见 `model-full-eval/eval_20261201_221117.json`，正向停车验证见 `park-hold-final/eval_20261201_220940.json`，初始化负例见 `init-negative/eval_20261201_220519.json`。
