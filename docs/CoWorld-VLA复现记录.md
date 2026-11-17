# CoWorld-VLA 复现记录（NAVSIM PDMS / v2 EPDMS）

论文：CoWorld-VLA: Thinking in a Multi-Expert World Model for Autonomous Driving（arXiv 2605.10426）
官方仓库：https://github.com/AFARI-Research/CoWorld-VLA
复现日期：2026-11-16，机器：单卡 RTX 5090（32GB），Ubuntu，251GB RAM。

## 1. 结论

- 官方推理链路在单卡上跑通：Qwen3-VL-2B + VGGT-1B + V-JEPA 2.1 ViT-G 三编码器 + HMEF flow planner，
  评测使用 NAVSIM v1.1 devkit 的官方 navtest split（136 log / 12,146 场景）。
- 全量 navtest（12,146 场景）PDMS = **0.9001**，论文报告 90.0（NAVSIM v1），复现成功。
- 5 个 log、242 个场景的快速子集 PDMS = 0.9114，与全量一致。
- NAVSIM v2.2 EPDMS（one-stage navtest 协议）：242 场景子集 EPDMS = 0.9014；全量 12,146 场景
  评测进行中（论文 v2 报告 90.0）。v2 metric cache 另建，耗时约 68 分钟。
- 单场景约 0.82s（1.22 it/s），显存峰值约 29.3GB，全量单卡实测 2 小时 45 分。

## 2. 目录与版本

| 内容 | 路径 |
| --- | --- |
| 仓库 | /workspace/CoWorld-VLA |
| Python 3.10 venv | /workspace/coworld_env |
| 权重 | /workspace/coworld_assets/{vjepa,hf} |
| NAVSIM v1.1 devkit | /workspace/navsim |
| NAVSIM v2.2 devkit（EPDMS） | /workspace/navsim_v2 |
| 数据/缓存 | /workspace/navsim_workspace/{dataset,exp/metric_cache} |

版本细节见 `env/versions.txt` 的 `coworld_*` 段。

### 依赖安装要点

NAVSIM/nuPlan devkit 的固定依赖（torch 2.0.1、numpy 1.23）与 sm_120 不兼容，处理方式：

```bash
uv venv /workspace/coworld_env --python 3.10
# 先装 torch 2.10.0+cu128，再 --no-deps 安装 nuplan-devkit / navsim，最后手动补缺失依赖
```

关键版本：torch 2.10.0+cu128、transformers 5.20.2、numpy 1.26.4、timm 1.0.31。

## 3. 代码改动（仅一处）

`models/vlm/qwen3_vl.py`：把写死的 `attn_implementation="flash_attention_2"` 改为

```python
attn_implementation=os.environ.get("COWORLD_ATTN_IMPL", "sdpa")
```

原因：flash-attn 对 sm_120 无现成 wheel，编译成本高。SDPA 数值上等价（注意力实现差异），
其余代码未改。加载 checkpoint 时无 missing keys，仅 1 个 unexpected key
`action_head.head.traj_mask_token`（推理不用，无影响）。

## 4. 数据准备

- navtest 原始相机包共 32 个 tgz、约 128GB；推理只需 `cam_f0`（agent 的 SensorConfig 只开前视相机），
  采用边下载边解压 `*/CAM_F0/*` 的方式，落盘 75,122 帧 / 15GB。
- navtest 目录（`OPENSCENE_DATA_ROOT`）：

```
dataset/
  navsim_logs/test/                  # 147 个 log pkl（官方 navtest 过滤后 136 个）
  sensor_blobs/test/<log>/CAM_F0/    # 仅前视相机
  maps/                              # nuPlan 地图
```

- metric cache 由 NAVSIM 官方脚本生成（12,146 场景，约 2.9GB）：

```bash
source /workspace/navsim_workspace/env.sh
cd /workspace/navsim
python navsim/planning/script/run_metric_caching.py train_test_split=navtest \
  cache.cache_path=$NAVSIM_EXP_ROOT/metric_cache
```

## 5. 评测

环境变量（`/workspace/navsim_workspace/env.sh`）：

```bash
export NUPLAN_MAP_VERSION=nuplan-maps-v1.0
export NUPLAN_MAPS_ROOT=/workspace/navsim_workspace/dataset/maps
export NAVSIM_EXP_ROOT=/workspace/navsim_workspace/exp
export NAVSIM_DEVKIT_ROOT=/workspace/navsim
export OPENSCENE_DATA_ROOT=/workspace/navsim_workspace/dataset
export COWORLD_VLM_MODEL_PATH=/workspace/coworld_assets/hf/Qwen3-VL-2B-Instruct
export COWORLD_VGGT_MODEL_PATH=/workspace/coworld_assets/hf/VGGT-1B
export COWORLD_VJEPA_CKPT=/workspace/coworld_assets/vjepa/vjepa2_1_vitG_384.pt
export COWORLD_CHECKPOINT=/workspace/coworld_assets/hf/checkpoints/model_state_dict.pt
export COWORLD_ATTN_IMPL=sdpa
```

全量：

```bash
cd /workspace/CoWorld-VLA
NPROC_PER_NODE=1 COWORLD_OUTPUT_DIR=$NAVSIM_EXP_ROOT/pdm_full \
  ./scripts/evaluation/run_coworld_navsim_pdm.sh --no-vlm-cache
```

`--no-vlm-cache`：官方未发布 VLM 特征缓存，直接前向即可（单次评测不必先建缓存）。

子集（快速验证，5 个 log / 242 场景）：用 `--scene-filter-yaml /workspace/navsim_workspace/subset_chunk0.yaml`。
注意 navtest 的官方 SceneFilter 由 `tokens` 列表（2Hz 采样）决定场景；只给 `log_names` 会退化成逐帧
（10Hz）生成，与 metric cache 交集为 0。子集 yaml 必须显式列出 navtest token。

### NAVSIM v2.2 EPDMS（one-stage navtest 协议）

EPDMS 需要 navsim v2.2 devkit、v2 版 metric cache（含红绿灯观测、human 轨迹、地图参数等）
和 one-stage 伪闭环协议（非反应式 log replay 交通 + 两帧 extended comfort）。v1.1 的缓存不可复用。

- devkit：`/workspace/navsim_v2`（v2.2），用 `PYTHONPATH=/workspace/navsim_v2` 遮蔽 v1.1 的
  editable install，无需改动 venv。
- 建缓存（136 log / 12,146 token，8 线程约 68 分钟；输出 `/workspace/navsim_workspace/exp/metric_cache_v2`）：

```bash
cd /workspace/navsim_v2
PYTHONPATH=/workspace/navsim_v2 /workspace/coworld_env/bin/python \
  navsim/planning/script/run_metric_caching.py train_test_split=navtest \
  metric_cache_path=$NAVSIM_EXP_ROOT/metric_cache_v2 \
  worker=ray_distributed_no_torch worker.threads_per_node=8
```

- 评测脚本：`/workspace/CoWorld-VLA/eval/eval_navsim_epdms.py`，按官方
  `run_pdm_score_one_stage.py` 的逻辑实现：`LogReplayTrafficAgents`（non_reactive）、
  `PDMScorerConfig(human_penalty_filter=True)`、`PDMSimulator/proposal_sampling = 40×0.1s`，
  评完后用 `infer_start_adjacent_mapping` + `SceneAggregator`（one_stage_only）补上
  `two_frame_extended_comfort`，再 `compute_final_scores` 得到 EPDMS。每 500 个 token
  落一次 raw checkpoint，进程中断后重跑会自动跳过已完成 token。

```bash
cd /workspace/CoWorld-VLA
PYTHONPATH=/workspace/navsim_v2:/workspace/CoWorld-VLA /workspace/coworld_env/bin/python \
  eval/eval_navsim_epdms.py \
  --config configs/coworld_inference.yaml --checkpoint $COWORLD_CHECKPOINT \
  --navsim-log-path $OPENSCENE_DATA_ROOT/navsim_logs/test \
  --sensor-blobs-path $OPENSCENE_DATA_ROOT/sensor_blobs/test \
  --metric-cache-path $NAVSIM_EXP_ROOT/metric_cache_v2 \
  --scene-filter-yaml /workspace/navsim_v2/navsim/planning/script/config/common/train_test_split/scene_filter/navtest.yaml \
  --output-dir $NAVSIM_EXP_ROOT/epdms_full --checkpoint-every 500
```


## 6. 结果

| 设置 | 场景数 | PDMS | NC | DAC | EP | TTC | Comfort | DDC |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 子集（5 log） | 242 | 0.9114 | 1.000 | 0.959 | 0.845 | 1.000 | 1.000 | 0.990 |
| **全量 navtest** | **12,146** | **0.9001** | 0.991 | 0.970 | 0.840 | 0.964 | 1.000 | 0.985 |
| 论文（NAVSIM v1） | 12,146 | 90.0 | — | — | — | — | — | — |

EPDMS（NAVSIM v2.2，one-stage navtest 协议）：

| 设置 | 场景数 | EPDMS | NC | DAC | DDC | TLC | EP | TTC | LK | HC | EC |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 子集（5 log） | 242 | 0.9014 | 1.000 | 0.959 | 1.000 | 1.000 | 0.878 | 1.000 | 0.967 | 0.996 | 0.836 |
| **全量 navtest** | 12,146 | 评测中 | — | — | — | — | — | — | — | — | — |
| 论文（NAVSIM v2） | 12,146 | 90.0 | — | — | — | — | — | — | — | — | — |

- 子集 EPDMS 结果文件：`/workspace/navsim_workspace/exp/epdms_subset242/`。
- 全量结果文件：`/workspace/navsim_workspace/exp/pdm_full/2026.11.16.18.20.34/`
  （`pdm_results_chunk0.json` + `pdm_merged_aggregate.json`）。
- 12,146 / 12,146 个场景全部有效，无推理异常；中位数 0.9497。
- 运行区间 2026-11-16 18:20:34 → 21:05:23，约 2h45m，平均 1.22 it/s。

## 7. 偏离与限制

- **EPDMS 用 one-stage navtest 协议**（navsim v2.2 `run_pdm_score_one_stage`）：非反应式 log replay
  交通、`human_penalty_filter=True`、两帧 extended comfort；未评测 navhard 两阶段伪闭环场景
  （官方论文的 EPDMS 主表同为 navtest one-stage）。
- **v2 与 v1 devkit 共存**：v2.2 代码在 `/workspace/navsim_v2`，评测时用 `PYTHONPATH` 遮蔽 v1.1
  editable install；venv 未重建。
- **attention 用 SDPA** 而非 flash-attn（见第 3 节）。
- **单卡**而非论文的多卡；推理时间线更慢，结果应一致。
- **仅 CAM_F0**：与官方 agent 的 SensorConfig 一致，不影响指标。
- 环境为“新 torch + 旧 devkit 代码”的混合组合，未做训练侧验证。

## 8. 排错备忘

- `hf download` 整仓下载 VGGT 会同时拉 model.pt 与 model.safetensors（各 5GB）；`VGGT.from_pretrained`
  走 `PyTorchModelHubMixin`，只认 `model.safetensors`/`pytorch_model.bin`，只需前者。
- Ray 的 metric caching 会把 `/tmp/ray` 写满磁盘，结束后可删。
- metric caching 未结束时 `MetricCacheLoader` 报 metadata csv 不存在；等它写完 `metadata/*.csv` 再评测。
- 重启后若报 `IsADirectoryError`，检查 SceneLoader 参数顺序：`(data_path, sensor_blobs_path, ...)`。
