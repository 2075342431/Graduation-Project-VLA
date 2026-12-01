# 精修果园基线与增量数据集

本文记录 V1 的数据与实验口径。V2 的实现、兼容性与独立复现见[精修果园 V2 协议](REFINED_ORCHARD_V2.md)。

基线固定为 `modern_orchard_refined_seed_42_final`，使用 Ranger Mini 与原相机、雷达和 PhysX 碰撞体。协议、场景 ID、速度和覆盖条件保存在[基线配置](../../configs/tasks/research/refined_orchard_baseline.json)。

| 任务 | 指令和场景安排 | 验收 |
| --- | --- | --- |
| T1 通道跟随 | 沿通道前进到尽头，到地头停下。三条 22 m 通道，包含居中及左右偏置起点。 | 终点误差 ≤0.30 m，末端航向误差 ≤15°，无 PhysX 障碍物接触或专家急停。 |
| T2 地头路口转向 | 到前方地头路口左转或右转，进入相邻通道继续行驶。东侧有两对相邻通道，采四个有向连接。右转沿几何上同一条弧反向进入相邻行。 | 从地头进入指定分支后，沿该分支行驶 ≥2 m。计量时车体处在分支中心线两侧 0.60 m 内，且朝向分支的行驶方向。 |
| T3 目标停靠 | 停在左侧或右侧第三棵树旁。每条通道保留左右成对条件。 | 距第三棵树对应的树旁参考位姿 ≤0.50 m，纵向速度及里程计位移速率 ≤0.05 m/s，角速度 ≤0.08 rad/s 且连续保持 ≥2 s，朝向误差 ≤15°。距树干另记。 |
| T4 避障 | 可选，待独立加入倒伏树干的障碍条件。 | 通过障碍区，最近安全距离 ≥0.25 m。 |

首版覆盖表有 20 个条件，T1 10、T2 4、T3 6。第三条通道及与它相连的 T2 作为同场景留出，第二条通道的 T1 右偏回合作验证，其余用作训练候选。所有划分使用完整回合。T2 专家录制在转入相邻行后继续驶到预设录制终点，模型评测以进分支并继续 2 m 为成功。T2 录制结束时的零速属于采集终止，后续训练需按任务定义处理 Stop 标签。T1 评测另记 ±20° 前向扇区是否触发 0.35 m 的激光保护。

## 导入、补采和数据版本

从仓库根目录运行。CLI 默认将数据放在本机 `data/datasets/refined_orchard_baseline/`。

```bash
/isaac-sim/python.sh scripts/orchard_dataset.py status
/isaac-sim/python.sh scripts/orchard_dataset.py ingest 已有轨迹目录
/isaac-sim/python.sh scripts/orchard_dataset.py plan
```

`ingest` 用场景 ID、任务、速度及起点扰动识别已有条件，重新用协议核验原始遥测。原始 HDF5 按 SHA-256 存入 `objects/`，重复导入同内容会复用同一个对象。验收失败的回合保存在注册记录里，其条件仍显示为待补。任务协议修订后会用已有对象重新验收，原有快照仍能定位到当时使用的对象。

无人采集时在独立 ROS 域启动同一场景。由 `update` 根据缺口调用中心线专家。它先验证该域内的场景 ID、话题和控车发布者。

```bash
# 本机尚无场景包时，从版本化模板生成。
/isaac-sim/python.sh -m agri_scene_generator.generate_scene \
  --template modern_orchard_refined --seed 42 --asset-profile visual \
  --out agri_scene_generator/generated/modern_orchard_refined_seed_42_final

ROS_DOMAIN_ID=155 scripts/step2_run.sh --robot ranger --headless --duration 840 \
  --scene-dir agri_scene_generator/generated/modern_orchard_refined_seed_42_final

/isaac-sim/python.sh scripts/orchard_dataset.py update --ros-domain 155 --only T1 T2 T3
/isaac-sim/python.sh scripts/orchard_dataset.py snapshot
```

`update` 只采指定范围内尚无合格回合的条件，支持 `--limit` 分批补采。原始采集、运行配置与失败回合在本机 `acquisitions/`。同一组协议与回合生成同一个内容摘要。快照标注缺口，训练产物应记录所用快照 ID。

```bash
/isaac-sim/python.sh scripts/orchard_dataset.py export 快照JSON data/datasets/orchard_export_01
/isaac-sim/python.sh scripts/orchard_dataset.py tasks data/datasets/orchard_eval_01
```

`export` 校验 SHA-256，按 `train/`、`val/` 和 `test/` 输出可直接读取的 HDF5 副本，标注任务、指令、划分和快照 ID。原始文件保留采集时的指令与字节内容。训练和特征缓存只读取相应的训练与验证目录，使用 `test/` 做留出评估。

`tasks` 导出用于 `scripts/eval_vla.sh --tasks .../tasks.json` 的任务表和配套元数据。评测仍使用同一场景，终点和分支坐标留在评分侧。开始跑模型前，检查 checkpoint 的观测接口和任务范围。单任务权重的能力从对应闭环结果判断。

## T1 重训小试

2026-12-01 在本机 `data/qa/refined_orchard_retrain_3xIacmjL/` 保存了一轮 T1 重训。数据来自本场景的第一和第二条通道，复用一条已有的 0.60 m/s 示范并补采五条。按完整 episode 划分为 5 条训练、1 条验证，可用样本为 1329／247。保留冻结的 Qwen3-VL-2B 和几何融合动作头结构，以中心线监督路点，从头训练动作头。最佳验证 ADE 为 0.099 m，单个验证回合的 Stop 召回率为 100%。

独立闭环采用第一条通道的新起点和留出的第三条通道，速度上限均为 0.40 m/s。两回合沿通道分别推进 7.77 m 和 4.56 m，均偏离通道并触发激光安全停车，未进入地头目标区。该模型小试的遥测、图和 checkpoint 与专家数据集快照分别保存。

## 首版专家快照

2026-12-01 在本机冻结 `data/datasets/refined_orchard_baseline/snapshots/4a9ec22173f8f2e8.json`。导入已有 6 条示范后补齐 14 个缺口，验收 20 条、4201 帧，训练／验证／同布局留出为 12／1／7。另留一条 T3 朝向超限的失败回合。

| 任务 | 通过条件数 | 实测边界 |
| --- | ---: | --- |
| T1 | 10/10 | 最大终点误差 0.166 m，最大朝向误差 6.36° |
| T2 | 4/4 | 进指定分支后至少继续行驶 4.85 m |
| T3 | 6/6 | 最大参考位姿误差 0.170 m，最短停稳 3.03 s，最大朝向误差 9.21° |

重复执行已覆盖的 T3 补采显示「所选范围已覆盖」。首版快照已校验原始 HDF5 摘要并导出训练、验证与测试目录。表中通过数是专家示范验收。
