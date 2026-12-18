# V8 A · OmniVLA 原版试跑

act 上运行 bash ~/omnivla.sh 进入 isaac-sim-601 的 omnivla 环境。工作目录为 /workspace/nav-platform/data/omnivla，复制本目录的 Python 文件至该处。独立 Miniconda 环境通过 .pth 复用 coworld_env 的 CUDA PyTorch，使用上游指定的 Transformers bc339d9ad707454c0c115970db43c260067c61ab。该环境依赖容器现有包。模型 NHirose/omnivla-original 固定版本 e36a84d4923c041149d441f93f3bdb7092bb5f07，权重留在远端。

在项目根目录运行 python3 data/omnivla/generate.py 生成独立仿真入口。回到 data/omnivla 用 HF_HUB_OFFLINE=1 miniconda3/envs/omnivla/bin/python -u serve.py 启动单客户端推理服务，出现 READY 后用另一终端在 data/omnivla 运行 bash run.sh。结束后关闭本次服务。脚本针对当前桥接文件和已有场景，单回合运行。

前视图 + 自车坐标系目标（前、左，0.1 m 单位），原版权重推理。局部控制与停车保护在模型外。有效记录 data/qa/omni_zero_91twlmw5，首次坐标转换错误的调试记录排除。把有效记录复制到桌面 nav-vla/回放/OmniVLA原版零样本 后用本机 python3 replay.py 生成离线回放。

## 无拓扑图的双分支实验

本地源码放在 experiments/third_party/omnivla。部署目录是容器内的 data/omnivla，另复制 scripts/research/v8_p2/appearance_trials/vision.py 至部署目录。所有下面的相对路径都从 /workspace/nav-platform 起算。

1. 用 python3 scripts/research/v2/install21.py 生成 v21_bridge.py。进入 data/omnivla 后运行 bash collect.sh。另一终端等首条结果写出后在同目录运行 bash pipeline.sh，按当前批次的 36 回合检查，压缩已结束回合的深度数据并训练。experts 文件指向最新一次采集。训练依赖固定的 V2.1 数据目录，运行前检查 data.py。
2. train.py 复用上游推理代码，训练时只在进程内解除两处 no_grad，保持上游目录不变。验证以整回合隔离，best.pt 由 ADE 选出，last.pt 是末轮。权重只包含适配器。每次训练应使用新目录，以免混合指标。
3. 在仓库根目录依次运行 python3 data/omnivla/mission_gen.py 和 python3 data/omnivla/memory_gen.py 生成仿真脚本。进入 data/omnivla 运行 HF_HUB_OFFLINE=1 miniconda3/envs/omnivla/bin/python -u adapted.py。等 READY 后在另一终端同目录提供 DEEPSEEK_API_KEY 环境变量并运行 bash adapted.sh。勿同时运行 dual.py，两者共享 Unix socket。结束后关闭本次服务。
4. 本机将 adapted_run 对应的帧和 trace.jsonl 放入桌面 nav-vla/回放/OmniVLA微调对照，另复制训练目录里的 A/results.jsonl、split.json、metrics.jsonl 到该目录根部。运行 python3 compare.py --adapted 与 python3 latest.py '本次状态'。依赖原版视觉记忆组对应目录。

当前复现实验依赖 V8 A 场景、已部署的容器桥接文件及历史观测。上层只读取图片、语义阶段和历史决策，几何专家与仿真真值只用于采集、制作标签和复盘。

## 方向诊断、序列记忆和同图配对

工作目录为容器 data/omnivla。依赖前述环境、原版、上一轮 experts 与 adapted_run 指针，scripts/omni_probe.py 和 scripts/v21_bridge.py。四相机采集调用 bash pairs.sh。确认 pairs 指针创建后运行 python3 index_seq.py。以 HF_HUB_OFFLINE=1 miniconda3/envs/omnivla/bin/python diag.py 记录 192 条前向，避免向同一 diag.jsonl 重复追加。bash run_stages.sh 在采集完成后构建配对清单、跑 40 条条件对照、依次启动三个闭环，退出时回收模型服务。磁盘空间紧张时需注意每次保存的相机深度帧。默认闭环权重保持冻结，隔离框架实验不调用云端。勿并发覆盖指针或运行同名 socket。

current.py 是最新报告入口。同步 pairs 目录中的 diag.jsonl、balanced.jsonl、paired_eval.jsonl、memory、views 到桌面 nav-vla/回放/OmniVLA方向诊断与记忆引导，将 base.seq、lora.seq、dagger.seq 指向目录内容分别同步至其下同名子目录（不带 .seq），记录目录名到 runs.txt，再运行 python3 current.py。在线接管记录只作审查，不自动更新训练权重。

## 跨起点与跨行验收

本地入口为 experiments/third_party/omnivla，部署在容器 data/omnivla。请在该目录运行。已有 pairs、experts、dagger.seq 和 V8 历史回放是本阶段的数据依赖。不要并行覆盖目录指针。

1. bash expand.sh 扩展四组配对。运行完成后，使用 miniconda3/envs/omnivla/bin/python field.py 合并历史图片及位姿索引。
2. bash first.sh 串行跑原版与在线专家。每组按 southbound、northTurn、southTurn、unseen 重置。所有场景只使用一个进程轮流重置，起点来自记忆加扰动。
3. bash fit.sh 生成标签、重新从基础模型挂载 LoRA 并跑验证与候选闭环；update.sh 是等待接管组完成后触发 fit.sh 的便利脚本。chosen.pt 只表示训练轮间最佳，不代表发布。分支权重选择由 field_server.py 的 restore 控制。
4. 设置用户环境中的 DEEPSEEK_API_KEY 后运行 bash mission_field.sh。cloud 模式固定原版权重，DeepSeek 负责阶段核验，遇到阻止、异常或失配结束回合。没有密钥时不要将失败声明为成功。
5. pack_field.py base coach candidate cloud 在标准输出产生包含缩略图的 tar。将其解包到桌面 nav-vla/回放/多起点记忆与四行验收，再从 more 指针对应目录同步 field/、metrics.jsonl、split.json、balanced.jsonl、views/ 和 A/results.jsonl。运行 cold_start.py，最后运行 field_report.py 重建架构页与数据页。更早的 latest.py 和 current.py 仅供旧试验存档重建，会覆盖同名架构页面。

本次数据位置 data/qa/omni_more_lvzw3h4s。原始 JPEG 和冻结权重均保留在远端。

补充诊断：assisted.sh 与 verified.sh 对应原版 + 仿真真值定位 + 在线专家接管。前者现场历史记录来自双图核验接口，当前 mission_review.py 已更新为三图核验，因此重新执行时会使用三图。复现时必须使用新的输出目录，既有结果不会被自动覆盖。pack_field.py 导出时将 assisted verified 也加入参数。三图诊断不计入自主成绩。


## V4 数据契约与 OmniVLA 小批量训练联调

V4 的样本契约位于 `vla/data/omnivla_contract.py`，schema 为 `v4.omnivla.sample.v1`。当前模型适配器使用 OmniVLA 原生双图输入（当前前视图 + 目标前视图）；四相机掩码和图像字节已经保存在 `.npz` 中，左右后相机尚未进入上游 `num_images_in_input=2` 编码器。

在远端先用 `/isaac-sim/python.sh` 将旧 Episode 显式迁移到新副本，再生成小批量 `.npz`：

```bash
/isaac-sim/python.sh /workspace/nav-platform/scripts/migrate_episode_v4.py SOURCE.h5 --output /workspace/nav-platform/data/omnivla/v4_real/episodes/NAME.h5 --overwrite
/isaac-sim/python.sh /workspace/nav-platform/scripts/build_omnivla_dataset.py /workspace/nav-platform/data/omnivla/v4_real/episodes/*.h5 --output-dir /workspace/nav-platform/data/omnivla/v4_real/dataset --validation-count 1 --frame-stride 80 --max-frames 8 --allow-shared-layout
```

然后在 omnivla 环境执行 `v4_train.py`（远程部署目录为 `data/omnivla`）：

```bash
HF_HUB_OFFLINE=1 miniconda3/envs/omnivla/bin/python -u v4_train.py --train-dir /workspace/nav-platform/data/omnivla/v4_real/dataset/samples/train --val-dir /workspace/nav-platform/data/omnivla/v4_real/dataset/samples/val --output /workspace/nav-platform/data/omnivla/v4_real/result --epochs 2 --batch-size 2 --allow-shared-layout
```

`--allow-shared-layout` 只用于本轮 V8 A 同布局的工程冒烟；正式训练必须去掉它，并按独立布局隔离 train/val/test。2026-12-18 的远端冒烟结果是 40 条训练、8 条验证、2 轮，验证 L1 0.8789 → 0.7977，输出 `best.pt`、`last.pt` 和 `metrics.json`。

### 四相机采集入口与 v4_smoke 更新

远端采集器现在支持 `--four-cameras`，在保留 V8/AgriGen 任务逻辑的基础上写出 `camera_{left,right,rear}_jpeg/valid` 和 `v4.episode.v1` 元数据。无效侧视槽位因远端 h5py 空变长字节段错误写 1 字节占位，读取与导出时由 mask 排除。

`v4_smoke.py` 现在接受任意有效的四相机掩码，只要前视为真且有效相机带真实 JPEG；报告会列出四路 mask，并明确写出 `consumed_cameras` 为 `current_front`/`target_front`，左右后为 `carried_but_not_consumed`。2026-12-18 用一条 29 帧四相机短采样本完成 1 步真实前向/反向冒烟（loss 0.5704、grad_norm 1.1363、梯度有限）；该轨迹因采集超时 `success=0`，只用于接口验证。
