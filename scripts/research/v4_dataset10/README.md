# V4 Dataset v1.0 与冻结诊断

本次独立目录为 /workspace/nav-platform/data/qa/v4_dataset10_ikdp8fds。运行环境为 act 上的 isaac-sim-601。模型和输入都使用远端版本，源批次 v4_bulk_xv5h9a9b 保持不变。使用独立目录复现时先检查 GPU 负载与空间。

```bash
cd /workspace/nav-platform
umask 022
src=$PWD/data/qa/v4_dataset10_ikdp8fds
out=$(python3 scripts/new_experiment_dir.py v4_dataset10_)
cp "$src"/{*.py,README.md,run.sh,template.html} "$out/"
export PYTHONPATH=$PWD
cd "$out"
/isaac-sim/python.sh freeze.py
/isaac-sim/python.sh package.py
/isaac-sim/python.sh variants.py
bash run.sh
python3 stats.py
sha256sum ../../omnivla/{v4_train.py,decode.py,adapters_v4.py,load.py,v4_real/result_ab_holdout/best.pt} ../../../third_party/OmniVLA/inference/run_omnivla.py > model.sha256
/isaac-sim/python.sh publish.py
```

- samples/train、samples/val、samples/balanced 位于 v1.0 内。medium 与 fixed 各有 train、val。统一从 variants.csv 的 relative_path 读取有效版本，文件哈希可复核。保留原始 samples.csv 供追溯，A040 第 13～17 帧的四秒目标已用显式帧号校正，动作不变。train.csv、balanced.csv 和 stratified_order.csv 中的 path 指向相同内容的来源。episodes 与 quarantine 保留原始和隔离 H5。部分文件为同一挂载卷内的硬链接，按只读使用，修改时先复制。
- train.csv 的 weight 先让六种技能等权，同技能内三方向等权，同方向内低中高偏差层按样本数平方根分配。偏差取横偏绝对值除以 0.1 米和航向误差绝对值除以 5 度的较大值，以 1、2 为分界。方向为第 8 路点横移，阈值 5 厘米。stratified_order.csv 是固定种子 20261221 的加权无放回次序，完整遍历时类别总量不变。balanced 是方向等量子集。验证集不做采样。相邻窗口彼此重叠。
- 根据冻结清单中原有灰度缩略图 RMSE ≤ 8 的规则检查新目标帧。goals.csv 为诊断候选，含 cross=True 的补充观测。variants.csv 排除这些目标。主配对集要求三个目标哈希互异且全部通过检查。每窗使用同一当前图、动作和任务文案。图像模式 6，种子 0，目标位姿输入置零，与上轮闭环一致。训练模块只用于初始化和加载样本。原版采用零增量适配器，旧 LoRA 采用 result_ab_holdout/best.pt。run.sh 只读权重，预测按模型和窗口单独存储。相同环境和输入下可断点重启，改输入需另建目录。
- metrics.csv 中 all、clean、paired 分别为全部、目标剔除近重复后、三组共同净集。ade、fde 单位米，w 为弧度每秒。predictions.jsonl 的 truth、pred 前两列每格 0.1 米，后两列是相对朝向余弦与正弦。diagnosis.csv 含逐次角速度、横向误差、路点误差。paired.csv 的差值均相对短距。expert 以即时专家角速度 ±0.02 分组，ref5 按第 5 点横移 ±0.05 米分组。sign 为解码角速度符号，oracle 为相同解码器输入真值路点的符号。nearRight、nearLeft 单独统计超过 ±0.02 的输出。避免把短距和远距重复算作不同轨迹。
