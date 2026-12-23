# V4 果园专家批次复现

运行环境为 act 的 isaac-sim-601 容器，工作区 /workspace/nav-platform。2026-12-21 批次位于 /workspace/nav-platform/data/qa/v4_bulk_xv5h9a9b 。本目录是自包含的批次入口，依赖该工作区内的远端桥接、IsaacLab、V8 场景、采集器和数据契约。以 A.inputs、B.inputs 的 SHA-256 为准。不要用本地旧桥接替代远端脚本。

## 运行

在容器项目根目录执行。先核实 GPU、存储和 ROS 域 87 空闲。将下方 src 换成脚本所在目录即可复用已有运行快照。脚本在派生副本中使用 PhysX Ranger 四轮驱动和四相机，停止 ROS 订阅回调的控制入口，仿真内部同步采集。训练和测试布局 C 均不参与。

```bash
cd /workspace/nav-platform
nvidia-smi
df -h .
umask 022
src=/workspace/nav-platform/data/qa/v4_bulk_xv5h9a9b
out=$(python3 scripts/new_experiment_dir.py v4_bulk_)
cp "$src"/{batch.py,pilot.py,prepare.py,run.sh,audit.py,geometry.py,finalize.py,replay.py,report.py,page.html,README.md} "$out/"
bash "$out/run.sh" > "$out/collection.log" 2>&1
cd "$out"
export PYTHONPATH=/workspace/nav-platform OPENBLAS_NUM_THREADS=1
/isaac-sim/python.sh audit.py
/isaac-sim/python.sh finalize.py
/isaac-sim/python.sh replay.py
python3 report.py result/report
mkdir -p result/report/code
cp *.py *.html README.md run.sh result/report/code/
python3 -m zipfile -c result/report/code.zip result/report/code
```

同目录再次执行 bash run.sh 时先校验已有回合，跳过已完成 ID。创建 PAUSE 文件会在回合边界中断，移走后再续跑。挂载磁盘空闲低于 25 GiB 时停止。audit.py --watch 可在独立终端按已完成 H5 持续检查，finalize.py --preview 仅做中途快照。重跑审核应使用独立目录，避免混合不同版本的既有 NPZ 和清单。首次试采通过后写 pilot.ok。数据在 pending 写完并校验后才进入 episodes。首个工程试跑的目标属性为三维，未纳入正式数据。正式回合目标位置和朝向已分开。原批次 A001～A048 使用元数据障碍物，旧入口保存于 initial/。后续扩展到所有非地面碰撞体，新跑默认全程使用扩展范围。PhysX 浮点误差与复位过程可能改变复现时的具体通过率。

## 数据口径

- A、B 各有 5 条行，01～04 用于本批任务。任务来源由 scene_input/sim_scene/tasks.json 的几何和 metadata.json 的布局标识确定，B 强制设为 val。用真值纯追踪跟踪直线或四分之一圆转入，保留完整轨迹、预定目标、实际起点、相机内外参。采集频率 2 Hz，状态、命令与最大接触力分量 60 Hz。lidar_ranges 乘 lidar_dirs 可恢复雷达系点云，正无穷表示未命中，lidar_ring 给出线号。没有直接使用 ROS 网络接收时间。
- episodes.csv 记录回合与源文件校验和。frames.csv 的 camera 位依次代表前左右后。samples.csv 的 file 相对 raw_npz/，以 id 和 frame 回查前视原图与逐帧指标。actual 和 command 分别为 3.2 秒实测横移和将车速角速度指令积分后的横移分组。L 左、S 近直、R 右。keep 为 full、recovery 或 reject。balanced 只标记训练窗口。合格 NPZ 通过硬链接组织，避免重复存储。
- 候选必须有真实 4 秒目标图。窗口逐帧检查摄像头、激光、里程计和时间对齐，比较实测路点与 0.1 m 归一化标签。里程计位移及控制方向相反、前进不足、目标窗靠近接触、可疑碰撞盒等原因见 reason。复位超限立即停车，短回合没有足够长的动作窗口。只有失败回合中完整、方向一致且误差收敛的安全窗口才可单列纠偏。失败样本不进入 train、val。读取训练脚本仅提取 _sample_dict 函数，用双前视图加载，未运行训练。
- 离线报告展示的是 2026-12-21 批次，重新采集时应按新失败案例、场景构成和监测范围修订报告中的案例说明。复核原始回放可直接在本地用 python3 report.py 报告目录 重建页面。
