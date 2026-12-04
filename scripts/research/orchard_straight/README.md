# 精修果园 T1 多候选 DAgger 小试

本实验使用 `modern_orchard_refined_seed_42_final`。先用已有 T1 专家回合拟合初始头，随后由该策略在通道 1、2 实际闭环。每个策略访问观测用中心线几何专家重新标注，以原示范与新增观测混合后训练。第三通道整条留出，闭环独立起点从居中、左偏、右偏三个条件选取。

冻结原 Qwen3-VL-2B 的空间编码。动作头用激光和车速估计横偏、航向，从图像语言特征和几何特征预测三个模式的速度尺度、排序与 Stop。三个固定模式各生成十个 0.5 s 间隔的自车系路点，速度与回正距离不同。选择器用实际扫描剔除净空不足或含倒退路点的候选，在其余候选中取模型评分最高的一条，交给原纯跟踪器。任务中心线仅参与标注、试验结束护栏和评分。

演示特征使用历史空间缓存，读入时检查帧时刻、指令和张量形状。聚合回合原始 RGB、scan、里程计、三条候选、选择、控制及 Stop 保存在本机 HDF5。一次 rollout 产生连续相关帧，按完整回合记录和划分。

## 运行

以下命令从仓库根目录执行。需要本机旧 T1 示范与缓存、Qwen 权重和 ROS 域 43 中正在运行的同场景桥接。运行脚本在开始前检查桥接场景、传感器发布者和控车发布者。每个回合会重置仿真车。

```bash
source /isaac-sim/setup_ros_env.sh
export ROS_DOMAIN_ID=43 FASTDDS_BUILTIN_TRANSPORTS=UDPv4 HF_HUB_OFFLINE=1
export PYTHONPATH="$PWD/scripts:$PWD:/isaac-sim/exts/isaacsim.ros2.core/jazzy/rclpy:${PYTHONPATH:-}"
umask 022
out=$(python3 scripts/new_experiment_dir.py refined_orchard_multitraj_dagger_)
pilot=scripts/research/orchard_straight
/isaac-sim/python.sh "$pilot/fit.py" "$out" bc 400 --prepare
/isaac-sim/python.sh "$pilot/run.py" "$out" collect
/isaac-sim/python.sh "$pilot/fit.py" "$out" matched 200
/isaac-sim/python.sh "$pilot/fit.py" "$out" dagger 200
/isaac-sim/python.sh "$pilot/run.py" "$out" dagger
```

初始策略更新 400 次。两个后训练组从同一个初始 checkpoint 起步，使用相同的 200 次更新和 48 样本 Batch。DAgger 每批抽取 32 条原示范与 16 条新增状态，等预算组每批只抽原示范。采集仅开启几何专家诊断接管，独立评测关闭接管。左右独立回合设定短程验证时限，居中回合评估完整走廊和地头停稳。
