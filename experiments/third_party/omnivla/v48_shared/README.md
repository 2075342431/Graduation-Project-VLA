# V4.8 共享驾驶策略

仅在 act 容器 isaac-sim-601 的 /workspace/nav-platform/data/qa 下新建空目录复现。依赖同级的 v45_joint_1222、v46_lang_1222、原 OmniVLA 权重和 C 场景。核对 GPU 与 ROS 域 104。勿在存档目录覆盖已有结果。

```bash
(source env.sh && python cache.py && python -u shared.py >train.log)
bash evaluate.sh >sim.log 2>&1
(source env.sh && python -u refine.py >refine.log)
mkdir retry
cp *.sh *.py retry/
cp candidate.pt retry/best.pt
sed -i '/^    lanes(\*args)/d' retry/batch.py
(cd retry && bash evaluate.sh >sim.log 2>&1)
```

Driver.begin 初始化任务。Driver.step 以 2 Hz 接收前左右 RGB、运动状态、任务内时间、风险与可选目标核验值，返回预测和内存状态。运动向量依次为线速度、角速度、相对起始偏航、进度量。最后一项在农业定距任务使用截断的剩余位移，在短动作使用当前净位移，统一模型尚需外部正确选择状态语义。没有上层接入。仿真评分独立于模型，未提供 goal_ok 时不会声称任务完成。速度与停车由语言意图和运动状态分支预测，视觉进入转向与轨迹。禁止依赖该策略紧急制动。
