# V4.7 实验状态接口

在 act 的 /workspace/nav-platform/data/qa/v47_feedback_1222 下使用。依赖同级 v45_joint_1222 与 v46_lang_1222 的原脚本和权重。执行 source ../v46_lang_1222/env.sh 后运行 python unified.py 做两种模型推理检查，python verify.py 重算旧回合，python -m unittest test_feedback 测试状态判定。

Unified.begin(task_id, skill, instruction, mode) 清空上个任务的图像和状态时间窗。模式 lane 走定距头，short 走短动作头。step 输入当前前左右三张 224×224 RGB 图、仿真时间、实测速度和角速度、相对偏航、起点净位移，lane 另需 remaining。速度单位 m/s、角度 rad、时间 s、距离 m。按 2 Hz 使用。返回可序列化的内存字典，不发控制消息，不接上层。

prediction 保存模型输出，缺失字段为 null。lane 的 completion_probability 只估计停稳，short 的停车概率是零速动作类别的概率。execution 中 suggested_command 是建议动作，实际速度由观测传入。safety 中 risk 由外部雷达判定传入。goal_ok 需要由任务验收器连续提供，未知时不报完成。执行反馈可单独用 Feedback.observe 以里程计频率计算，此时 command 应传真实下发动作。停稳与目标条件连续满足一秒且无风险才判完成，持续两秒有运动命令却静止则标记卡死。偏差阈值 0.35 米。安全事件只报告，不执行制动。历史复核使用仿真目标和轨迹真值，不能证明模型自主判断任务完成。未修改旧模型或原始数据。
