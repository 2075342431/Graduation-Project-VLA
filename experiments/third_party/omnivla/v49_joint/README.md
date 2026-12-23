# V4.9 仿真复现

在 act 的 isaac-sim-601 容器 /workspace/nav-platform/data/qa 下创建独立目录，复制本目录脚本，不要覆盖已有结果。依赖相邻 v45_joint_1222、v46_lang_1222、v48_shared_1222 和 v8_multilayout_bc_vs_correction_nt4d5xu5 目录，使用原 OmniVLA 离线环境。先核实空闲 GPU 和至少 35 GB 磁盘、ROS 域 106 可用。

1. 创建 raw、features 子目录，运行 bash resume.sh。前 14 个文件生成后另开 shell 执行 (source env.sh && python audit.py pilot)。失败复位按原编号续跑 resume.sh。实际采集期间两次调整复位搜索范围，最终保留双向搜索，仿真不保证逐帧一致。
2. 在同目录运行 bash pipeline.sh，缓存、质检、训练和 C 回归串行执行。若并行采集需保证足够显存。验证 grep '^END' C.log 共 76 条。只有首次运行或独立新目录可全程重训，已有权重时用 bash evaluate.sh 仅补缺测项。
3. 执行 (source env.sh && python stress.py && python scores.py)。本地 fetch.sh 固定读取本次 v49_joint_1222，复现请修改源和目标目录。report.py 是本次结果专用报告模板，重新实验须核对统计和文字。raw/*.npz 中 job 对应任务标签，track 按时间、位置 x/y、航向、车速、角速度、净位移、航向变化、接触力、下发速度和角速度排列。训练指令按 cache.py 组内采样，含同一意图多种说法。
