# V2.0 决策接口

运行环境是 act 容器 /workspace/nav-platform 上支持 --lidar-3d、--four-cameras 的 V8 桥接。install.py 从该环境桥接生成独立采集入口，遇到不兼容版本会停止。不要在共享 ROS 域运行脚本演示。

    ROS_DOMAIN_ID=217 bash scripts/research/v2/capture.sh --duration 12 --v2-demo --v2-out /tmp/new_episode
    /isaac-sim/python.sh scripts/research/v2/inspect_run.py /tmp/new_episode

去掉 --v2-demo 时只被动采集外部控制，录制结束执行 decisions.py 目录 指令 --source 来源，按观测时刻生成候选监督数据。每次新建目录，一回合一目录。未审核样本默认 trainable=false。steps 的 audit_pose 只供评测，applied 是斜坡限制后下发的 v,w，不代表实测速率。frames 的 lidar 指向最近已采集的点云。图像路径相对回合目录。

Runner 接收 policy(state) 回调。每次 observe 传当前四路文件索引和可选车体系相对目标，历史按 8+1 采样。回调返回最多四个 [m/s,rad/s]。每个物理步调用 command，interrupt 立即中止，控制层仍须独立做安全检查。在线日志写原预测和实际执行时长，离线标签取未来实际下发速度的分段均值，含截断掩码。真实专家标签、策略权重和训练留到后续阶段。
