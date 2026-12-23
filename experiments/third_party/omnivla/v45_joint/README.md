# V4.5 条件驾驶实验

远端 act 的 isaac-sim-601 容器，工作目录 /workspace/nav-platform/data/qa/v45_joint_1222。原始 H5 和所有权重留在远端。在同级新建空目录，复制这里的脚本。先核查 GPU、磁盘和独立 ROS 域，再执行

```bash
set -e
/isaac-sim/python.sh labels.py
/isaac-sim/python.sh yaw.py
test "$(wc -l <manifest.jsonl)" = 181
(
 source env.sh
 python -u encode.py
 python -u joint.py | tee train.log
 python probe.py
 python unseen.py
)
bash evaluate.sh
```

评估从已完成的 C??3.json 续跑，仅限同一模型和配置。切换模型必须换目录。report.py 的两个位置参数为含新版 JSON、图片、日志和 code.zip 的报告目录，以及含旧版 C??2.json 的目录。基线为 ../v4_eval_c_1716。原版 OmniVLA 仅用于冻结视觉和语言特征，best.pt 为新增策略头，需配套 text.pt 和原版编码器。特征仅用于训练缓存，无相似度检索。训练标签 target 依次为车体 x、y（米）、cos、sin、实测速度，8 个 0.4 秒步，超出采集范围以 mask 剔除。首帧历史缺失补零。complete 为目标制动后连续三个采样点低速，不能替代全任务验收。上层应独立核验位置和朝向。

## 调用限制

serve.py 的 req 依次为新任务标志、四条原文之一、[v,w,相对起始偏航]、指定直线位移长度减实际净位移。图像为 rgb.npy，前左右 RGB 各 224×224。任务切换时必须清空历史。res 传回 path、speed、angular、stop、completion、ms。policy.decode 按相同比例限速和角速度，停车概率达到 0.5 时归零。只在独立仿真中测试。动作策略无通用指令解析、无真实位置到达确认、无在线超时看门狗，未接入正式驾驶入口。禁止将实验推理服务直接用作实车控制。任意新文本只在 unseen.py 离线编码。
