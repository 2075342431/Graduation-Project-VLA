#!/usr/bin/env bash
# 启动阶段2 ROS 2 桥接（Isaac Sim 自带的 Jazzy rclpy/FastDDS，无需系统安装 ROS 2）
set -eo pipefail
source /isaac-sim/setup_ros_env.sh
# 容器间/同机通信不走共享内存（不同容器 IPC 命名空间不共享 /dev/shm）
export FASTDDS_BUILTIN_TRANSPORTS="${FASTDDS_BUILTIN_TRANSPORTS:-UDPv4}"
REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
# 驱动 >=570 的多卡宿主机 + 单卡容器里 NVENC 初始化会报 UNSUPPORTED_DEVICE（WebRTC 黑屏）；
# 该 shim 只把 RM 的 GPU 列表裁剪成容器里真实存在的 /dev/nvidiaN，见 tools/nvenc_fix/
if [ -f "$REPO_ROOT/tools/nvenc_fix/libnvidia_gpu_filter.so" ]; then
    export LD_PRELOAD="$REPO_ROOT/tools/nvenc_fix/libnvidia_gpu_filter.so${LD_PRELOAD:+:$LD_PRELOAD}"
fi
# NvStreamer 把 NvStreamer-*.etli 跟踪日志写到进程 CWD，切到 logs/ 避免堆在仓库根目录
mkdir -p "$REPO_ROOT/logs"
cd "$REPO_ROOT/logs"
exec /workspace/IsaacLab/isaaclab.sh -p "$REPO_ROOT/scripts/step2_ros2_bridge.py" "$@"
