#!/usr/bin/env bash
# 容器内离线建图（不依赖 slam_toolbox）：订阅 /scan + /odom 出 pgm+yaml
set -eo pipefail
source /isaac-sim/setup_ros_env.sh
export FASTDDS_BUILTIN_TRANSPORTS="${FASTDDS_BUILTIN_TRANSPORTS:-UDPv4}"
export PYTHONPATH="/isaac-sim/exts/isaacsim.ros2.core/jazzy/rclpy:${PYTHONPATH:-}"
cd "$(dirname "$0")/.."
exec /isaac-sim/python.sh "$(dirname "$0")/build_map.py" "$@"
