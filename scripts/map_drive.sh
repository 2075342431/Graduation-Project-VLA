#!/usr/bin/env bash
# 建图行驶（里程计闭环），配合宿主机 slam_toolbox 使用
set -eo pipefail
source /isaac-sim/setup_ros_env.sh
export FASTDDS_BUILTIN_TRANSPORTS="${FASTDDS_BUILTIN_TRANSPORTS:-UDPv4}"
export PYTHONPATH="/isaac-sim/exts/isaacsim.ros2.core/jazzy/rclpy:${PYTHONPATH:-}"
exec /isaac-sim/python.sh "$(dirname "$0")/map_drive.py" "$@"
