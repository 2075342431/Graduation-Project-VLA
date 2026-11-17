#!/usr/bin/env bash
# 发一个 Nav2 目标点（用 Isaac 自带 rclpy + nav2_msgs；Nav2 必须已运行）
set -eo pipefail
source /isaac-sim/setup_ros_env.sh
export FASTDDS_BUILTIN_TRANSPORTS="${FASTDDS_BUILTIN_TRANSPORTS:-UDPv4}"
export PYTHONPATH="/isaac-sim/exts/isaacsim.ros2.core/jazzy/rclpy:${PYTHONPATH:-}"
cd "$(dirname "$0")/.."
exec /isaac-sim/python.sh "$(dirname "$0")/nav2_goal.py" "$@"
