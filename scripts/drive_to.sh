#!/usr/bin/env bash
# 手动驾驶助手：按坐标开到指定点，或 --reset 回出生点（走 /cmd_vel + /odom + /reset）
set -eo pipefail
source /isaac-sim/setup_ros_env.sh
export FASTDDS_BUILTIN_TRANSPORTS="${FASTDDS_BUILTIN_TRANSPORTS:-UDPv4}"
export PYTHONPATH="/isaac-sim/exts/isaacsim.ros2.core/jazzy/rclpy:${PYTHONPATH:-}"
exec /isaac-sim/python.sh "$(dirname "$0")/drive_to.py" "$@"
