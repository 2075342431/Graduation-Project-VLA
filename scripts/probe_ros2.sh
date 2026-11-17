#!/usr/bin/env bash
# 用 Isaac Sim 自带的 rclpy 独立收听桥接话题（验证用，不启动仿真）
set -eo pipefail
source /isaac-sim/setup_ros_env.sh
export FASTDDS_BUILTIN_TRANSPORTS="${FASTDDS_BUILTIN_TRANSPORTS:-UDPv4}"
export PYTHONPATH="/isaac-sim/exts/isaacsim.ros2.core/jazzy/rclpy:${PYTHONPATH:-}"
exec /isaac-sim/python.sh "$(dirname "$0")/ros2_probe.py" "$@"
