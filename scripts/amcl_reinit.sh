#!/usr/bin/env bash
# 阶段 3：AMCL 参数下发 + 位姿重初始化（用 Isaac 自带 rclpy）
set -eo pipefail
source /isaac-sim/setup_ros_env.sh
export FASTDDS_BUILTIN_TRANSPORTS="${FASTDDS_BUILTIN_TRANSPORTS:-UDPv4}"
export PYTHONPATH="/isaac-sim/exts/isaacsim.ros2.core/jazzy/rclpy:${PYTHONPATH:-}"
cd "$(dirname "$0")/.."
exec /isaac-sim/python.sh "$(dirname "$0")/amcl_reinit.py" "$@"
