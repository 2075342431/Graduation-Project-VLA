#!/usr/bin/env bash
# 运行 Qwen3-VL 特征策略（需要 Isaac 桥接；使用前停掉 Nav2 的 /cmd_vel）
set -eo pipefail
source /isaac-sim/setup_ros_env.sh
export FASTDDS_BUILTIN_TRANSPORTS="${FASTDDS_BUILTIN_TRANSPORTS:-UDPv4}"
export PYTHONPATH="/isaac-sim/exts/isaacsim.ros2.core/jazzy/rclpy:${PYTHONPATH:-}"
cd "$(dirname "$0")/.."
exec /isaac-sim/python.sh "$(dirname "$0")/vla_policy_qwen.py" "$@"
