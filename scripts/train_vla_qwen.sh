#!/usr/bin/env bash
# 训练 Qwen3-VL 特征动作头（只需特征缓存，不需要场景/ROS）
set -eo pipefail
cd "$(dirname "$0")/.."
exec /isaac-sim/python.sh "$(dirname "$0")/train_vla_qwen.py" "$@"
