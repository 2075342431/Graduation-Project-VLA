#!/usr/bin/env bash
# 离线提取 Qwen3-VL 特征（不需要 Isaac 场景/ROS）
set -eo pipefail
cd "$(dirname "$0")/.."
exec /isaac-sim/python.sh "$(dirname "$0")/extract_vlm_features.py" "$@"
