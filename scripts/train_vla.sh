#!/usr/bin/env bash
# 训练 VLA-lite（只需 Python，不需要 Isaac 场景/ROS）
set -eo pipefail
cd "$(dirname "$0")/.."
exec /isaac-sim/python.sh "$(dirname "$0")/train_vla.py" "$@"
