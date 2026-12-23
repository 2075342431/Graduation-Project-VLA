#!/usr/bin/env bash
# 绘制 VLA 轨迹 / 横向偏差 / 速度 / 最近障碍
set -eo pipefail
cd "$(dirname "$0")/.."
exec /isaac-sim/python.sh "$(dirname "$0")/plot_vla_run.py" "$@"
