#!/usr/bin/env bash
# 渲染布局 QA 图（headless + 相机）
set -eo pipefail
REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
mkdir -p "$REPO_ROOT/logs"
cd "$REPO_ROOT/logs"
exec /workspace/IsaacLab/isaaclab.sh -p "$REPO_ROOT/scripts/render_layout.py" \
    --headless --enable_cameras "$@"
