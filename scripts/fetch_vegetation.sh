#!/usr/bin/env bash
# 按需镜像 Isaac 6.0 官方植被资产（USD + MDL + 纹理）
set -eo pipefail
cd "$(dirname "$0")/.."
exec /isaac-sim/python.sh scripts/fetch_vegetation.py "$@"
