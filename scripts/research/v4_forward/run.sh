#!/bin/bash
set -eo pipefail
umask 022
OUT="$(cd "$(dirname "$0")" && pwd)"
case "${1:-}" in
  probe|val|goal|goal_lora|pair) ;;
  *) echo '用法：bash run.sh probe|val|goal|goal_lora [源v1.0路径]；或 bash run.sh pair 当前图 目标图' >&2; exit 2 ;;
esac
cd /workspace/nav-platform/data/omnivla
exec 9>"$OUT/infer.lock"
flock -n 9
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=3 TOKENIZERS_PARALLELISM=false
export PYTHONPATH="$PWD"
export PATH="$PWD/miniconda3/envs/omnivla/bin:$PATH"
test "$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1)" -gt 20500
python -u "$OUT/forward.py" "$@"
