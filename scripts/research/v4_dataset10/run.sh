#!/bin/bash
set -eo pipefail
umask 022
OUT="$(cd "$(dirname "$0")" && pwd)"
cd /workspace/nav-platform/data/omnivla
exec 9>"$OUT/infer.lock"
flock -n 9
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=3 TOKENIZERS_PARALLELISM=false
export PYTHONPATH="$PWD"
export PATH="$PWD/miniconda3/envs/omnivla/bin:$PATH"
test "$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1)" -gt 20500
python -u "$OUT/infer.py"
