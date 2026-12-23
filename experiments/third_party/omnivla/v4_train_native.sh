#!/bin/bash
set -eo pipefail
umask 022
ROOT=/workspace/nav-platform/data
OUT="$1"
case "$OUT" in /workspace/nav-platform/data/qa/v4_train_native_*) ;; *) exit 2 ;; esac
test -d "$OUT" && test -w "$OUT"
cd "$ROOT/omnivla"
exec 9>/tmp/v4_native_training_queue.lock
flock -n 9 || { echo "另一 V4 原生提示训练任务在运行，拒绝争用"; exit 3; }
if test -e "$OUT/train.log"; then mv -- "$OUT/train.log" "$OUT/reports/previous_$(date +%s).log"; fi
test ! -e "$OUT/launcher.pid" || kill -0 "$(cat "$OUT/launcher.pid")" 2>/dev/null || rm -f -- "$OUT/launcher.pid"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export V4_TRAIN_PREFLIGHT_OK=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=3
export PYTHONPATH="$PWD"
export PATH="$PWD/miniconda3/envs/omnivla/bin:$PATH"
free="$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1)"
test "$free" -gt 12000
df --output=avail -k "$ROOT/qa" | tail -1 | awk '{ if ($1 < 2097152) exit 1 }'
if test -f "$OUT/dry_run.json" && test -f "$OUT/last.pt"; then
  python3 -c 'import json,sys; x=json.load(open(sys.argv[1])); assert "No language instruction" in x["prompt"] and x["val_outputs_finite"] and x["val_changed"]' "$OUT/dry_run.json"
  test -f "$OUT/train.log"
  echo "RESUME $$ $(date -Is)"
  exec python3 -u "$OUT/train.py" --data "$ROOT/qa/v4_dataset10_ikdp8fds/v1.0" --resume "$OUT/last.pt" --output "$OUT" --configured 2>&1 | tee -a "$OUT/train.log"
fi
if test -f "$OUT/dry_run.json"; then
  python3 -c 'import json,sys; x=json.load(open(sys.argv[1])); assert "No language instruction" in x["prompt"] and x["val_outputs_finite"] and x["val_changed"]' "$OUT/dry_run.json"
fi
test ! -e "$OUT/launcher.pid"
echo "$$" > "$OUT/launcher.pid"
python3 "$OUT/prepare.py" "$OUT"
nvidia-smi --query-gpu=index,uuid,name,memory.total --format=csv,noheader > "$OUT/gpu.jsonl"
echo "FULL $$ $(date -Is)"
set -o pipefail
python3 -u "$OUT/train.py" --data "$ROOT/qa/v4_dataset10_ikdp8fds/v1.0" --output "$OUT" --configured 2>&1 | tee "$OUT/train.log"
