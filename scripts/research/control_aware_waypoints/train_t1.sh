#!/usr/bin/env bash
set -euo pipefail
out=$1
trap 'printf "%s\n" "$?" >"$out/train_t1.exit"' EXIT
export HF_HUB_OFFLINE=1
prior=data/qa/refined_orchard_retrain_3xIacmjL
for arm in equal near; do
    /isaac-sim/python.sh scripts/train_vla_qwen.py --data "$prior/episodes" --features "$prior/features" \
        --out "$out/T1_$arm" --arch geomfusion --ideal-waypoints --epochs 24 --batch 48 --seed 0 \
        --wp-scale-y 1 --geom-wp-weight 1 --cte-weight 1 --heading-weight .5 --waypoint-horizon "$arm"
done
