#!/usr/bin/env bash
set -euo pipefail
out=$1
trap 'printf "%s\n" "$?" >"$out/train_t3.exit"' EXIT
export HF_HUB_OFFLINE=1 PYTHONPATH="$PWD/scripts:$PWD:${PYTHONPATH:-}"
feature_source=data/qa/lawanle_interventions_uBvmYvwT/features
if [[ ! -d "$out/features" ]]; then
    cp -a --reflink=auto "$feature_source" "$out/features"
fi
common=(--prior data/qa/orchard_language_visible_20261130 --root data/qa/orchard_stop_pilot_20261130
    --dynamic data/qa/orchard_dynamic_20261130/episodes --groups language --seed-count 3
    --optimizer-steps 1440 --stop-positive-weight 1.3153526970954357 --feature-cache "$out/features")
/isaac-sim/python.sh scripts/fit_orchard_stop_pilot.py "${common[@]}" --waypoint-horizon near --weights-dir "$out/T3_near" --out "$out/fit_T3_near.json"
/isaac-sim/python.sh scripts/fit_orchard_stop_pilot.py "${common[@]}" --balance-dynamic --weights-dir "$out/Cmatched" --out "$out/fit_Cmatched.json"
/isaac-sim/python.sh scripts/fit_orchard_stop_pilot.py "${common[@]}" --balance-dynamic --hard-negatives data/qa/orchard_hard_negative_20261130/episodes --weights-dir "$out/Dmatched" --out "$out/fit_Dmatched.json"
