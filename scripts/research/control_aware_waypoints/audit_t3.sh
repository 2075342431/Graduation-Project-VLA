#!/usr/bin/env bash
set -euo pipefail
out=$1
trap 'printf "%s\n" "$?" >"$out/audit_t3.exit"' EXIT
export HF_HUB_OFFLINE=1 PYTHONPATH="$PWD/scripts:$PWD:${PYTHONPATH:-}"
old=data/qa/lawanle_interventions_uBvmYvwT
models=()
for seed in 0 1 2; do
    models+=(--model "Aplus_${seed}=$old/Aplus/language_seed$seed.pt"
        --model "Bmatched_${seed}=$old/Bmatched/language_seed$seed.pt"
        --model "Near_${seed}=$out/T3_near/language_seed$seed.pt"
        --model "Cmatched_${seed}=$out/Cmatched/language_seed$seed.pt"
        --model "Dmatched_${seed}=$out/Dmatched/language_seed$seed.pt")
done
/isaac-sim/python.sh scripts/audit_orchard_hard_negatives.py --prior data/qa/orchard_dynamic_20261130 \
    "${models[@]}" --out "$out/t3_same_observations.json"
