set -eo pipefail
cd /workspace/nav-platform
export PYTHONPATH="$PWD/data/omnivla:$PWD/scripts:$PWD"
python3 data/omnivla/build_seq.py
sed 's/step2_ros2_bridge.py/seq_probe.py/g' scripts/step2_run.sh >scripts/run_seq.sh
export ROS_DOMAIN_ID=211 OMNI_KIT_ACCEPT_EULA=YES
for name in "$@"; do
    export WEIGHT="$name" DAGGER=0
    if [ "$name" = dagger ];then export WEIGHT=lora DAGGER=1;fi
    d=$(realpath "$(python3 scripts/new_experiment_dir.py seq_)")
    echo "$d"|tee "data/omnivla/$name.seq"
    bash scripts/run_seq.sh --robot ranger --headless --headless-sparse-camera --lidar-3d --duration 90 --scene-dir "$PWD/data/qa/v8_a_thin_row_barrier_i5wzchtm/thin_rail_scene" --omni-out "$d" >"$d/run.log" 2>&1
    test -s "$d/trace.jsonl"
done
