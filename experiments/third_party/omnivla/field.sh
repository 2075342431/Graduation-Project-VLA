set -eo pipefail
cd /workspace/nav-platform
export PYTHONPATH="$PWD/data/omnivla:$PWD/scripts:$PWD"
python3 data/omnivla/make_field.py
sed 's/step2_ros2_bridge.py/field_probe.py/g' scripts/step2_run.sh >scripts/run_field.sh
export ROS_DOMAIN_ID=215 OMNI_KIT_ACCEPT_EULA=YES
parent=$(cat data/omnivla/more)
for name in "$@";do
    export WEIGHT=$name
    d=$parent/$name
    mkdir "$d"
    bash scripts/run_field.sh --robot ranger --headless --headless-sparse-camera --lidar-3d --duration 900 --scene-dir "$PWD/data/qa/v8_a_thin_row_barrier_i5wzchtm/thin_rail_scene" --omni-out "$d" >"$d/run.log" 2>&1
    grep 'RESULT' "$d/run.log"
done
