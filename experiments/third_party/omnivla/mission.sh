set -e
cd ../..;umask 022;d=$(python3 scripts/new_experiment_dir.py omni_lang_);d=$(realpath "$d");echo "$d"|tee data/omnivla/lang_run
export ROS_DOMAIN_ID=216 OMNI_KIT_ACCEPT_EULA=YES;sed 's/step2_ros2_bridge.py/language_probe.py/g' scripts/step2_run.sh >scripts/run_language_probe.sh
bash scripts/run_language_probe.sh --robot ranger --headless --headless-sparse-camera --lidar-3d --duration 720 --scene-dir "$PWD/data/qa/v8_a_thin_row_barrier_i5wzchtm/thin_rail_scene" --omni-out "$d" >"$d/run.log" 2>&1;tail -6 "$d/run.log"|cut -c1-140
