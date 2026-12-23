set -eo pipefail
cd /workspace/nav-platform
d=$(realpath "$(python3 scripts/new_experiment_dir.py omni_pair_)")
echo "$d" |tee data/omnivla/pairs
sed 's/from research.v2.batch21 import Batch/from paired import Batch/;s/batch.capture.lidar(sim_step-batch.base,points)/pass/' scripts/v21_bridge.py > scripts/omni_pair_bridge.py
export ROS_DOMAIN_ID=218 PYTHONPATH="$PWD/data/omnivla:$PWD/scripts:$PWD"
sed '/install21.py/d;s/v21_bridge/omni_pair_bridge/' scripts/research/v2/collect21.sh > "$d/launch.sh"
bash "$d/launch.sh" A "$d" > "$d/run.log" 2>&1
