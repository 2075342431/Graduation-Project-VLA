set -eo pipefail
dir=~/桌面/nav-vla/v4/V4.9扩采与闭环
mkdir -p "$dir"
ssh act "docker exec -w /workspace/nav-platform/data/qa/v49_joint_1222 isaac-sim-601 bash -c 'tar cf - {old,new,manifest,stress,language,A,B,plan}.json train.log best.pt C{113,553,593}*.jpg C{113,553,593}.json *.inputs'" | tar xf - -C "$dir"
sha256sum "$dir/best.pt"
python3 report.py "$dir"
