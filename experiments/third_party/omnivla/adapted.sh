set -e
cd /workspace/nav-platform
sed 's/from recall import decide,encode/from progress import Reviewer,encode; decide=Reviewer()/' scripts/memory_probe.py > scripts/adapted_probe.py
cd data/omnivla
sed 's/memory_probe/adapted_probe/g;s/omni_memory_/omni_adapted_/;s/memory_run/adapted_run/' memory.sh > launch_adapted.sh
bash launch_adapted.sh
