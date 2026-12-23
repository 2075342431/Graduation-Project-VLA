#!/bin/bash
set -eo pipefail
cd /workspace/nav-platform
source data/qa/v49_joint_1222/env.sh
export PYTHONPATH="$PWD:$PYTHONPATH"
python -u experiments/v5/train.py
