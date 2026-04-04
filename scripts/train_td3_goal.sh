#!/bin/bash
set -euo pipefail

cd /mnt/d/wsl_local_setup_bundle/wsl_local_setup_bundle

/home/rahul/miniconda3/bin/python -u project/drl_robot/train_td3.py \
  --steps 250000 \
  --save-path models/td3_nav_robot_hard_v1 \
  --n-envs 1 \
  --difficulty hard \
  --device cuda \
  --sim-dt 0.1 \
  --max-lin 0.5 \
  --max-ang 0.5
