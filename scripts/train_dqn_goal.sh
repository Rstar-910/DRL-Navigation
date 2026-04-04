#!/bin/bash
set -euo pipefail

cd /mnt/d/wsl_local_setup_bundle/wsl_local_setup_bundle

/home/rahul/miniconda3/bin/python -u project/drl_robot/train_dqn.py \
  --episodes 700 \
  --difficulty hard \
  --max-steps 350 \
  --curriculum-episodes 180 \
  --stop-after-solved 40 \
  --eps-decay-steps 180000 \
  --batch-size 128 \
  --replay-size 150000 \
  --target-sync 400 \
  --device cuda \
  --model-name dqn_nav_robot_goal_v2
