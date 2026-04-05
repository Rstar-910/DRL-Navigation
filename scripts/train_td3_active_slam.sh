#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."

python3 project/drl_robot/train_td3.py \
  --steps 350000 \
  --save-path models/td3_nav_active_slam \
  --n-envs 8 \
  --difficulty hard \
  --device cuda \
  --sim-dt 0.08 \
  --max-lin 0.25 \
  --max-ang 0.6 \
  --learning-rate 0.0003 \
  --batch-size 256 \
  --lidar-fov-deg 120 \
  --active-slam \
  --slam-explore-bonus 0.03 \
  --slam-safety-penalty 0.25
