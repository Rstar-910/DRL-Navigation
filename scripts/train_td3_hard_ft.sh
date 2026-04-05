#!/bin/bash
set -euo pipefail

cd /mnt/d/wsl_local_setup_bundle/wsl_local_setup_bundle

/home/rahul/miniconda3/bin/python -u project/drl_robot/train_td3.py \
  --steps 220000 \
  --save-path models/td3_nav_hard_smooth_ft1 \
  --difficulty hard \
  --device cuda \
  --sim-dt 0.1 \
  --max-lin 0.45 \
  --max-ang 0.35 \
  --learning-rate 0.0002 \
  --batch-size 256 \
  --load-model models/td3_nav_easy_smooth
