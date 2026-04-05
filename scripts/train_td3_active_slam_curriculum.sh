#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."

PY=python3

echo "[curriculum] Phase 1: normal map pretrain"
$PY project/drl_robot/train_td3.py \
  --steps 300000 \
  --save-path models/td3_nav_active_slam_norm \
  --n-envs 8 \
  --difficulty normal \
  --device cuda \
  --sim-dt 0.08 \
  --max-lin 0.30 \
  --max-ang 0.6 \
  --max-steps 700 \
  --learning-rate 0.0003 \
  --batch-size 256 \
  --noise-sigma 0.14 \
  --lidar-fov-deg 120 \
  --active-slam \
  --slam-explore-bonus 0.02 \
  --slam-safety-penalty 0.10 \
  --slam-safe-dist 0.9 \
  --slam-danger-dist 0.40 \
  --slam-forward-bonus 0.04 \
  --slam-heading-bonus 0.02 \
  --slam-stall-penalty 0.03 \
  --slam-progress-epsilon 0.0025 \
  --timeout-distance-penalty 1.0

echo "[curriculum] Phase 2: hard map fine-tune"
$PY project/drl_robot/train_td3.py \
  --steps 650000 \
  --save-path models/td3_nav_active_slam_hard_curr \
  --load-model models/td3_nav_active_slam_norm \
  --n-envs 8 \
  --difficulty hard \
  --device cuda \
  --sim-dt 0.08 \
  --max-lin 0.30 \
  --max-ang 0.6 \
  --max-steps 700 \
  --learning-rate 0.0002 \
  --batch-size 256 \
  --noise-sigma 0.12 \
  --lidar-fov-deg 120 \
  --active-slam \
  --slam-explore-bonus 0.02 \
  --slam-safety-penalty 0.12 \
  --slam-safe-dist 0.9 \
  --slam-danger-dist 0.40 \
  --slam-forward-bonus 0.04 \
  --slam-heading-bonus 0.02 \
  --slam-stall-penalty 0.03 \
  --slam-progress-epsilon 0.0025 \
  --timeout-distance-penalty 1.0

echo "[curriculum] Done. Final model: project/drl_robot/models/td3_nav_active_slam_hard_curr.zip"
