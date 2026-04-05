#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."

PY=python3

echo "[distance-curr] Phase 1: short routes (2.0m - 4.8m)"
$PY project/drl_robot/train_td3.py \
  --steps 220000 \
  --save-path models/td3_nav_active_slam_dc_p1 \
  --load-model models/td3_nav_active_slam \
  --n-envs 8 \
  --difficulty hard \
  --device cuda \
  --sim-dt 0.08 \
  --max-lin 0.25 \
  --max-ang 0.6 \
  --max-steps 700 \
  --goal-min-dist 2.0 \
  --goal-max-dist 4.8 \
  --learning-rate 0.0002 \
  --batch-size 256 \
  --noise-sigma 0.12 \
  --lidar-fov-deg 120 \
  --active-slam \
  --slam-explore-bonus 0.02 \
  --slam-safety-penalty 0.22 \
  --slam-safe-dist 0.9 \
  --slam-danger-dist 0.40 \
  --slam-forward-bonus 0.02 \
  --slam-heading-bonus 0.02 \
  --slam-stall-penalty 0.025 \
  --slam-progress-epsilon 0.0025 \
  --slam-idle-penalty 0.005 \
  --slam-spin-penalty 0.008 \
  --slam-stall-terminate-steps 160 \
  --slam-stall-terminate-penalty 6.0 \
  --slam-shield-dist 0.85 \
  --slam-shield-steer 0.50 \
  --slam-risk-penalty 0.45 \
  --slam-global-safety-dist 0.85 \
  --slam-global-safety-penalty 0.30 \
  --timeout-distance-penalty 1.0

echo "[distance-curr] Phase 2: medium routes (2.0m - 6.6m)"
$PY project/drl_robot/train_td3.py \
  --steps 220000 \
  --save-path models/td3_nav_active_slam_dc_p2 \
  --load-model models/td3_nav_active_slam_dc_p1 \
  --n-envs 8 \
  --difficulty hard \
  --device cuda \
  --sim-dt 0.08 \
  --max-lin 0.25 \
  --max-ang 0.6 \
  --max-steps 700 \
  --goal-min-dist 2.0 \
  --goal-max-dist 6.6 \
  --learning-rate 0.0002 \
  --batch-size 256 \
  --noise-sigma 0.12 \
  --lidar-fov-deg 120 \
  --active-slam \
  --slam-explore-bonus 0.02 \
  --slam-safety-penalty 0.24 \
  --slam-safe-dist 0.9 \
  --slam-danger-dist 0.40 \
  --slam-forward-bonus 0.02 \
  --slam-heading-bonus 0.02 \
  --slam-stall-penalty 0.025 \
  --slam-progress-epsilon 0.0025 \
  --slam-idle-penalty 0.005 \
  --slam-spin-penalty 0.008 \
  --slam-stall-terminate-steps 160 \
  --slam-stall-terminate-penalty 6.0 \
  --slam-shield-dist 0.85 \
  --slam-shield-steer 0.50 \
  --slam-risk-penalty 0.45 \
  --slam-global-safety-dist 0.85 \
  --slam-global-safety-penalty 0.30 \
  --timeout-distance-penalty 1.0

echo "[distance-curr] Phase 3: full routes (2.0m - 9.0m)"
$PY project/drl_robot/train_td3.py \
  --steps 300000 \
  --save-path models/td3_nav_active_slam_distance_curr \
  --load-model models/td3_nav_active_slam_dc_p2 \
  --n-envs 8 \
  --difficulty hard \
  --device cuda \
  --sim-dt 0.08 \
  --max-lin 0.25 \
  --max-ang 0.6 \
  --max-steps 700 \
  --goal-min-dist 2.0 \
  --goal-max-dist 9.0 \
  --learning-rate 0.00015 \
  --batch-size 256 \
  --noise-sigma 0.10 \
  --lidar-fov-deg 120 \
  --active-slam \
  --slam-explore-bonus 0.02 \
  --slam-safety-penalty 0.26 \
  --slam-safe-dist 0.9 \
  --slam-danger-dist 0.40 \
  --slam-forward-bonus 0.02 \
  --slam-heading-bonus 0.02 \
  --slam-stall-penalty 0.025 \
  --slam-progress-epsilon 0.0025 \
  --slam-idle-penalty 0.005 \
  --slam-spin-penalty 0.008 \
  --slam-stall-terminate-steps 160 \
  --slam-stall-terminate-penalty 6.0 \
  --slam-shield-dist 0.85 \
  --slam-shield-steer 0.50 \
  --slam-risk-penalty 0.45 \
  --slam-global-safety-dist 0.85 \
  --slam-global-safety-penalty 0.30 \
  --timeout-distance-penalty 1.0

echo "[distance-curr] Done. Final model: project/drl_robot/models/td3_nav_active_slam_distance_curr.zip"
