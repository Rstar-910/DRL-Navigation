#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."

python3 project/drl_robot/ga_path_planner.py \
  --difficulty normal \
  --start -5.8,-5.8 \
  --goal 5.8,5.8 \
  --population 140 \
  --generations 600 \
  --waypoints 8 \
  --success-fitness 30.0 \
  --replay-gazebo \
  --interp-step 0.08 \
  --output project/drl_robot/logs/ga_best_path.json
