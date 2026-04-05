#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."

python3 project/drl_robot/train_champion.py \
  --algos ppo,td3,sac \
  --seeds 0,1 \
  --normal-steps 250000 \
  --hard-steps 350000 \
  --n-envs 8 \
  --device cuda \
  --sim-dt 0.08 \
  --max-lin 0.25 \
  --max-ang 0.6 \
  --eval-episodes 10 \
  --final-eval-episodes 100
