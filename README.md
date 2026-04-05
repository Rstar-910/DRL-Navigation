# AURA_FARMING

## DRL Navigation Stack (WSL2 + Gazebo Harmonic)

This repository contains a deep reinforcement learning navigation stack for a differential-drive robot in Gazebo.
It includes DQN, TD3, PPO, SAC (via champion training), hybrid Cartographer safety demo, and GA path replay utilities.

![WSL setup image](image.png)

## Current Repository Contents

Top-level items currently tracked in this workspace:

- `project/` : main Python code, environment, logs, models, and worlds
- `scripts/` : one-command launch, training, resume, and demo wrappers
- `Results/` : exported JSON/TensorBoard snapshots and screenshots
- `README_WSL_SETUP.md` : full Windows + WSL setup guide
- `requirements.txt` : Python dependencies
- `demo.mp4`, `semo.mp4`, `demo_preview.gif` : recorded demos

## Project Structure

```text
project/drl_robot/
  nav_env.py
  train.py
  train_dqn.py
  train_td3.py
  train_champion.py
  run_demo.py
  run_dqn_demo.py
  run_td3_demo.py
  run_deterministic_demo.py
  ga_path_planner.py
  find_td3_solution_case.py
  summarize_route.py
  logs/
  models/
  world/
    nav_world.sdf
    nav_world_hard.sdf

scripts/
  start_gazebo_direct.sh
  start_gazebo_novnc.sh
  stop_desktop.sh
  train_dqn_goal.sh
  train_td3_goal.sh
  train_td3_hard_ft.sh
  train_td3_active_slam.sh
  train_td3_active_slam_curriculum.sh
  resume_td3_active_slam_tuned.sh
  resume_td3_active_slam_distance_curriculum.sh
  train_champion.sh
  run_cartographer_td3_hybrid.sh
  run_ga_path_replay.sh
  REPORT.md

Results/
  ros2_dqn_ws_tb_logs*.json
  ros2_dqn_ws_tb_logs_cuda_train*.json
  Screenshot *.png
```

## Environment

Recommended stack:

- Windows 11
- WSL2 + WSLg
- Ubuntu 22.04
- ROS 2 Jazzy
- Gazebo Harmonic
- Python 3.10+

For complete OS and middleware setup, follow `README_WSL_SETUP.md`.

## Python Dependencies

```bash
python3 -m pip install -U pip
python3 -m pip install -r requirements.txt
```

`requirements.txt` currently contains:

- numpy
- matplotlib
- torch
- imageio
- imageio-ffmpeg
- tensorboard

## Quick Start

### 1) Launch Gazebo

```bash
bash scripts/start_gazebo_direct.sh project/drl_robot/world/nav_world.sdf
```

### 2) Run DQN policy demo

```bash
python3 project/drl_robot/run_dqn_demo.py \
  --model project/drl_robot/models/dqn_nav_robot_goal_v2.pt \
  --episodes 10 \
  --difficulty hard \
  --device cpu
```

### 3) Run TD3 policy demo

```bash
python3 project/drl_robot/run_td3_demo.py \
  --model project/drl_robot/models/td3_nav_active_slam_distance_curr \
  --episodes 5 \
  --difficulty hard
```

## Training Workflows

### DQN goal training

```bash
bash scripts/train_dqn_goal.sh
```

### TD3 baseline goal training

```bash
bash scripts/train_td3_goal.sh
```

### TD3 Active-SLAM training

```bash
bash scripts/train_td3_active_slam.sh
```

### TD3 Active-SLAM curriculum (normal to hard)

```bash
bash scripts/train_td3_active_slam_curriculum.sh
```

### TD3 Active-SLAM resume/tune

```bash
bash scripts/resume_td3_active_slam_tuned.sh
```

### TD3 distance curriculum resume

```bash
bash scripts/resume_td3_active_slam_distance_curriculum.sh
```

### Multi-algorithm champion training (PPO, TD3, SAC)

```bash
bash scripts/train_champion.sh
```

## Demo and Analysis Utilities

### Cartographer + TD3 hybrid safety run

```bash
bash scripts/run_cartographer_td3_hybrid.sh
```

### Genetic path planner with Gazebo replay

```bash
bash scripts/run_ga_path_replay.sh
```

### Deterministic movement profile test

```bash
python3 project/drl_robot/run_deterministic_demo.py --profile square
```

### Find a reproducible TD3 success case

```bash
python3 project/drl_robot/find_td3_solution_case.py
```

### Summarize a route JSON

```bash
python3 project/drl_robot/summarize_route.py project/drl_robot/logs/td3_solution_route.json
```

## Logs, Models, and Results

- Training logs: `project/drl_robot/logs/`
- Trained models and checkpoints: `project/drl_robot/models/`
- Exported result artifacts: `Results/`

Open TensorBoard:

```bash
tensorboard --logdir project/drl_robot/logs --port 6006 --host 0.0.0.0
```

Then browse to `http://localhost:6006`.

## Important Notes

- Start Gazebo before running demo/inference scripts.
- Some scripts detect and prefer `/home/rahul/miniconda3/bin/python` when present.
- A few shell scripts currently contain absolute `cd /mnt/d/wsl_local_setup_bundle/wsl_local_setup_bundle` paths. If you run from a different location, update those lines to `cd "$(dirname "$0")/.."` for portability.
- Browser streaming mode is available via `scripts/start_gazebo_novnc.sh`; stop it with `scripts/stop_desktop.sh`.
- The detailed technical report is available at `scripts/REPORT.md`.