# AURA_FARMING

## DRL Navigation on WSL + Gazebo Harmonic

This repository contains a mobile robot navigation stack using deep reinforcement learning with a script-first workflow.
Current work is centered on DQN and TD3 pipelines, including active-SLAM reward shaping, deterministic motion tests, and a multi-algorithm champion trainer.

![WSL setup image](image.png)

## What Is In This Repo

- Gazebo-compatible navigation environment with hard and normal maps
- DQN training and replay/policy demos
- TD3 training and demos, including hybrid safety mode
- Active-SLAM flavored TD3 training scripts
- PPO/TD3/SAC champion selection training pipeline
- Ready-to-run WSL scripts for launch, training, and demos

## Project Layout

```text
project/drl_robot/
  nav_env.py
  train_dqn.py
  run_dqn_demo.py
  train_td3.py
  run_td3_demo.py
  run_deterministic_demo.py
  train_champion.py
  ga_path_planner.py
  world/
    nav_world.sdf
    nav_world_hard.sdf
scripts/
  start_gazebo_direct.sh
  train_dqn_goal.sh
  train_td3_goal.sh
  train_td3_active_slam.sh
  train_td3_active_slam_curriculum.sh
  train_champion.sh
  run_cartographer_td3_hybrid.sh
  run_ga_path_replay.sh
README_WSL_SETUP.md
requirements.txt
```

## Environment

Recommended host setup:

- Windows 11
- WSL2 + WSLg
- ROS 2 Jazzy
- Gazebo Harmonic
- Python 3.10+

For complete setup instructions, use README_WSL_SETUP.md.

## Quick Start

### 1) Install Python dependencies

```bash
python3 -m pip install -U pip
python3 -m pip install -r requirements.txt
```

### 2) Start Gazebo GUI

```bash
bash scripts/start_gazebo_direct.sh project/drl_robot/world/nav_world.sdf
```

### 3) Run DQN demo

```bash
python3 project/drl_robot/run_dqn_demo.py \
  --model project/drl_robot/models/dqn_nav_robot.pt \
  --episodes 10 \
  --difficulty hard \
  --device cpu
```

## Training Workflows

### DQN (goal-focused)

```bash
bash scripts/train_dqn_goal.sh
```

### TD3 baseline

```bash
bash scripts/train_td3_goal.sh
```

### TD3 active-SLAM

```bash
bash scripts/train_td3_active_slam.sh
```

### Multi-algorithm champion training (PPO, TD3, SAC)

```bash
bash scripts/train_champion.sh
```

Outputs include champion artifacts such as:

- project/drl_robot/models/nav_champion.zip
- project/drl_robot/models/nav_champion_meta.json

## Demo Workflows

### TD3 policy demo

```bash
python3 project/drl_robot/run_td3_demo.py \
  --model project/drl_robot/models/td3_nav_active_slam \
  --episodes 5 \
  --difficulty hard
```

### Deterministic smoothing test (no RL)

```bash
python3 project/drl_robot/run_deterministic_demo.py --profile square
```

### Cartographer + TD3 hybrid safety demo

```bash
bash scripts/run_cartographer_td3_hybrid.sh
```

### Successful Gazebo Recording

<video src="demo.mp4" controls muted playsinline width="900">
  Your browser does not support the video tag.
</video>

If the inline player does not render on your GitHub view, open directly: [demo.mp4](demo.mp4)

## Logs and Models

- Training logs: project/drl_robot/logs/
- Saved models: project/drl_robot/models/

You can inspect TensorBoard logs with:

```bash
tensorboard --logdir project/drl_robot/logs --port 6006 --host 0.0.0.0
```

Then open http://localhost:6006.

## Notes

- Run Gazebo before launching demo scripts.
- Some scripts auto-detect and use /home/rahul/miniconda3/bin/python when present.
- For ROS and WSL troubleshooting, refer to README_WSL_SETUP.md.