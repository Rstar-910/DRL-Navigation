# AURA_FARMING

<div align="center">

**Autonomous Unified Reinforcement Agent — Navigation**

*Deep Reinforcement Learning for Mobile Robot Navigation*
*WSL2 + Gazebo Harmonic + ROS 2 Jazzy*

---

![Platform](https://img.shields.io/badge/Platform-Windows%2011%20%2B%20WSL2-0078D4?style=flat-square&logo=windows)
![Simulator](https://img.shields.io/badge/Simulator-Gazebo%20Harmonic-FF6600?style=flat-square)
![ROS](https://img.shields.io/badge/ROS%202-Jazzy-22314E?style=flat-square&logo=ros)
![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=flat-square&logo=python)
![PyTorch](https://img.shields.io/badge/PyTorch-2.2%2B-EE4C2C?style=flat-square&logo=pytorch)

</div>

---

## What Is This?

AURA_FARMING trains a mobile robot to navigate from any random start to any random goal in a 2D obstacle arena — using only local LiDAR data and relative goal pose. No maps. No GPS. Just deep RL.

Four algorithms compete: **DQN**, **TD3**, **PPO**, **SAC**. The best one wins via automated champion selection. Active-SLAM reward shaping helps the robot explore safely rather than crashing into walls.

**Best result so far: DQN at 95.11% success rate on the hard 15-obstacle map.**

![Setup screenshot](image.png)

Demo file: [demo.mp4](demo.mp4)

<details>
<summary>Demo video</summary>

<video controls playsinline preload="metadata" width="900">
  <source src="./demo.mp4" type="video/mp4" />
  Your browser does not support HTML5 video. Please use the direct link below.
</video>

[Open demo.mp4 directly](demo.mp4) if the player does not render.

</details>

---

## Team Members

- Rahul Soni
- Rakshit Verma
- Ankit Kushwaha
- Rahul Chhajed

---

## Quick Results

| Algorithm | Map | Success Rate | Steps / Episodes |
|-----------|-----|-------------|-----------------|
| **DQN** | Hard (15 obstacles) | **95.11%** | 700 episodes |
| TD3 active-SLAM | Hard | Converged | 350k steps |
| PPO stepwise | Hard | Checkpointed | 200k steps |
| Champion (best-of) | Hard | Best selected | Multi-seed |

Full metrics and training curves: [Results/REPORT.md](Results/REPORT.md)

---

## Project Layout

```
AURA_FARMING/
├── project/drl_robot/
│   ├── nav_env.py                   # Gymnasium environment (core)
│   ├── train_dqn.py                 # DQN training
│   ├── train_td3.py                 # TD3 training (+ active-SLAM)
│   ├── train_champion.py            # Multi-algo champion selector
│   ├── run_dqn_demo.py              # DQN inference / replay
│   ├── run_td3_demo.py              # TD3 inference
│   ├── run_deterministic_demo.py    # Fixed motion (no RL)
│   ├── ga_path_planner.py           # Genetic algorithm baseline
│   ├── world/
│   │   ├── nav_world.sdf            # Normal: 5 obstacles
│   │   └── nav_world_hard.sdf       # Hard: 15 obstacles
│   ├── models/                      # 35 trained model files (~95 MB)
│   └── logs/                        # TensorBoard logs (9 PPO + 17 TD3 runs)
├── scripts/                         # Ready-to-run bash scripts
├── Results/                         # Metrics, screenshots, report
│   └── REPORT.md                    # Full technical report
├── requirements.txt
├── README_WSL_SETUP.md
└── demo.mp4
```

---

## Environment

### Observation Space (16-D)

| Index | Feature | Description |
|-------|---------|-------------|
| 0–1 | `dx`, `dy` | Normalized delta to goal |
| 2 | `dist` | Euclidean distance to goal (norm.) |
| 3 | `yaw_err` | Heading error to goal |
| 4–15 | LiDAR | 12 rays, 30° apart, 120° front FOV |

### Action Space

- **TD3 / PPO / SAC**: Continuous — `[linear_vel, angular_vel]`
- **DQN**: Discrete — 9 fixed velocity pairs (forward, turns, reverses)

### Reward Shaping

```
Base:
  +100   goal reached (dist < 0.4 m)
  −80    collision or out-of-bounds
  +5×Δd  approach bonus per step
  −0.01  time penalty

Active-SLAM addons (TD3 mode):
  +0.03  new grid cell explored
  −0.25  front obstacle < 0.45 m
  +0.02  safe forward motion
  −0.02  stagnation penalty
  −0.20  360° global clearance < 0.75 m
```

### Maps

| Map | Obstacles | Arena | Use |
|-----|-----------|-------|-----|
| `nav_world.sdf` | 5 static cylinders | 15×15 m | Curriculum phase 1 |
| `nav_world_hard.sdf` | 15 static cylinders | 15×15 m | Final training & eval |

---

## Setup

### Requirements

- Windows 11 + WSL2 + WSLg
- ROS 2 Jazzy + Gazebo Harmonic installed in WSL Ubuntu 22.04
- Python 3.10+

For the full WSL/Gazebo setup walkthrough: [README_WSL_SETUP.md](README_WSL_SETUP.md)

### Install Python dependencies

```bash
python3 -m pip install -U pip
python3 -m pip install -r requirements.txt
```

---

## Quick Start

### 1. Start Gazebo (optional for visual demos)

```bash
bash scripts/start_gazebo_direct.sh project/drl_robot/world/nav_world_hard.sdf
```

### 2. Run the DQN demo (pre-trained model)

```bash
python3 project/drl_robot/run_dqn_demo.py \
  --model project/drl_robot/models/dqn_nav_robot.pt \
  --episodes 10 \
  --difficulty hard \
  --device cpu
```

### 3. Run the TD3 demo (with active-SLAM model)

```bash
python3 project/drl_robot/run_td3_demo.py \
  --model project/drl_robot/models/td3_nav_active_slam \
  --episodes 5 \
  --difficulty hard
```

---

## Training

### DQN (700 episodes, curriculum normal → hard)

```bash
bash scripts/train_dqn_goal.sh
```

### TD3 — baseline (250k steps)

```bash
bash scripts/train_td3_goal.sh
```

### TD3 — active-SLAM (350k steps, 8 parallel envs)

```bash
bash scripts/train_td3_active_slam.sh
```

### TD3 — curriculum (normal → hard difficulty)

```bash
bash scripts/train_td3_active_slam_curriculum.sh
```

### Multi-algorithm champion (PPO + TD3 + SAC, best-of selection)

```bash
bash scripts/train_champion.sh
```

Outputs:
- `project/drl_robot/models/nav_champion.zip`
- `project/drl_robot/models/nav_champion_meta.json`

### Resume from checkpoint

```bash
bash scripts/resume_td3_active_slam_tuned.sh
```

### Fine-tune on hard map

```bash
bash scripts/train_td3_hard_ft.sh
```

---

## Other Demos

### Deterministic motion test (no RL, square/figure-8)

```bash
python3 project/drl_robot/run_deterministic_demo.py --profile square
```

### Cartographer + TD3 hybrid safety demo

```bash
bash scripts/run_cartographer_td3_hybrid.sh
```

### Genetic algorithm path replay

```bash
bash scripts/run_ga_path_replay.sh
```

---

## Monitoring

```bash
tensorboard --logdir project/drl_robot/logs --port 6006 --host 0.0.0.0
```

Open `http://localhost:6006` in your browser.

Training logs: 9 PPO runs + 17 TD3 runs with full reward, loss, and success-rate curves.

---

## Models

35 trained model files (~95 MB total) in `project/drl_robot/models/`:

| Model | Algorithm | Notes |
|-------|-----------|-------|
| `dqn_nav_robot.pt` | DQN | Final — 95.11% success |
| `td3_nav_active_slam.zip` | TD3 | Best TD3 with exploration |
| `td3_nav_active_slam_distance_curr.zip` | TD3 | Distance-curriculum variant |
| `td3_nav_checkpoint_*.zip` | TD3 | 100k / 150k / 200k / 250k steps |
| `ppo_nav_robot.zip` | PPO | Final PPO model |
| `ppo_nav_checkpoint_*.zip` | PPO | 50k / 100k / 150k / 200k steps |
| `best_model.zip` | Champion | Best across all algorithms |

---

## Results

Full technical report with training curves, metric tables, and analysis:

**[Results/REPORT.md](Results/REPORT.md)**

Screenshots of successful navigation runs are in `Results/` (13 images from 2026-04-04 sessions).

---

## Notes

- Run Gazebo before launching demo scripts that sync robot pose.
- Some scripts auto-detect `/home/rahul/miniconda3/bin/python` — override `PYTHON` if your path differs.
- For WSL/Gazebo troubleshooting: [README_WSL_SETUP.md](README_WSL_SETUP.md)
- Headless training (no Gazebo GUI) is recommended for speed; GUI sync is demo-only.
