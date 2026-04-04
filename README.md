# AURA_FARMING

# ROS2 DQN Navigation

Autonomous mobile robot navigation using Deep Reinforcement Learning (Double DQN and PPO) with ROS2 Humble and Gazebo.

The robot learns to navigate from a start position to a goal while avoiding obstacles, using only a 24-ray LiDAR, distance-to-goal, and angle-to-goal as its inputs.

---

## Table of Contents

- [Overview](#overview)
- [Algorithms](#algorithms)
- [Environments](#environments)
- [Repository Structure](#repository-structure)
- [Prerequisites](#prerequisites)
- [Installation](#installation)
- [Usage](#usage)
  - [Training](#training)
  - [Evaluation](#evaluation)
  - [Standalone CUDA Training (no Gazebo)](#standalone-cuda-training-no-gazebo)
  - [TensorBoard](#tensorboard)
- [Configuration](#configuration)
- [Robot Description](#robot-description)
- [Results](#results)
- [Checkpoints](#checkpoints)

---

## Overview

| Property | Value |
|---|---|
| ROS2 distro | Humble |
| Simulator | Gazebo (Classic) |
| Robot | TurtleBot-3 Burger-like (custom URDF) |
| Sensor | 24-ray 2-D LiDAR (0.12 – 3.5 m) |
| State space | 26-D (24 LiDAR + distance-to-goal + angle-to-goal) |
| Action space | 5 discrete (DQN) or 2-D continuous (PPO) |
| Framework | PyTorch |
| Logging | TensorBoard |

---

## Algorithms

### Double DQN (Standard)
- 3-layer MLP: **26 → 256 → 256 → 5**
- Double DQN Bellman update (decoupled selection/evaluation)
- Experience replay buffer (50 000 transitions)
- ε-greedy exploration: 1.0 → 0.05 over ~600 episodes
- Hard target-network update every 200 learning steps
- Loss: Smooth L1 (Huber), gradient clip norm = 1.0

### Fast DQN (Maze)
- Smaller network: **26 → 128 → 128 → 5**
- Higher learning rate (3 × 10⁻³), faster ε-decay (×0.992/ep)
- 800-step warmup phase before learning begins
- Target update every 80 steps
- Converges in ~300 episodes vs ~2 000 for standard DQN

### PPO (Football Pitch)
- Shared backbone + actor/critic heads: **26 → 256 → 256 → [μ(2), V(1)]**
- Continuous Gaussian policy N(μ(s), σ)
- GAE (λ = 0.95), PPO clip ratio = 0.2
- 10 update epochs per 2 048-step rollout
- Entropy bonus (coeff 0.01) maintains exploration

---

## Environments

### Open Arena (`maze_world.world`)
8 × 8 m flat arena. Used with standard DQN.

| Event | Reward |
|---|---|
| Goal reached (dist < 0.30 m) | +200 |
| Collision (LiDAR < 0.20 m) | −150 |
| Timeout (500 steps) | −10 |
| Each step (progress bonus) | Δdist × 10 − 0.5 |

### Maze (`maze_nav.world`)
12 × 12 m arena with S-shaped internal walls. Used with Fast DQN.

- Goal at (5.0, 5.0); spawns clustered at (−5, −5)
- Alignment bonus: rewards the agent for facing the goal
- Max 250 steps per episode

### Football Pitch (`park_world.world`)
20 × 12 m pitch. The agent must drive into the goal mouth (2.4 m wide). Used with PPO.

- Continuous action space: linear ∈ [0, 0.26] m/s, angular ∈ [±1.82] rad/s
- Goal reward: +300; collision: −120
- Approach bonus (+15) once robot crosses half-way line

### 2-D Simulation (`train_dqn_cuda.py`)
Lightweight Python environment — no Gazebo required.

- 8 × 8 m arena, 12 random circular obstacles per episode
- Differential-drive kinematics + ray-cast LiDAR
- Produces checkpoints compatible with Gazebo eval nodes

---

## Repository Structure

```
ros2_dqn_ws/
├── src/dqn_nav_pkg/
│   ├── dqn_nav_pkg/
│   │   ├── dqn_agent.py          # Standard Double-DQN
│   │   ├── fast_dqn_agent.py     # Optimised Fast DQN
│   │   ├── ppo_agent.py          # PPO actor-critic
│   │   ├── gazebo_env.py         # Gazebo open-arena environment
│   │   ├── maze_env.py           # Gazebo maze environment
│   │   ├── ppo_env.py            # Gazebo football-pitch environment
│   │   ├── train_node.py         # DQN training ROS2 node
│   │   ├── eval_node.py          # DQN evaluation node
│   │   ├── maze_train_node.py    # Fast DQN maze training node
│   │   ├── maze_eval_node.py     # Maze evaluation node
│   │   ├── ppo_train_node.py     # PPO training node
│   │   └── ppo_eval_node.py      # PPO evaluation node
│   ├── launch/
│   │   ├── dqn_train.launch.py
│   │   ├── dqn_eval.launch.py
│   │   ├── maze_train.launch.py
│   │   ├── maze_eval.launch.py
│   │   ├── ppo_train.launch.py
│   │   └── ppo_eval.launch.py
│   ├── config/
│   │   └── dqn_params.yaml       # Hyperparameters (edit here, not in code)
│   ├── worlds/
│   │   ├── maze_world.world
│   │   ├── maze_nav.world
│   │   └── park_world.world
│   └── urdf/
│       └── dqn_robot.urdf.xacro
├── checkpoints/
│   ├── dqn_nav.pt                # Latest DQN checkpoint
│   ├── dqn_nav_best.pt           # Best DQN checkpoint (used by eval)
│   ├── ppo_nav_best.pt           # Best PPO checkpoint
│   └── maze/                     # Fast DQN maze checkpoints
├── tb_logs/                      # TensorBoard event files
│   └── cuda_train/
└── train_dqn_cuda.py             # Standalone CUDA training (no Gazebo)
```

---

## Prerequisites

- Ubuntu 22.04
- ROS2 Humble ([installation guide](https://docs.ros.org/en/humble/Installation.html))
- Gazebo Classic 11
- Python 3.10+
- PyTorch ≥ 1.13 (CPU or CUDA)

```bash
pip3 install torch torchvision tensorboard
```

---

## Installation

```bash
# Clone / copy the workspace
cd ~/ros2_dqn_ws

# Install ROS2 dependencies
rosdep install --from-paths src --ignore-src -r -y

# Build
colcon build

# Source
source install/setup.bash
```

---

## Usage

### Training

**Standard DQN — open arena:**
```bash
ros2 launch dqn_nav_pkg dqn_train.launch.py
```

**Fast DQN — maze (headless, 4× physics speed):**
```bash
ros2 launch dqn_nav_pkg maze_train.launch.py
```

**PPO — football pitch:**
```bash
ros2 launch dqn_nav_pkg ppo_train.launch.py
```

### Evaluation

**DQN (loads `checkpoints/dqn_nav_best.pt` by default):**
```bash
ros2 launch dqn_nav_pkg dqn_eval.launch.py
```

Override the checkpoint path:
```bash
export DQN_CHECKPOINT=~/ros2_dqn_ws/checkpoints/dqn_nav.pt
ros2 launch dqn_nav_pkg dqn_eval.launch.py
```

**PPO:**
```bash
ros2 launch dqn_nav_pkg ppo_eval.launch.py
```

**Maze:**
```bash
ros2 launch dqn_nav_pkg maze_eval.launch.py
```

### Standalone CUDA Training (no Gazebo)

Trains a DQN agent in a lightweight 2-D Python simulation. Produces checkpoints that are directly loadable by the Gazebo evaluation nodes.

```bash
python3 train_dqn_cuda.py
```

- 3 000 episodes, ~1.1 hours on CPU (faster with GPU)
- Saves `checkpoints/dqn_nav_best.pt` when eval success rate improves
- Logs to `tb_logs/cuda_train/`

### TensorBoard

```bash
tensorboard --logdir=~/ros2_dqn_ws/tb_logs/
```

Then open `http://localhost:6006` in a browser.

---

## Configuration

All hyperparameters are in `config/dqn_params.yaml`. Edit this file to tune without touching source code.

```yaml
dqn:
  gamma: 0.99           # discount factor
  lr: 0.001             # learning rate (Adam)
  batch_size: 64
  memory_size: 50000
  target_update: 200    # hard update frequency (steps)
  eps_start: 1.0
  eps_end: 0.05
  eps_decay: 0.995      # per-episode multiplier

environment:
  lidar_rays: 24
  lidar_max_range: 3.5
  collision_dist: 0.20  # metres
  goal_dist_thr: 0.30   # metres
  max_steps: 500
  linear_speed: 0.20    # m/s

training:
  max_episodes: 2000
  save_interval: 50
  log_interval: 10
```

---

## Robot Description

Defined in `urdf/dqn_robot.urdf.xacro`. Closely resembles a TurtleBot-3 Burger.

| Component | Specification |
|---|---|
| Drive | Differential drive |
| Wheel radius | 0.033 m |
| Wheel separation | 0.160 m |
| Base radius | 0.18 m |
| LiDAR rays | 24 (360°, every 15°) |
| LiDAR range | 0.12 – 3.5 m |
| LiDAR rate | 10 Hz |
| Odometry rate | 30 Hz |
| ROS control topic | `/cmd_vel` (Twist) |
| ROS sensor topic | `/scan` (LaserScan) |
| ROS odom topic | `/odom` (Odometry) |

---

## Results

Training results (TensorBoard screenshots and exported JSON data) are in `~/Results/`.

Key metrics from the documented CUDA training run (3 000 episodes):

| Metric | Value |
|---|---|
| Training duration | ~1.1 hours |
| ε at end of training | 0.05 (floor reached at ~ep 600) |
| Peak eval success rate | 80% |
| Final eval success rate | 60% |
| Avg eval success rate | ~58% across 30 checkpoints |
| Training loss (Huber) | Stable at ~0.60 – 0.70 |

---

## Checkpoints

| File | Size | Description |
|---|---|---|
| `checkpoints/dqn_nav.pt` | 1.2 MB | Latest DQN checkpoint |
| `checkpoints/dqn_nav_best.pt` | 1.2 MB | Best DQN checkpoint (highest eval success) |
| `checkpoints/ppo_nav_best.pt` | 873 KB | Best PPO checkpoint |
| `checkpoints/maze/` | ~0.5 MB | Fast DQN maze checkpoints |

Load a checkpoint manually:
```python
import torch
from dqn_nav_pkg.dqn_agent import DQNNet

net = DQNNet(state_dim=26, action_dim=5)
net.load_state_dict(torch.load("checkpoints/dqn_nav_best.pt"))
net.eval()
```
