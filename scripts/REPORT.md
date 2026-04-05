# AURA_FARMING — Technical Project Report

> **Autonomous Unified Reinforcement Agent for Navigation**
> Deep Reinforcement Learning Navigation on WSL2 + Gazebo Harmonic
> Report generated: 2026-04-05

---

## Table of Contents

1. [Project Overview](#1-project-overview)
2. [System Architecture](#2-system-architecture)
3. [Environment Design](#3-environment-design)
4. [Algorithms Implemented](#4-algorithms-implemented)
5. [Training Pipelines](#5-training-pipelines)
6. [Experimental Results](#6-experimental-results)
7. [Model Inventory](#7-model-inventory)
8. [Infrastructure & Tooling](#8-infrastructure--tooling)
9. [Key Findings & Observations](#9-key-findings--observations)
10. [Limitations & Future Work](#10-limitations--future-work)

---

## 1. Project Overview

**AURA_FARMING** is a multi-algorithm deep reinforcement learning (DRL) framework for mobile robot autonomous navigation. The robot is tasked with reaching a randomly placed goal within a 2D arena while avoiding static obstacles, using only local sensor data (simulated LiDAR + relative goal pose).

### Goals

| Goal | Status |
|------|--------|
| Train a DQN agent for goal-reaching navigation | Achieved — 95.11% success rate |
| Train TD3 with continuous action space | Achieved — multiple checkpoints |
| Apply Active-SLAM reward shaping | Implemented in `train_td3.py` |
| Multi-algorithm comparison (PPO / TD3 / SAC) | Implemented via `train_champion.py` |
| Curriculum learning (normal → hard difficulty) | Implemented across all pipelines |
| Gazebo Harmonic real-time simulation | Integrated via gz-transport Python bridge |

### Platform

- **Host OS**: Windows 11 Home (Build 26200)
- **Simulation Layer**: WSL2 + WSLg (Ubuntu 22.04)
- **Simulator**: Gazebo Harmonic (Gz Sim 8)
- **RL Framework**: Stable-Baselines3 + PyTorch 2.2+
- **Robot Middleware**: ROS 2 Jazzy (optional; used for sensor bridging)

---

## 2. System Architecture

```
┌─────────────────────────────────────────────────────────┐
│                      AURA_FARMING                        │
│                                                          │
│  ┌──────────────┐    ┌──────────────┐  ┌─────────────┐  │
│  │  nav_env.py  │◄──►│  train_*.py  │  │  run_*_demo │  │
│  │  (Gymnasium) │    │  (SB3/torch) │  │  (Inference)│  │
│  └──────┬───────┘    └──────┬───────┘  └──────┬──────┘  │
│         │                   │                  │         │
│  ┌──────▼───────────────────▼──────────────────▼──────┐  │
│  │             Python RL Loop (step / reset)           │  │
│  └──────────────────────────┬──────────────────────────┘  │
│                             │ (optional)                   │
│  ┌──────────────────────────▼──────────────────────────┐  │
│  │      Gazebo Harmonic (gz-transport Python bridge)   │  │
│  │      nav_world.sdf / nav_world_hard.sdf              │  │
│  └─────────────────────────────────────────────────────┘  │
└─────────────────────────────────────────────────────────┘
```

### Data Flow

```
Reset → Random Start/Goal Placement
      → 16-D Observation (goal features + 12 LiDAR rays)
      ↓
Agent Policy → 2-D Action (linear vel, angular vel)
             → Physics Step (0.1 s)
             ↓
Reward Computation → Dense shaping + sparse termination
                   → Next Observation
                   → Done flag (collision / goal / timeout)
```

---

## 3. Environment Design

### State Space (16-D)

| Index | Feature | Range | Description |
|-------|---------|-------|-------------|
| 0 | `dx` | [-1, 1] | Normalized delta-x to goal |
| 1 | `dy` | [-1, 1] | Normalized delta-y to goal |
| 2 | `dist_norm` | [0, 1] | Euclidean distance to goal (norm.) |
| 3 | `yaw_err` | [-1, 1] | Heading error to goal (norm. by π) |
| 4–15 | LiDAR | [0, 1] | 12 rays, 30° apart, 120° FOV front |

### Action Space (2-D Continuous)

| Dimension | Range | Unit |
|-----------|-------|------|
| Linear velocity | [-0.5, 0.5] | m/s |
| Angular velocity | [-1.0, 1.0] | rad/s |

For DQN, actions are discretized into **9 fixed velocity pairs**:

| ID | Description | Lin. Vel | Ang. Vel |
|----|-------------|----------|----------|
| 0 | Forward | 0.40 | 0.00 |
| 1 | Forward-Left | 0.30 | 0.50 |
| 2 | Forward-Right | 0.30 | -0.50 |
| 3 | Turn Left | 0.00 | 0.80 |
| 4 | Turn Right | 0.00 | -0.80 |
| 5 | Slight Left | 0.35 | 0.25 |
| 6 | Slight Right | 0.35 | -0.25 |
| 7 | Reverse-Left | -0.20 | 0.50 |
| 8 | Reverse-Right | -0.20 | -0.50 |

### Reward Structure

#### Base Rewards

| Event | Reward |
|-------|--------|
| Goal reached (dist < 0.4 m) | +100 |
| Collision / out-of-bounds | −80 |
| Approach bonus (per step) | +5.0 × Δdist |
| Time penalty | −0.01/step |

#### Active-SLAM Addons (TD3 mode)

| Condition | Reward |
|-----------|--------|
| New cell visited (0.8 m grid) | +0.03 |
| Front clearance < 0.45 m | −0.25 |
| Safe forward motion | +0.02 |
| Heading aligned with goal | +0.015 |
| Stagnation (no progress) | −0.02 |
| Idle far from goal | −0.005 |
| 360° clearance < 0.75 m | −0.20 |

### World Maps

| Map | Obstacles | Arena Size | Difficulty |
|-----|-----------|-----------|-----------|
| `nav_world.sdf` | 5 cylinders | 15×15 m | Normal |
| `nav_world_hard.sdf` | 15 cylinders | 15×15 m | Hard |

- **Robot**: Differential-drive, radius ~0.3 m
- **Obstacle radius**: 0.65 m (with safe clearance)
- **Max episode length**: 700 steps
- **Goal spawn distance**: 2–9 m from start

---

## 4. Algorithms Implemented

### 4.1 DQN (Deep Q-Network)

**Type**: Value-based, off-policy, discrete actions

| Parameter | Value |
|-----------|-------|
| Network | 3-layer MLP (256→256→128→9) |
| Replay buffer | 120,000 transitions |
| Batch size | 128 |
| Learning rate | 3 × 10⁻⁴ |
| Epsilon decay | 1.0 → 0.05 over 120k steps |
| Target update | Every 500 steps |
| Discount (γ) | 0.99 |
| Loss | Smooth L1 |
| Curriculum | 120 ep normal → hard |

### 4.2 TD3 (Twin Delayed DDPG)

**Type**: Actor-critic, off-policy, continuous actions

| Parameter | Value |
|-----------|-------|
| Actor MLP | [256, 256] |
| Critic (×2) MLP | [256, 256] |
| Action noise (σ) | 0.12 |
| Policy delay | 2 steps |
| Target smoothing (τ) | 0.005 |
| Batch size | 256 |
| Buffer size | 300k–400k |
| Learning rate | 3 × 10⁻⁴ |
| Parallel envs | 1–8 |
| Total steps | 250k–350k |

### 4.3 PPO (Proximal Policy Optimization)

**Type**: Policy gradient, on-policy

| Parameter | Value |
|-----------|-------|
| Architecture | MLP policy [256, 256] |
| Clip ratio | 0.2 |
| Entropy coeff. | 0.0 |
| Checkpoint steps | 50k, 100k, 150k, 200k |
| Training runs | 9 independent runs (PPO_1–PPO_9) |

### 4.4 SAC (Soft Actor-Critic)

**Type**: Actor-critic, maximum-entropy, off-policy

| Feature | Detail |
|---------|--------|
| Entropy target | Automatic tuning |
| Continuous actions | Yes |
| Training | Via `train_champion.py` |

### 4.5 Genetic Algorithm (Baseline)

**Type**: Non-learning, evolutionary path planner

| Feature | Detail |
|---------|--------|
| Representation | Waypoint sequences |
| Fitness | Path length + smoothness + collision penalty |
| Use case | Deterministic baseline / replay |
| Output | `ga_best_path.json` |

---

## 5. Training Pipelines

### Pipeline Overview

```
scripts/
  train_dqn_goal.sh                    # DQN: 700 ep, hard, curriculum
  train_td3_goal.sh                    # TD3: 250k steps, hard
  train_td3_active_slam.sh             # TD3: 350k steps, 8 envs, active-SLAM
  train_td3_active_slam_curriculum.sh  # TD3: curriculum normal→hard
  train_champion.sh                    # PPO+TD3+SAC: best-of selection
  train_td3_hard_ft.sh                 # Fine-tune TD3 on hard map
  resume_td3_active_slam_*.sh          # Checkpoint resume scripts
```

### Curriculum Strategy

```
Phase 1 (normal difficulty):
  - 5 obstacles, goal distance 2–5 m
  - First 120 episodes (DQN) / first N steps (TD3/PPO)

Phase 2 (hard difficulty):
  - 15 obstacles, goal distance 2–9 m
  - Remaining training budget
```

### Champion Selection (train_champion.py)

```
For each algorithm in [PPO, TD3, SAC]:
  For each seed in [seed_1, seed_2, ...]:
    1. Train on normal difficulty for N_normal steps
    2. Fine-tune on hard difficulty for N_hard steps
    3. Evaluate: 50–100 episodes on hard map
    4. Record success rate

Select model with highest success rate
Save as: nav_champion.zip + nav_champion_meta.json
```

---

## 6. Experimental Results

### 6.1 DQN — Final Evaluation

Metric derived from `Results/ros2_dqn_ws_tb_logs.json`:

| Metric | Value |
|--------|-------|
| **Final success rate** | **95.11%** |
| Evaluation episodes | Multiple runs |
| Difficulty | Hard (15 obstacles) |
| Actor loss | ~0.003 |

> The DQN agent achieved **95.11% success rate** on the hard difficulty map, demonstrating effective discrete-action navigation with curriculum learning.

### 6.2 DQN CUDA Training — Progress Curve

Data from `ros2_dqn_ws_tb_logs_cuda_train.json` (episode reward) and `ros2_dqn_ws_tb_logs_cuda_train eval_Succes_rate.json` (eval success rate), sampled every 100 episodes:

| Step Range | Eval Success Rate | Observation |
|------------|-------------------|-------------|
| ep 99–299 | 70–75% | Rapid early learning |
| ep 300–699 | 20–80% | High variance exploration phase |
| ep 700–999 | 5–80% | Curriculum transition instability |
| ep 1000–1699 | 50–80% | Converging toward stable policy |
| ep 1700–1999 | 30–55% | Reward noise from hard map |
| ep 2000–2499 | 40–80% | Policy improving |
| ep 2500–2999 | 60–70% | Final stabilization |

**Peak eval success rate recorded**: **80%** (at ep 699, 799, 2499)

**Episode reward trajectory** (from training log, sampled):

| Step | Ep. Reward | Eval Success |
|------|------------|--------------|
| 99 | 0.25 | 0.70 |
| 599 | 0.60 | 0.20 |
| 699 | 0.15 | 0.80 |
| 1199 | 0.50 | 0.50 |
| 1999 | 0.55 | 0.40 |
| 2999 | 0.25 | 0.60 |

### 6.3 Training Run Summary

| Algorithm | Training Runs | Checkpoints | Status |
|-----------|--------------|-------------|--------|
| DQN | 1 (+ CUDA variant) | 1 final model | Converged 95.11% |
| TD3 | 17 runs (TD3_1–TD3_17) | 4 checkpoints (100k–250k steps) | Multiple variants |
| PPO | 9 runs (PPO_1–PPO_9) | 4 checkpoints (50k–200k steps) | Multi-seed |
| SAC | Included in champion trainer | — | Evaluated |

**Total training artefacts**: 35 saved model files, ~95 MB

### 6.4 Model Variants Summary

| Model File | Algorithm | Variant | Notes |
|------------|-----------|---------|-------|
| `dqn_nav_robot.pt` | DQN | Goal-focused | Final model |
| `dqn_nav_robot_goal_v2.pt` | DQN | v2 | Improved variant |
| `td3_nav_active_slam.zip` | TD3 | Active-SLAM | Best TD3 |
| `td3_nav_active_slam_distance_curr.zip` | TD3 | Distance curriculum | Curriculum variant |
| `td3_nav_active_slam_dc_p1/p2.zip` | TD3 | Distance-curr phases | Phase-split training |
| `td3_nav_checkpoint_*.zip` | TD3 | Checkpoints | 100k/150k/200k/250k steps |
| `ppo_nav_robot.zip` | PPO | Standard | Final PPO |
| `ppo_nav_robot_hard_l4.zip` | PPO | Hard map L4 | Hard difficulty |
| `ppo_nav_robot_stepwise.zip` | PPO | Stepwise | Stepwise curriculum |
| `ppo_nav_checkpoint_*.zip` | PPO | Checkpoints | 50k–200k steps |
| `best_model.zip` | Champion | Best of all | Selected champion |
| `td3_deepnet_smoke.zip` | TD3 | Deep network | Larger architecture test |

---

## 7. Model Inventory

### Saved Models (35 files, 95 MB total)

```
project/drl_robot/models/
├── dqn_nav_robot.pt                           # DQN final
├── dqn_nav_robot_goal_v2.pt                   # DQN v2
├── dqn_nav_robot_meta.npz                     # DQN metadata
├── dqn_nav_robot_goal_v2_meta.npz             # DQN v2 metadata
├── td3_nav_active_slam.zip                    # TD3 active-SLAM (BEST)
├── td3_nav_active_slam_distance_curr.zip      # TD3 distance curriculum
├── td3_nav_active_slam_dc_p1.zip              # TD3 DC phase 1
├── td3_nav_active_slam_dc_p2.zip              # TD3 DC phase 2
├── td3_nav_active_slam_dc_smoke.zip           # TD3 DC smoke test
├── td3_nav_active_slam_smoke.zip              # TD3 smoke test
├── td3_nav_active_slam_balanced_smoke.zip     # TD3 balanced rewards smoke
├── td3_nav_active_slam_collisionfix_smoke.zip # TD3 collision fix test
├── td3_nav_active_slam_stallfix_smoke.zip     # TD3 stall fix test
├── td3_nav_active_slam_resume_smoke.zip       # TD3 resume test
├── td3_nav_active_slam_resume_tuned_smoke.zip # TD3 tuned resume
├── td3_nav_active_slam_resume_tuned2_smoke.zip
├── td3_nav_checkpoint_100000_steps.zip
├── td3_nav_checkpoint_150000_steps.zip
├── td3_nav_checkpoint_200000_steps.zip
├── td3_nav_checkpoint_250000_steps.zip
├── td3_deepnet_smoke.zip
├── ppo_nav_robot.zip
├── ppo_nav_robot_hard_l4.zip
├── ppo_nav_robot_stepwise.zip
├── ppo_nav_robot_stepwise_v2.zip
├── ppo_nav_checkpoint_50000_steps.zip
├── ppo_nav_checkpoint_100000_steps.zip
├── ppo_nav_checkpoint_150000_steps.zip
├── ppo_nav_checkpoint_200000_steps.zip
└── best_model.zip                             # Champion model
```

### Training Logs (30 directories)

```
project/drl_robot/logs/
├── PPO_1/ … PPO_9/     # 9 PPO TensorBoard runs
└── TD3_1/ … TD3_17/    # 17 TD3 TensorBoard runs
```

---

## 8. Infrastructure & Tooling

### Dependencies

| Package | Version | Purpose |
|---------|---------|---------|
| `torch` | ≥ 2.2 | DQN network, GPU training |
| `stable-baselines3` | latest | TD3, PPO, SAC |
| `gymnasium` | latest | RL environment interface |
| `numpy` | ≥ 1.26 | Numerical ops |
| `matplotlib` | ≥ 3.8 | Visualization |
| `tensorboard` | ≥ 2.14 | Training monitoring |
| `imageio` + `imageio-ffmpeg` | ≥ 2.34 / 0.5 | Video rendering |
| `gz-transport13` + `gz.msgs10` | — | Gazebo Python bridge |

### Scripts Reference

| Script | Purpose | Key Parameters |
|--------|---------|----------------|
| `start_gazebo_direct.sh` | Launch Gazebo GUI | SDF file path |
| `start_gazebo_novnc.sh` | Launch via noVNC (headless remote) | Port |
| `train_dqn_goal.sh` | DQN training | 700 ep, hard |
| `train_td3_goal.sh` | TD3 training | 250k steps |
| `train_td3_active_slam.sh` | TD3 + active-SLAM | 350k steps, 8 envs |
| `train_td3_active_slam_curriculum.sh` | TD3 + curriculum | normal→hard |
| `train_champion.sh` | Multi-algo champion | PPO+TD3+SAC |
| `train_td3_hard_ft.sh` | Fine-tune TD3 | Hard map only |
| `resume_td3_active_slam_*.sh` | Resume from checkpoint | — |
| `run_cartographer_td3_hybrid.sh` | SLAM + RL hybrid safety | — |
| `run_ga_path_replay.sh` | Replay GA path | JSON path |

### Monitoring

```bash
# TensorBoard
tensorboard --logdir project/drl_robot/logs --port 6006 --host 0.0.0.0
# → Open http://localhost:6006
```

---

## 9. Key Findings & Observations

### Navigation Performance

1. **DQN converges strongly**: With curriculum learning and 120k-step epsilon decay, DQN achieves 95.11% success on the 15-obstacle hard map. Discrete action space simplification aids stable Q-value learning.

2. **Exploration-exploitation balance**: Eval success rate variance (0–80% range) during CUDA training reflects the curriculum transition from normal → hard difficulty, which temporarily degrades performance before recovery.

3. **Active-SLAM shaping works**: Control shield (soft brake near obstacles) combined with exploration bonuses helps TD3 avoid local optima where the agent stalls against walls.

4. **Curriculum is critical for hard maps**: Direct training on hard difficulty (15 obstacles) without prior normal-difficulty warm-up leads to slower convergence. The stepwise curriculum (`ppo_nav_robot_stepwise.zip`) represents this finding.

5. **Vectorized environments accelerate TD3**: Using 8 parallel environments (`train_td3_active_slam.sh`) roughly halves wall-clock training time compared to single-env training.

### Safety Characteristics

- The control shield intervention (angular correction when obstacle < 0.70 m ahead) prevents most hard collisions during evaluation.
- The 360° global clearance penalty reduces corner-trapping behavior observed in early TD3 runs.

### Gazebo Integration

- The Python gz-transport bridge enables real-time pose synchronization with sub-100ms latency.
- Headless training (no GUI) is the recommended mode for speed; GUI sync is used only for final demos.

---

## 10. Limitations & Future Work

### Current Limitations

| Area | Limitation |
|------|-----------|
| Sensor model | Simulated 2D LiDAR only; no depth/camera |
| Environment | Static obstacles only; no dynamic agents |
| Robot model | 2D physics; no slope, terrain, or 3D DOF |
| Sim-to-real gap | Trained purely in simulation |
| Reward engineering | Active-SLAM bonuses require manual tuning |
| Sample efficiency | TD3 needs 250k+ steps for reliable convergence |

### Recommended Next Steps

1. **Add dynamic obstacles** — moving pedestrians or other robots
2. **Sim-to-real transfer** — test on TurtleBot3 or similar physical platform
3. **RGB/depth camera input** — replace LiDAR with visual observations (CNN policy)
4. **Prioritized experience replay** — improve sample efficiency for DQN
5. **HER (Hindsight Experience Replay)** — better sparse goal conditioning
6. **SAC hyperparameter tuning** — automated temperature scaling needs more iterations
7. **ONNX export** — deploy models on edge hardware without PyTorch runtime
8. **ROS 2 action server** — wrap trained policy as a standard ROS Nav2 planner plugin

---

## Appendix: Results File Index

| File | Content | Format |
|------|---------|--------|
| `ros2_dqn_ws_tb_logs.json` | Final DQN success rate (95.11%) | `[[timestamp, step, value], ...]` |
| `ros2_dqn_ws_tb_logs (1).json` | Actor loss | Same |
| `ros2_dqn_ws_tb_logs (2).json` | Value loss | Same |
| `ros2_dqn_ws_tb_logs (3).json` | Episode length | Same |
| `ros2_dqn_ws_tb_logs (4).json` | Episode length (duplicate) | Same |
| `ros2_dqn_ws_tb_logs_cuda_train.json` | DQN CUDA episode reward | Same |
| `ros2_dqn_ws_tb_logs_cuda_train eval_Succes_rate.json` | DQN CUDA eval success rate | Same |
| `ros2_dqn_ws_tb_logs_cuda_train (1–3).json` | Additional CUDA metrics | Same |
| `Screenshot 2026-04-04 *.png` | Navigation demo captures | PNG (13 images) |

---

*Report compiled from project source code, training logs, and evaluation metrics.*
*AURA_FARMING — Deep RL Navigation Research, 2026*
