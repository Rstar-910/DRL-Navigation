# AURA_FARMING

# Local Setup on Windows (WSL) - Current Approach

This repository is currently used with a direct Gazebo GUI flow on WSLg and a script-first RL workflow.

![WSL setup image](image.png)

Main paths in this bundle:

- Environment + simulation: `project/drl_robot/nav_env.py`, `project/drl_robot/world/nav_world.sdf`, `project/drl_robot/world/nav_world_hard.sdf`
- DQN train/run: `project/drl_robot/train_dqn.py`, `project/drl_robot/run_dqn_demo.py`
- TD3 train/run: `project/drl_robot/train_td3.py`, `project/drl_robot/run_td3_demo.py`
- Launch + training helpers: `scripts/start_gazebo_direct.sh`, `scripts/train_dqn_goal.sh`, `scripts/train_td3_goal.sh`
- Existing models/logs: `project/drl_robot/models/`, `project/drl_robot/logs/`

---

## 0) Prerequisites on Windows

1. Use **Windows 11 + WSL2 + WSLg** (recommended for direct Linux GUI windows).
2. Install latest NVIDIA/AMD/Intel graphics driver that supports WSL.
3. In PowerShell (Admin), verify WSL:

```powershell
wsl --status
wsl --update
```

If WSLg is active, GUI apps from WSL open directly on Windows.

---

## 1) Ubuntu packages in WSL

```bash
sudo apt update
sudo apt install -y \
  curl gnupg lsb-release ca-certificates \
  python3 python3-pip python3-venv \
  mesa-utils libgl1-mesa-dri libegl1-mesa \
  libxkbcommon-x11-0 libxcb-xinerama0
```

---

## 2) Install ROS 2 Jazzy

```bash
sudo curl -sSL https://raw.githubusercontent.com/ros/rosdistro/master/ros.key \
  -o /usr/share/keyrings/ros-archive-keyring.gpg

echo "deb [arch=$(dpkg --print-architecture) signed-by=/usr/share/keyrings/ros-archive-keyring.gpg] http://packages.ros.org/ros2/ubuntu $(. /etc/os-release && echo $UBUNTU_CODENAME) main" | \
  sudo tee /etc/apt/sources.list.d/ros2.list > /dev/null

sudo apt update
sudo apt install -y ros-jazzy-desktop
```

Persist ROS env:

```bash
echo 'source /opt/ros/jazzy/setup.bash' >> ~/.bashrc
source ~/.bashrc
```

---

## 3) Install Gazebo Harmonic

```bash
sudo curl -sSL https://packages.osrfoundation.org/gazebo.gpg \
  -o /usr/share/keyrings/pkgs-osrf-archive-keyring.gpg

echo "deb [signed-by=/usr/share/keyrings/pkgs-osrf-archive-keyring.gpg] http://packages.osrfoundation.org/gazebo/ubuntu-stable $(lsb_release -cs) main" | \
  sudo tee /etc/apt/sources.list.d/gazebo-stable.list > /dev/null

sudo apt update
sudo apt install -y gz-harmonic
```

Quick check:

```bash
gz sim --versions
```

---

## 4) Python dependencies

From this bundle root:

```bash
python3 -m pip install -U pip
python3 -m pip install -r requirements.txt
```

---

## 5) Configure Gazebo resource/model paths (important)

From bundle root, add paths once:

```bash
echo 'export GZ_SIM_RESOURCE_PATH=$GZ_SIM_RESOURCE_PATH:$PWD/project/drl_robot/world' >> ~/.bashrc
echo 'export GZ_SIM_RESOURCE_PATH=$GZ_SIM_RESOURCE_PATH:$PWD/project/drl_robot/models' >> ~/.bashrc
source ~/.bashrc
```

If you move this folder later, re-run the two export lines with the new absolute path.

---

## 6) Start Gazebo directly (GUI)

Use the provided direct launcher:

```bash
bash scripts/start_gazebo_direct.sh project/drl_robot/world/nav_world.sdf
```

You should see the Gazebo window directly in Windows (via WSLg).

---

## 7) Run DQN navigation (inference)

In a **new terminal** (same bundle folder), run policy mode with the bundled model:

```bash
python3 project/drl_robot/run_dqn_demo.py \
  --model project/drl_robot/models/dqn_nav_robot.pt \
  --episodes 20 \
  --step-delay 0.14 \
  --difficulty hard \
  --device cpu
```

Replay a solved trajectory from logs instead of running live policy:

```bash
python3 project/drl_robot/run_dqn_demo.py \
  --replay-solved \
  --replay-index 0 \
  --step-delay 0.12
```

---

## 8) Current training approach

### Option A: Use provided training scripts (recommended)

From the bundle root:

```bash
bash scripts/train_dqn_goal.sh
```

```bash
bash scripts/train_td3_goal.sh
```

These scripts use the currently tuned defaults (hard difficulty, goal-focused settings, CUDA device).

### Option B: Run Python training commands directly

```bash
python3 project/drl_robot/train_dqn.py --episodes 500 --difficulty hard --device cpu
```

```bash
python3 project/drl_robot/train_td3.py --steps 250000 --difficulty hard --device cpu
```

TensorBoard:

```bash
tensorboard --logdir project/drl_robot/logs --port 6006 --host 0.0.0.0
```

Open in browser:

`http://localhost:6006`

---

## 9) Troubleshooting

- Gazebo window does not open:
  - Run `echo $DISPLAY` (should not be empty on WSLg).
  - Run `glxinfo | grep OpenGL` to confirm graphics stack.
- `gz` not found:
  - Reopen terminal and run `source ~/.bashrc`.
- Robot not moving:
  - Ensure Gazebo is running first, then run `run_dqn_demo.py` or `run_td3_demo.py`.
- If direct GUI is unavailable (older Windows):
  - Use included noVNC scripts in `scripts/` as fallback.
