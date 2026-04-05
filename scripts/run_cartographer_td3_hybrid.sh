#!/usr/bin/env bash
set -euo pipefail

# Run Cartographer + TD3 hybrid demo in Gazebo.
# Requirements:
# - ROS 2 Jazzy sourced
# - cartographer_ros package installed and discoverable by `ros2 pkg list`
# - Gazebo world already running with /scan and /odom topics

cd "$(dirname "$0")/.."

PY=python3
if [[ -x /home/rahul/miniconda3/bin/python ]]; then
  PY=/home/rahul/miniconda3/bin/python
fi

# Auto-source ROS 2 for non-interactive shells (e.g., wsl -e bash -lc ...).
if [[ -f /opt/ros/jazzy/setup.bash ]]; then
  # shellcheck disable=SC1091
  # ROS setup scripts may reference unset vars; guard against set -u failures.
  set +u
  source /opt/ros/jazzy/setup.bash
  set -u
fi

if ! command -v ros2 >/dev/null 2>&1; then
  echo "[carto-rl] ros2 command not found after sourcing /opt/ros/jazzy/setup.bash."
  echo "[carto-rl] Install ROS 2 Jazzy or verify /opt/ros/jazzy/setup.bash exists."
  exit 1
fi

if ! ros2 pkg prefix cartographer_ros >/dev/null 2>&1; then
  echo "[carto-rl] cartographer_ros package not found in current ROS environment."
  echo "[carto-rl] Install/overlay cartographer_ros, then re-run."
  exit 1
fi

CARTO_PREFIX=$(ros2 pkg prefix cartographer_ros)
CFG_DIR="${CARTO_PREFIX}/share/cartographer_ros/configuration_files"
CFG_FILE="backpack_2d.lua"
if [[ ! -f "${CFG_DIR}/${CFG_FILE}" ]]; then
  # Fallback to a common 2D config if backpack_2d.lua is unavailable.
  CFG_FILE="revo_lds.lua"
fi

if [[ ! -f "${CFG_DIR}/${CFG_FILE}" ]]; then
  echo "[carto-rl] no usable Cartographer config found in ${CFG_DIR}."
  exit 1
fi

# Prefer the most collision-reduced active-SLAM model available.
MODEL_PATH="project/drl_robot/models/td3_nav_active_slam_distance_curr"
if [[ ! -f "${MODEL_PATH}.zip" ]]; then
  MODEL_PATH="project/drl_robot/models/td3_nav_active_slam_tuned"
fi
if [[ ! -f "${MODEL_PATH}.zip" ]]; then
  MODEL_PATH="project/drl_robot/models/td3_nav_active_slam"
fi

echo "[carto-rl] launching Cartographer node in background..."
ros2 run cartographer_ros cartographer_node \
  -configuration_directory "$CFG_DIR" \
  -configuration_basename "$CFG_FILE" \
  --ros-args -r /scan:=/scan -r /odom:=/odom \
  >/tmp/cartographer_node.log 2>&1 &
CARTO_PID=$!

echo "[carto-rl] cartographer config: ${CFG_DIR}/${CFG_FILE}"

cleanup() {
  if kill -0 "$CARTO_PID" >/dev/null 2>&1; then
    kill "$CARTO_PID" >/dev/null 2>&1 || true
  fi
}
trap cleanup EXIT INT TERM

sleep 2
echo "[carto-rl] running TD3 hybrid safety demo with model: ${MODEL_PATH}.zip"
"$PY" project/drl_robot/run_td3_demo.py \
  --model "$MODEL_PATH" \
  --episodes 5 \
  --difficulty hard \
  --step-delay 0.08 \
  --hybrid-safety \
  --safety-dist 1.20 \
  --stop-dist 0.55 \
  --turn-gain 2.20

echo "[carto-rl] finished. Cartographer log: /tmp/cartographer_node.log"
