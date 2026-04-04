#!/bin/bash
set -euo pipefail
WORLD="${1:-project/drl_robot/world/nav_world.sdf}"

# ROS setup scripts may reference unset vars; disable nounset while sourcing.
if [ -f /opt/ros/jazzy/setup.bash ]; then
	set +u
	source /opt/ros/jazzy/setup.bash 2>/dev/null || true
	set -u
fi
export GZ_VERSION=harmonic

# WSL GUI defaults: use X11 backend and existing DISPLAY if available.
export QT_QPA_PLATFORM="${QT_QPA_PLATFORM:-xcb}"
export DISPLAY="${DISPLAY:-:0}"

echo "[start_gazebo_direct] DISPLAY=${DISPLAY} QT_QPA_PLATFORM=${QT_QPA_PLATFORM}"
echo "[start_gazebo_direct] Launching: gz sim ${WORLD}"
if ! command -v gz >/dev/null 2>&1; then
	echo "[start_gazebo_direct] ERROR: gz not found in PATH" >&2
	exit 127
fi
gz sim "${WORLD}"
