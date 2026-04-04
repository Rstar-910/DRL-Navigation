    #!/bin/bash
# start_gazebo_novnc.sh — Launch noVNC showing ONLY Gazebo (no desktop)
# Usage:  bash start_gazebo_novnc.sh [world.sdf] [novnc_port]
# Share:  http://<server-ip>:<port>/vnc.html?autoconnect=true&resize=scale

WORLD="${1:-shapes.sdf}"
NOVNC_PORT="${2:-6080}"
DISPLAY_NUM=1
DISP=":${DISPLAY_NUM}"
# Lower default resolution reduces pixel bandwidth and x11vnc CPU load.
RESOLUTION="${NOVNC_RESOLUTION:-1366x768x24}"
VNC_PORT=5900
LOG_DIR="${HOME}/.novnc_logs"

# Tunables for slow links (override via env vars if needed)
NOVNC_QUALITY="${NOVNC_QUALITY:-}"
NOVNC_COMPRESSION="${NOVNC_COMPRESSION:-}"
NOVNC_PROFILE="${NOVNC_PROFILE:-balanced}"
X11VNC_NCACHE="${X11VNC_NCACHE:-10}"
X11VNC_WAIT="${X11VNC_WAIT:-8}"
X11VNC_DEFER="${X11VNC_DEFER:-8}"
# Rendering mode: 0 = GPU-first, 1 = force software rendering
FORCE_SOFTWARE_RENDER="${FORCE_SOFTWARE_RENDER:-0}"

# Profile presets for easier FPS tuning.
if [ "${NOVNC_PROFILE}" = "high-fps" ]; then
    RESOLUTION="${NOVNC_RESOLUTION:-1024x576x24}"
    NOVNC_QUALITY="${NOVNC_QUALITY:-3}"
    NOVNC_COMPRESSION="${NOVNC_COMPRESSION:-2}"
    X11VNC_NCACHE="${X11VNC_NCACHE:-6}"
    X11VNC_WAIT="${X11VNC_WAIT:-4}"
    X11VNC_DEFER="${X11VNC_DEFER:-4}"
fi

if [ "${NOVNC_PROFILE}" = "ultra-fps" ]; then
    RESOLUTION="${NOVNC_RESOLUTION:-480x270x24}"
    NOVNC_QUALITY="${NOVNC_QUALITY:-0}"
    NOVNC_COMPRESSION="${NOVNC_COMPRESSION:-0}"
    X11VNC_NCACHE="${X11VNC_NCACHE:-0}"
    X11VNC_WAIT="${X11VNC_WAIT:-1}"
    X11VNC_DEFER="${X11VNC_DEFER:-1}"
fi

# Default balanced profile values.
NOVNC_QUALITY="${NOVNC_QUALITY:-5}"
NOVNC_COMPRESSION="${NOVNC_COMPRESSION:-7}"

mkdir -p "${LOG_DIR}"

echo "==> Killing any existing sessions..."
pkill -f "Xvfb ${DISP}"   2>/dev/null || true
pkill -f x11vnc            2>/dev/null || true
pkill -f websockify        2>/dev/null || true
pkill -f "gz sim"          2>/dev/null || true
pkill -f "ruby.*gz"        2>/dev/null || true
sleep 2

echo "==> Starting Xvfb virtual display ${DISP} @ ${RESOLUTION}..."
Xvfb "${DISP}" -screen 0 "${RESOLUTION}" -ac +extension GLX +render -noreset \
    &> "${LOG_DIR}/xvfb.log" &
XVFB_PID=$!
sleep 3

# Verify Xvfb started
if ! kill -0 "${XVFB_PID}" 2>/dev/null; then
    echo "ERROR: Xvfb failed to start. Check ${LOG_DIR}/xvfb.log"
    cat "${LOG_DIR}/xvfb.log"
    exit 1
fi
echo "  Xvfb running (PID ${XVFB_PID})"

# Set a clean black background
DISPLAY="${DISP}" xsetroot -solid black 2>/dev/null || true

echo "==> Launching Gazebo: gz sim ${WORLD}"
source /opt/ros/jazzy/setup.bash 2>/dev/null || true

if [ "${FORCE_SOFTWARE_RENDER}" = "1" ]; then
    # Fallback mode for hosts without usable GPU device permissions.
    DISPLAY="${DISP}" \
        QT_QPA_PLATFORM=xcb \
        LIBGL_ALWAYS_SOFTWARE=1 \
        MESA_GL_VERSION_OVERRIDE=3.3 \
        GZ_VERSION=harmonic \
        gz sim "${WORLD}" \
        &> "${LOG_DIR}/gazebo.log" &
else
    # GPU-first mode for lower GUI CPU usage and smoother noVNC streaming.
    DISPLAY="${DISP}" \
        QT_QPA_PLATFORM=xcb \
        QT_XCB_GL_INTEGRATION=xcb_egl \
        __GLX_VENDOR_LIBRARY_NAME=nvidia \
        __NV_PRIME_RENDER_OFFLOAD=1 \
        __VK_LAYER_NV_optimus=NVIDIA_only \
        GZ_VERSION=harmonic \
        gz sim "${WORLD}" \
        &> "${LOG_DIR}/gazebo.log" &
fi
GZ_PID=$!
echo "  Gazebo launched (PID ${GZ_PID})"

echo "==> Waiting for Gazebo to open its window (up to 30s)..."
FOUND=0
for i in $(seq 1 30); do
    sleep 1
    WIN=$(DISPLAY="${DISP}" xdotool search --name "Gazebo" 2>/dev/null || true)
    if [ -n "${WIN}" ]; then
        echo "  Gazebo window detected (attempt ${i})"
        # Maximize the Gazebo window so it fills the whole display
        DISPLAY="${DISP}" xdotool search --name "Gazebo" windowsize --usehints 100% 100% 2>/dev/null || true
        FOUND=1
        break
    fi
done

if [ "${FOUND}" -eq 0 ]; then
    echo "  WARNING: Gazebo window not detected after 30s (may still be loading)"
    echo "  Last gazebo log:"
    tail -10 "${LOG_DIR}/gazebo.log" || true
fi

X11VNC_NCACHE_CR=""
if [ "${X11VNC_NCACHE}" -gt 0 ]; then
    X11VNC_NCACHE_CR="-ncache_cr"
fi

echo "==> Starting x11vnc (VNC on localhost:${VNC_PORT})..."
x11vnc -display "${DISP}" \
       -localhost \
       -rfbport "${VNC_PORT}" \
       -nopw \
       -forever \
       -shared \
    -ncache "${X11VNC_NCACHE}" \
     ${X11VNC_NCACHE_CR} \
    -wait "${X11VNC_WAIT}" \
    -defer "${X11VNC_DEFER}" \
    -xkb \
    -noxdamage \
       -bg \
       -o "${LOG_DIR}/x11vnc.log" 2>&1
XVNC_STATUS=$?
if [ "${XVNC_STATUS}" -ne 0 ]; then
    echo "ERROR: x11vnc failed (exit ${XVNC_STATUS}). Check ${LOG_DIR}/x11vnc.log"
    tail -20 "${LOG_DIR}/x11vnc.log" || true
    exit 1
fi
echo "  x11vnc running on port ${VNC_PORT}"

echo "==> Starting noVNC websocket proxy on port ${NOVNC_PORT}..."
websockify --web=/usr/share/novnc/ \
           --log-file="${LOG_DIR}/websockify.log" \
           --daemon \
           "${NOVNC_PORT}" \
           "localhost:${VNC_PORT}"

SERVER_IP=$(hostname -I | awk '{print $1}')
SHARE_URL="http://${SERVER_IP}:${NOVNC_PORT}/vnc.html?autoconnect=true&resize=scale&quality=${NOVNC_QUALITY}&compression=${NOVNC_COMPRESSION}"
LITE_URL="http://${SERVER_IP}:${NOVNC_PORT}/vnc_lite.html?autoconnect=true&resize=scale&quality=${NOVNC_QUALITY}&compression=${NOVNC_COMPRESSION}"

echo ""
echo "=============================================="
echo "  ✅  Gazebo is LIVE in the browser!"
echo "=============================================="
echo "  🌐 Full UI URL:"
echo "     ${SHARE_URL}"
echo ""
echo "  🌐 Lite URL (lower bandwidth):"
echo "     ${LITE_URL}"
echo ""
echo "  World:      ${WORLD}"
echo "  Profile:    ${NOVNC_PROFILE}"
echo "  Resolution: ${RESOLUTION}"
echo "  Gazebo PID: ${GZ_PID}"
echo "  Xvfb PID:   ${XVFB_PID}"
echo "  Logs:       ${LOG_DIR}/"
echo "  Stop:       bash $(dirname "$0")/stop_desktop.sh"
echo "=============================================="
