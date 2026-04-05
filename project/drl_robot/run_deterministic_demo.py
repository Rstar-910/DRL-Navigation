"""
run_deterministic_demo.py

Deterministic motion test for Gazebo smoothing.
No RL model is used. The script sends a fixed command sequence to /cmd_vel.

Usage:
  python3 project/drl_robot/run_deterministic_demo.py --profile square
  python3 project/drl_robot/run_deterministic_demo.py --profile figure8
"""

import argparse
import math
import subprocess
import time


WORLD_NAME = "nav_world"


def _kill_other_controllers() -> None:
    """Ensure only deterministic controller drives /cmd_vel."""
    for pattern in ["run_td3_demo.py", "run_dqn_demo.py"]:
        try:
            subprocess.run(["pkill", "-f", pattern], timeout=1, capture_output=True)
        except Exception:
            pass


def _set_robot_pose(x: float, y: float, yaw: float) -> None:
    """Set robot pose once at the beginning of the test."""
    qz = math.sin(yaw / 2.0)
    qw = math.cos(yaw / 2.0)
    cmd = [
        "gz", "service", "-s", "/world/nav_world/set_pose",
        "--reqtype", "gz.msgs.Pose",
        "--reptype", "gz.msgs.Boolean",
        "--timeout", "500",
        "--req",
        (
            f'name: "diff_drive_robot" '
            f'position {{ x: {x} y: {y} z: 0.1 }} '
            f'orientation {{ z: {qz} w: {qw} }}'
        ),
    ]
    subprocess.run(cmd, timeout=2, capture_output=True)


def _publish_cmd_vel(linear: float, angular: float) -> None:
    msg = f'linear: {{ x: {linear} }} angular: {{ z: {angular} }}'
    subprocess.run(
        ["gz", "topic", "-t", "/cmd_vel", "-m", "gz.msgs.Twist", "-p", msg],
        timeout=1,
        capture_output=True,
    )


def _set_world_paused(paused: bool) -> None:
    """Pause or unpause simulation world."""
    cmd = [
        "gz", "service", "-s", f"/world/{WORLD_NAME}/control",
        "--reqtype", "gz.msgs.WorldControl",
        "--reptype", "gz.msgs.Boolean",
        "--timeout", "1000",
        "--req", f"pause: {'true' if paused else 'false'}",
    ]
    subprocess.run(cmd, timeout=2, capture_output=True)


def _run_segment(linear: float, angular: float, duration_s: float, hz: float) -> None:
    dt = 1.0 / hz
    steps = max(1, int(duration_s * hz))
    for _ in range(steps):
        _publish_cmd_vel(linear, angular)
        time.sleep(dt)


def run_square(hz: float) -> None:
    """Move in a square path with deterministic timing."""
    # Four sides: forward, then 90-degree turn.
    # With ang=0.6 rad/s, turn duration ~= (pi/2)/0.6.
    turn_t = (math.pi / 2.0) / 0.6
    for i in range(4):
        print(f"[det-demo] side {i+1}/4 forward")
        _run_segment(linear=0.35, angular=0.0, duration_s=3.2, hz=hz)
        print(f"[det-demo] side {i+1}/4 turn")
        _run_segment(linear=0.0, angular=0.6, duration_s=turn_t, hz=hz)


def run_figure8(hz: float) -> None:
    """Move in a figure-8 using opposite angular signs."""
    print("[det-demo] loop 1")
    _run_segment(linear=0.30, angular=0.45, duration_s=11.0, hz=hz)
    print("[det-demo] loop 2")
    _run_segment(linear=0.30, angular=-0.45, duration_s=11.0, hz=hz)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--profile", choices=["square", "figure8"], default="square")
    p.add_argument("--hz", type=float, default=20.0, help="Command publish rate in Hz")
    p.add_argument("--start-x", type=float, default=-4.5)
    p.add_argument("--start-y", type=float, default=-4.5)
    p.add_argument("--start-yaw", type=float, default=0.0)
    args = p.parse_args()

    _kill_other_controllers()
    print("[det-demo] setting initial pose once")
    _set_world_paused(False)
    _set_robot_pose(args.start_x, args.start_y, args.start_yaw)
    time.sleep(0.3)

    print(f"[det-demo] running profile={args.profile} hz={args.hz}")
    if args.profile == "square":
        run_square(args.hz)
    else:
        run_figure8(args.hz)

    _publish_cmd_vel(0.0, 0.0)
    print("[det-demo] finished")


if __name__ == "__main__":
    main()
