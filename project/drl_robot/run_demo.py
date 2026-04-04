"""
run_demo.py — Run trained PPO agent in Gazebo (visible via noVNC).

Note:
    DQN workflow is available in:
        - train_dqn.py
        - run_dqn_demo.py

Usage:
    # 1. Start the Gazebo noVNC view first:
    #    bash start_gazebo_novnc.sh drl_robot/world/nav_world.sdf
    #
    # 2. Then run this script:
    #    python3 drl_robot/run_demo.py

The robot will navigate to randomly placed goals. Watch it live in the browser.
Press Ctrl+C to stop.
"""

import os
import sys
import time
import math
import subprocess
import argparse
import numpy as np

sys.path.insert(0, os.path.dirname(__file__))

from stable_baselines3 import PPO
from nav_env import NavEnv

MODEL_PATH = os.path.join(os.path.dirname(__file__), "models", "ppo_nav_robot_hard")


def _parse_start(s: str):
    vals = [float(x.strip()) for x in s.split(",")]
    if len(vals) != 3:
        raise ValueError("--fixed-start must be 'x,y,yaw'")
    return tuple(vals)


def _parse_goal(s: str):
    vals = [float(x.strip()) for x in s.split(",")]
    if len(vals) != 2:
        raise ValueError("--fixed-goal must be 'x,y'")
    return tuple(vals)


def _move_goal_marker(gx, gy):
    """Move the Gazebo goal_marker sphere to the new goal position."""
    try:
        cmd = [
            "gz", "service", "-s", "/world/nav_world/set_pose",
            "--reqtype", "gz.msgs.Pose",
            "--reptype", "gz.msgs.Boolean",
            "--timeout", "500",
            "--req",
            f'name: "goal_marker" position {{ x: {gx} y: {gy} z: 0.2 }}'
        ]
        subprocess.run(cmd, timeout=2, capture_output=True)
    except Exception:
        pass  # Non-fatal — visual only


def _set_robot_pose(rx, ry, ryaw):
    """Teleport the robot to a new start pose in Gazebo."""
    try:
        qz = math.sin(ryaw / 2)
        qw = math.cos(ryaw / 2)
        cmd = [
            "gz", "service", "-s", "/world/nav_world/set_pose",
            "--reqtype", "gz.msgs.Pose",
            "--reptype", "gz.msgs.Boolean",
            "--timeout", "500",
            "--req",
            (f'name: "diff_drive_robot" '
             f'position {{ x: {rx} y: {ry} z: 0.1 }} '
             f'orientation {{ z: {qz} w: {qw} }}')
        ]
        subprocess.run(cmd, timeout=2, capture_output=True)
    except Exception:
        pass


def _publish_cmd_vel(linear, angular):
    """Publish velocity command to Gazebo via gz topic."""
    try:
        msg = (f'linear: {{ x: {linear} }} angular: {{ z: {angular} }}')
        subprocess.run(
            ["gz", "topic", "-t", "/cmd_vel", "-m", "gz.msgs.Twist",
             "-p", msg],
            timeout=1, capture_output=True
        )
    except Exception:
        pass


def run_demo(
    model_path: str,
    n_episodes: int = 10,
    step_delay: float = 0.05,
    difficulty: str = "hard",
    random_reset: bool = True,
    fixed_start=None,
    fixed_goal=None,
    sim_dt: float = 0.08,
    max_lin: float = 0.2,
    max_ang: float = 0.4,
):
    if not os.path.exists(model_path + ".zip"):
        print(f"[demo] ERROR: Model not found at {model_path}.zip")
        print("[demo] Run training first:  python3 drl_robot/train.py")
        sys.exit(1)

    print(f"[demo] Loading model: {model_path}.zip")
    model = PPO.load(model_path)

    env = NavEnv(
        render_mode=None,
        difficulty=difficulty,
        random_reset=random_reset,
        fixed_start=fixed_start,
        fixed_goal=fixed_goal,
        sim_dt=sim_dt,
        max_lin_vel=max_lin,
        max_ang_vel=max_ang,
    )

    print(f"[demo] Running {n_episodes} episodes. Watch at:")
    print(f"       http://<server-ip>:6080/vnc.html?autoconnect=true&resize=scale\n")

    stats = {"success": 0, "timeout": 0, "collision": 0}

    for ep in range(1, n_episodes + 1):
        obs, _ = env.reset()

        # Sync positions to Gazebo visuals
        _set_robot_pose(env.rx, env.ry, env.ryaw)
        _move_goal_marker(env.gx, env.gy)
        time.sleep(0.3)

        print(f"── Episode {ep}/{n_episodes} ──────────────────────────────────")
        print(f"   Start: ({env.rx:.2f}, {env.ry:.2f})  Goal: ({env.gx:.2f}, {env.gy:.2f})")

        step = 0
        done = trunc = False
        while not (done or trunc):
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, done, trunc, _ = env.step(action)
            step += 1

            # Push commands to Gazebo
            _publish_cmd_vel(float(action[0]), float(action[1]))

            # Move visual robot in Gazebo
            _set_robot_pose(env.rx, env.ry, env.ryaw)

            dist = math.hypot(env.gx - env.rx, env.gy - env.ry)
            if step % 20 == 0:
                print(f"   step={step:3d}  dist={dist:.2f}m  lin={action[0]:.2f}  ang={action[1]:.2f}")

            time.sleep(step_delay)

        dist = math.hypot(env.gx - env.rx, env.gy - env.ry)
        result = "✅ GOAL" if dist < 0.4 else ("⏱ TIMEOUT" if trunc else "💥 COLLISION")
        print(f"   {result} after {step} steps  (final dist={dist:.2f}m)")

        if dist < 0.4:
            stats["success"] += 1
        elif trunc:
            stats["timeout"] += 1
        else:
            stats["collision"] += 1

        # Stop robot between episodes
        _publish_cmd_vel(0.0, 0.0)
        time.sleep(0.5)

    env.close()
    print("\n══ Demo Summary ══════════════════════════════")
    print(f"   Episodes:   {n_episodes}")
    print(f"   Goals:      {stats['success']} ({stats['success']*100//n_episodes}%)")
    print(f"   Timeouts:   {stats['timeout']}")
    print(f"   Collisions: {stats['collision']}")
    print("══════════════════════════════════════════════")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default=MODEL_PATH)
    parser.add_argument("--episodes", type=int, default=10)
    parser.add_argument("--speed", type=float, default=0.05,
                        help="Delay between steps (seconds). Lower = faster.")
    parser.add_argument("--difficulty", choices=["normal", "hard"], default="hard")
    parser.add_argument("--no-random-reset", action="store_true",
                        help="Disable random start/goal and use fixed poses.")
    parser.add_argument("--fixed-start", default="-5.0,-5.0,0.0",
                        help="Fixed robot start pose as x,y,yaw.")
    parser.add_argument("--fixed-goal", default="5.0,5.0",
                        help="Fixed goal position as x,y.")
    parser.add_argument("--sim-dt", type=float, default=0.08,
                        help="Simulation timestep per control step.")
    parser.add_argument("--max-lin", type=float, default=0.2,
                        help="Max linear velocity for step-wise movement.")
    parser.add_argument("--max-ang", type=float, default=0.4,
                        help="Max angular velocity for step-wise movement.")
    args = parser.parse_args()
    fixed_start = _parse_start(args.fixed_start)
    fixed_goal = _parse_goal(args.fixed_goal)
    run_demo(
        args.model,
        args.episodes,
        args.speed,
        args.difficulty,
        random_reset=not args.no_random_reset,
        fixed_start=fixed_start,
        fixed_goal=fixed_goal,
        sim_dt=args.sim_dt,
        max_lin=args.max_lin,
        max_ang=args.max_ang,
    )
