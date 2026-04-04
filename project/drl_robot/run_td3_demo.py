"""
run_td3_demo.py - Run a trained TD3 policy in Gazebo visual sync.
"""

import argparse
import math
import os
import subprocess
import sys
import time

import numpy as np
from stable_baselines3 import TD3

sys.path.insert(0, os.path.dirname(__file__))

from nav_env import NavEnv

MODEL_PATH = os.path.join(os.path.dirname(__file__), "models", "td3_nav_robot_hard")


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
    try:
        cmd = [
            "gz", "service", "-s", "/world/nav_world/set_pose",
            "--reqtype", "gz.msgs.Pose",
            "--reptype", "gz.msgs.Boolean",
            "--timeout", "500",
            "--req",
            f'name: "goal_marker" position {{ x: {gx} y: {gy} z: 0.2 }}',
        ]
        subprocess.run(cmd, timeout=2, capture_output=True)
    except Exception:
        pass


def _set_robot_pose(rx, ry, ryaw):
    try:
        qz = math.sin(ryaw / 2)
        qw = math.cos(ryaw / 2)
        cmd = [
            "gz", "service", "-s", "/world/nav_world/set_pose",
            "--reqtype", "gz.msgs.Pose",
            "--reptype", "gz.msgs.Boolean",
            "--timeout", "500",
            "--req",
            (
                f'name: "diff_drive_robot" '
                f'position {{ x: {rx} y: {ry} z: 0.1 }} '
                f'orientation {{ z: {qz} w: {qw} }}'
            ),
        ]
        subprocess.run(cmd, timeout=2, capture_output=True)
    except Exception:
        pass


def _publish_cmd_vel(linear, angular):
    try:
        msg = f'linear: {{ x: {linear} }} angular: {{ z: {angular} }}'
        subprocess.run(
            ["gz", "topic", "-t", "/cmd_vel", "-m", "gz.msgs.Twist", "-p", msg],
            timeout=1,
            capture_output=True,
        )
    except Exception:
        pass


def run_demo(
    model_path: str,
    n_episodes: int,
    step_delay: float,
    difficulty: str,
    random_reset: bool,
    fixed_start,
    fixed_goal,
    sim_dt: float,
    max_lin: float,
    max_ang: float,
):
    if not os.path.exists(model_path + ".zip"):
        print(f"[td3-demo] model not found: {model_path}.zip")
        sys.exit(1)

    print(f"[td3-demo] loading model: {model_path}.zip")
    model = TD3.load(model_path)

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

    stats = {"success": 0, "timeout": 0, "collision": 0}

    for ep in range(1, n_episodes + 1):
        obs, _ = env.reset()
        _set_robot_pose(env.rx, env.ry, env.ryaw)
        _move_goal_marker(env.gx, env.gy)
        time.sleep(0.3)

        print(f"[td3-demo] episode {ep}/{n_episodes} start=({env.rx:.2f},{env.ry:.2f}) goal=({env.gx:.2f},{env.gy:.2f})")
        step = 0
        done = False
        trunc = False

        while not (done or trunc):
            action, _ = model.predict(obs, deterministic=True)
            obs, _, done, trunc, _ = env.step(action)
            step += 1

            _publish_cmd_vel(float(action[0]), float(action[1]))
            _set_robot_pose(env.rx, env.ry, env.ryaw)

            if step % 20 == 0:
                dist = math.hypot(env.gx - env.rx, env.gy - env.ry)
                print(f"  step={step:3d} dist={dist:.2f} lin={action[0]:.2f} ang={action[1]:.2f}")

            time.sleep(step_delay)

        dist = math.hypot(env.gx - env.rx, env.gy - env.ry)
        if dist < 0.4:
            stats["success"] += 1
            outcome = "GOAL"
        elif trunc:
            stats["timeout"] += 1
            outcome = "TIMEOUT"
        else:
            stats["collision"] += 1
            outcome = "COLLISION"

        print(f"[td3-demo] episode {ep}: {outcome} in {step} steps (dist={dist:.2f})")
        _publish_cmd_vel(0.0, 0.0)
        time.sleep(0.4)

    print("[td3-demo] summary")
    print(f"  success:   {stats['success']}")
    print(f"  timeout:   {stats['timeout']}")
    print(f"  collision: {stats['collision']}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default=MODEL_PATH)
    parser.add_argument("--episodes", type=int, default=10)
    parser.add_argument("--step-delay", type=float, default=0.08)
    parser.add_argument("--difficulty", choices=["normal", "hard"], default="hard")
    parser.add_argument("--no-random-reset", action="store_true")
    parser.add_argument("--fixed-start", default="-6.0,-6.0,0.0")
    parser.add_argument("--fixed-goal", default="6.0,6.0")
    parser.add_argument("--sim-dt", type=float, default=0.1)
    parser.add_argument("--max-lin", type=float, default=0.5)
    parser.add_argument("--max-ang", type=float, default=0.5)
    args = parser.parse_args()

    run_demo(
        model_path=args.model,
        n_episodes=args.episodes,
        step_delay=args.step_delay,
        difficulty=args.difficulty,
        random_reset=not args.no_random_reset,
        fixed_start=_parse_start(args.fixed_start),
        fixed_goal=_parse_goal(args.fixed_goal),
        sim_dt=args.sim_dt,
        max_lin=args.max_lin,
        max_ang=args.max_ang,
    )
