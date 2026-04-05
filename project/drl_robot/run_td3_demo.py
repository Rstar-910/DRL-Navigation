"""
run_td3_demo.py - Run a trained TD3 policy in Gazebo visual sync.
"""

import argparse
import json
import math
import os
import subprocess
import sys
import time

import numpy as np
from stable_baselines3 import TD3

sys.path.insert(0, os.path.dirname(__file__))

from nav_env import NavEnv
from nav_env import _ray_dist

MODEL_PATH = os.path.join(os.path.dirname(__file__), "models", "td3_nav_robot_hard")
WORLD_NAME = "nav_world"
BEAM_MODEL_NAMES = [f"lidar_beam_{i:02d}" for i in range(13)]


def _kill_other_controllers() -> None:
    """Ensure only one runtime controller drives /cmd_vel."""
    for pattern in ["run_dqn_demo.py", "run_deterministic_demo.py"]:
        try:
            subprocess.run(["pkill", "-f", pattern], timeout=1, capture_output=True)
        except Exception:
            pass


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


def _set_model_pose(model_name: str, x: float, y: float, z: float = 0.13, yaw: float = 0.0):
    try:
        qz = math.sin(yaw / 2.0)
        qw = math.cos(yaw / 2.0)
        cmd = [
            "gz", "service", "-s", f"/world/{WORLD_NAME}/set_pose",
            "--reqtype", "gz.msgs.Pose",
            "--reptype", "gz.msgs.Boolean",
            "--timeout", "500",
            "--req",
            (
                f'name: "{model_name}" '
                f'position {{ x: {x} y: {y} z: {z} }} '
                f'orientation {{ z: {qz} w: {qw} }}'
            ),
        ]
        subprocess.run(cmd, timeout=2, capture_output=True)
    except Exception:
        pass


def _hide_beam_overlay():
    # Move markers out of the arena when overlay is disabled or after demo ends.
    for i, name in enumerate(BEAM_MODEL_NAMES):
        _set_model_pose(name, -30.0 - i, -30.0, 0.05)


def _update_beam_overlay(rx: float, ry: float, ryaw: float, obstacles):
    # Draw front 120-degree fan as glowing beam segments oriented away from the robot.
    min_a = -1.0472
    max_a = 1.0472
    n = len(BEAM_MODEL_NAMES)
    beam_len = 0.9
    nose_offset = 0.15
    for i, name in enumerate(BEAM_MODEL_NAMES):
        frac = 0.5 if n == 1 else i / float(n - 1)
        ray_angle = ryaw + min_a + (max_a - min_a) * frac
        d = _ray_dist(rx, ry, ray_angle, obstacles)
        visible_len = max(0.2, min(beam_len, d))
        center_offset = nose_offset + visible_len * 0.5
        bx = rx + center_offset * math.cos(ray_angle)
        by = ry + center_offset * math.sin(ray_angle)
        _set_model_pose(name, bx, by, 0.13, ray_angle)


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


def _apply_lidar_safety(
    action: np.ndarray,
    rx: float,
    ry: float,
    ryaw: float,
    obstacles,
    safety_dist: float,
    stop_dist: float,
    turn_gain: float,
):
    """
    Hybrid RL + reactive LiDAR safety layer.
    Returns (safe_action, overridden, min_front_dist).
    """
    lin = float(action[0])
    ang = float(action[1])

    # Front fan: [-50..50] degrees sampled at 9 rays.
    rel_angles = np.deg2rad(np.linspace(-50.0, 50.0, 9))
    front = [
        _ray_dist(rx, ry, ryaw + float(a), obstacles)
        for a in rel_angles
    ]
    min_front = float(min(front))

    # Compare free space left vs right to pick safer steering side.
    left_clear = float(np.mean(front[5:]))
    right_clear = float(np.mean(front[:4]))
    steer = np.clip((left_clear - right_clear) * turn_gain, -1.0, 1.0)

    overridden = False
    if min_front < stop_dist:
        # Emergency avoid: stop forward motion and turn toward clearer side.
        lin = min(0.0, lin)
        ang = steer if abs(steer) > 0.2 else (0.8 if left_clear >= right_clear else -0.8)
        overridden = True
    elif min_front < safety_dist:
        # Soft avoid: slow down and bias turning toward clear space.
        scale = np.clip((min_front - stop_dist) / max(safety_dist - stop_dist, 1e-6), 0.0, 1.0)
        lin = min(lin, max(0.0, lin) * float(scale))
        ang = float(np.clip(ang + 0.7 * steer, -1.0, 1.0))
        overridden = True

    return np.array([lin, ang], dtype=np.float32), overridden, min_front


def _set_world_paused(paused: bool):
    try:
        cmd = [
            "gz", "service", "-s", f"/world/{WORLD_NAME}/control",
            "--reqtype", "gz.msgs.WorldControl",
            "--reptype", "gz.msgs.Boolean",
            "--timeout", "1000",
            "--req", f"pause: {'true' if paused else 'false'}",
        ]
        subprocess.run(cmd, timeout=2, capture_output=True)
    except Exception:
        pass


def _precompute_episode(model, env):
    """Compute full action/state rollout first, without sending Gazebo commands."""
    obs, _ = env.reset()
    start = (float(env.rx), float(env.ry), float(env.ryaw))
    goal = (float(env.gx), float(env.gy))
    trace = []

    step = 0
    done = False
    trunc = False
    while not (done or trunc):
        action, _ = model.predict(obs, deterministic=True)
        obs, _, done, trunc, _ = env.step(action)
        step += 1
        dist = math.hypot(env.gx - env.rx, env.gy - env.ry)
        trace.append(
            {
                "step": step,
                "x": float(env.rx),
                "y": float(env.ry),
                "yaw": float(env.ryaw),
                "lin": float(action[0]),
                "ang": float(action[1]),
                "dist": float(dist),
                "done": bool(done),
                "trunc": bool(trunc),
            }
        )

    return start, goal, trace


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
    teleport_sync: bool,
    precompute_route: bool,
    route_output: str,
    beam_overlay: bool,
    hybrid_safety: bool,
    safety_dist: float,
    stop_dist: float,
    turn_gain: float,
):
    _kill_other_controllers()

    if not os.path.exists(model_path + ".zip"):
        print(f"[td3-demo] model not found: {model_path}.zip")
        sys.exit(1)

    print(f"[td3-demo] loading model: {model_path}.zip")
    model = TD3.load(model_path)
    _set_world_paused(False)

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
    safety_overrides = 0
    if beam_overlay:
        print("[td3-demo] red beam overlay: ON")
    else:
        _hide_beam_overlay()
    if hybrid_safety:
        print(
            f"[td3-demo] hybrid safety: ON (safety_dist={safety_dist:.2f}, "
            f"stop_dist={stop_dist:.2f}, turn_gain={turn_gain:.2f})"
        )

    for ep in range(1, n_episodes + 1):
        if precompute_route:
            start, goal, trace = _precompute_episode(model, env)
            _set_robot_pose(start[0], start[1], start[2])
            _move_goal_marker(goal[0], goal[1])
            time.sleep(0.3)
            print(
                f"[td3-demo] episode {ep}/{n_episodes} precomputed start=({start[0]:.2f},{start[1]:.2f}) "
                f"goal=({goal[0]:.2f},{goal[1]:.2f}) steps={len(trace)}"
            )

            if route_output:
                os.makedirs(os.path.dirname(route_output), exist_ok=True)
                with open(route_output, "w", encoding="utf-8") as f:
                    json.dump({"start": start, "goal": goal, "trace": trace}, f)
                print(f"[td3-demo] route saved: {route_output}")

            for s in trace:
                cmd = np.array([float(s["lin"]), float(s["ang"])], dtype=np.float32)
                if hybrid_safety:
                    cmd, overridden, _ = _apply_lidar_safety(
                        cmd,
                        float(s["x"]),
                        float(s["y"]),
                        float(s["yaw"]),
                        env.obstacles,
                        safety_dist,
                        stop_dist,
                        turn_gain,
                    )
                    if overridden:
                        safety_overrides += 1

                _publish_cmd_vel(float(cmd[0]), float(cmd[1]))
                if teleport_sync:
                    _set_robot_pose(float(s["x"]), float(s["y"]), float(s["yaw"]))
                if beam_overlay:
                    _update_beam_overlay(float(s["x"]), float(s["y"]), float(s["yaw"]), env.obstacles)
                if s["step"] % 20 == 0:
                    print(
                        f"  step={int(s['step']):3d} dist={float(s['dist']):.2f} "
                        f"lin={float(s['lin']):.2f} ang={float(s['ang']):.2f}"
                    )
                time.sleep(step_delay)

            last = trace[-1]
            dist = float(last["dist"])
            done = bool(last["done"])
            trunc = bool(last["trunc"])
            step = int(last["step"])
        else:
            obs, _ = env.reset()
            _set_robot_pose(env.rx, env.ry, env.ryaw)
            _move_goal_marker(env.gx, env.gy)
            time.sleep(0.3)

            print(f"[td3-demo] episode {ep}/{n_episodes} start=({env.rx:.2f},{env.ry:.2f}) goal=({env.gx:.2f},{env.gy:.2f})")
            if beam_overlay:
                _update_beam_overlay(env.rx, env.ry, env.ryaw, env.obstacles)
            step = 0
            done = False
            trunc = False

            while not (done or trunc):
                action, _ = model.predict(obs, deterministic=True)
                if hybrid_safety:
                    action, overridden, min_front = _apply_lidar_safety(
                        np.array(action, dtype=np.float32),
                        env.rx,
                        env.ry,
                        env.ryaw,
                        env.obstacles,
                        safety_dist,
                        stop_dist,
                        turn_gain,
                    )
                    if overridden:
                        safety_overrides += 1
                obs, _, done, trunc, _ = env.step(action)
                step += 1

                _publish_cmd_vel(float(action[0]), float(action[1]))
                # Use physics-based motion in Gazebo for smooth transitions.
                # Teleporting every step can cause visible snap-back/jitter.
                if teleport_sync:
                    _set_robot_pose(env.rx, env.ry, env.ryaw)
                if beam_overlay:
                    _update_beam_overlay(env.rx, env.ry, env.ryaw, env.obstacles)

                if step % 20 == 0:
                    dist = math.hypot(env.gx - env.rx, env.gy - env.ry)
                    if hybrid_safety:
                        print(
                            f"  step={step:3d} dist={dist:.2f} lin={action[0]:.2f} ang={action[1]:.2f} "
                            f"safety_min={min_front:.2f}"
                        )
                    else:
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
    if hybrid_safety:
        print(f"  safety overrides: {safety_overrides}")
    if beam_overlay:
        _hide_beam_overlay()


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
    parser.add_argument(
        "--teleport-sync",
        action="store_true",
        help="Force pose teleport every step (debug only; less smooth in Gazebo).",
    )
    parser.add_argument(
        "--precompute-route",
        action="store_true",
        help="Compute full episode trace first, then replay controls in Gazebo.",
    )
    parser.add_argument(
        "--route-output",
        default="",
        help="Optional JSON path to save precomputed route for the latest episode.",
    )
    parser.add_argument(
        "--no-beam-overlay",
        action="store_true",
        help="Disable red front-beam endpoint overlay markers.",
    )
    parser.add_argument(
        "--hybrid-safety",
        action="store_true",
        help="Enable RL + LiDAR safety shield (active local avoidance).",
    )
    parser.add_argument("--safety-dist", type=float, default=1.00)
    parser.add_argument("--stop-dist", type=float, default=0.45)
    parser.add_argument("--turn-gain", type=float, default=1.8)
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
        teleport_sync=args.teleport_sync,
        precompute_route=args.precompute_route,
        route_output=args.route_output,
        beam_overlay=not args.no_beam_overlay,
        hybrid_safety=args.hybrid_safety,
        safety_dist=args.safety_dist,
        stop_dist=args.stop_dist,
        turn_gain=args.turn_gain,
    )
