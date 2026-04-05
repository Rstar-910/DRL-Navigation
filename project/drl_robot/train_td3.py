"""
train_td3.py - Train a TD3 agent for mobile robot navigation.

Usage:
    python3 train_td3.py --steps 250000 --save-path models/td3_nav_robot_hard
"""

import argparse
import os
import sys
from typing import List

# Ensure the drl_robot directory is on the path
sys.path.insert(0, os.path.dirname(__file__))

import numpy as np
from stable_baselines3 import TD3
from stable_baselines3.common.callbacks import BaseCallback, CheckpointCallback, EvalCallback
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.noise import NormalActionNoise
from stable_baselines3.common.vec_env import SubprocVecEnv

from nav_env import NavEnv


def _parse_net_arch(s: str) -> List[int]:
    vals = [int(x.strip()) for x in s.split(",") if x.strip()]
    if not vals:
        raise ValueError("--net-arch must contain at least one layer size, e.g. 512,512,256")
    if any(v <= 0 for v in vals):
        raise ValueError("--net-arch layer sizes must be positive integers")
    return vals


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


class ProgressCallback(BaseCallback):
    """Print training progress every 10k steps."""

    def __init__(self, total_steps, verbose=0):
        super().__init__(verbose)
        self.total_steps = total_steps
        self.last_print = 0

    def _on_step(self):
        if self.num_timesteps - self.last_print >= 10_000:
            pct = 100 * self.num_timesteps / self.total_steps
            print(f"  [{pct:5.1f}%] Steps: {self.num_timesteps:,} / {self.total_steps:,}")
            self.last_print = self.num_timesteps
        return True


def train(
    total_steps: int,
    save_path: str,
    n_envs: int = 1,
    difficulty: str = "hard",
    device: str = "auto",
    random_reset: bool = True,
    fixed_start=None,
    fixed_goal=None,
    sim_dt: float = 0.1,
    max_lin: float = 0.5,
    max_ang: float = 0.5,
    max_steps: int = 700,
    goal_min_dist: float = 2.0,
    goal_max_dist: float = 9.0,
    learning_rate: float = 3e-4,
    batch_size: int = 256,
    noise_sigma: float = 0.12,
    net_arch=None,
    load_model: str = "",
    lidar_front_only: bool = True,
    lidar_fov_deg: float = 120.0,
    active_slam: bool = False,
    slam_explore_bonus: float = 0.03,
    slam_safety_penalty: float = 0.25,
    slam_safe_dist: float = 0.9,
    slam_danger_dist: float = 0.45,
    slam_forward_bonus: float = 0.02,
    slam_heading_bonus: float = 0.015,
    slam_stall_penalty: float = 0.02,
    slam_progress_epsilon: float = 0.002,
    timeout_distance_penalty: float = 0.8,
    slam_idle_penalty: float = 0.005,
    slam_spin_penalty: float = 0.01,
    slam_stall_terminate_steps: int = 140,
    slam_stall_terminate_penalty: float = 8.0,
    slam_control_shield: bool = True,
    slam_shield_dist: float = 0.70,
    slam_shield_steer: float = 0.35,
    slam_risk_penalty: float = 0.25,
    slam_global_safety_dist: float = 0.75,
    slam_global_safety_penalty: float = 0.20,
):
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    log_dir = os.path.join(os.path.dirname(save_path), "..", "logs")
    os.makedirs(log_dir, exist_ok=True)

    load_path = ""
    loaded_model = None
    if load_model:
        load_path = load_model
        if not load_path.endswith(".zip"):
            load_path = load_path + ".zip"
        if not os.path.isabs(load_path):
            load_path = os.path.join(os.path.dirname(__file__), load_path)
        print(f"[td3] loading existing model metadata: {load_path}")
        loaded_model = TD3.load(load_path, device=device)
        loaded_max_lin = float(loaded_model.action_space.high[0])
        loaded_max_ang = float(loaded_model.action_space.high[1])
        if abs(loaded_max_lin - max_lin) > 1e-6 or abs(loaded_max_ang - max_ang) > 1e-6:
            print(
                f"[td3] overriding action limits to match loaded model: "
                f"max_lin {max_lin} -> {loaded_max_lin}, max_ang {max_ang} -> {loaded_max_ang}"
            )
            max_lin = loaded_max_lin
            max_ang = loaded_max_ang

    print(f"[td3] Creating {n_envs} NavEnv environments (difficulty={difficulty})...")
    vec_cls = SubprocVecEnv if n_envs > 1 else None
    eval_n_envs = 4 if n_envs > 1 else 1

    env_kwargs = {
        "difficulty": difficulty,
        "random_reset": random_reset,
        "fixed_start": fixed_start,
        "fixed_goal": fixed_goal,
        "sim_dt": sim_dt,
        "max_lin_vel": max_lin,
        "max_ang_vel": max_ang,
        "max_steps": max_steps,
        "goal_min_dist": goal_min_dist,
        "goal_max_dist": goal_max_dist,
        "lidar_front_only": lidar_front_only,
        "lidar_fov_deg": lidar_fov_deg,
        "active_slam": active_slam,
        "slam_explore_bonus": slam_explore_bonus,
        "slam_safety_penalty": slam_safety_penalty,
        "slam_safe_dist": slam_safe_dist,
        "slam_danger_dist": slam_danger_dist,
        "slam_forward_bonus": slam_forward_bonus,
        "slam_heading_bonus": slam_heading_bonus,
        "slam_stall_penalty": slam_stall_penalty,
        "slam_progress_epsilon": slam_progress_epsilon,
        "timeout_distance_penalty": timeout_distance_penalty,
        "slam_idle_penalty": slam_idle_penalty,
        "slam_spin_penalty": slam_spin_penalty,
        "slam_stall_terminate_steps": slam_stall_terminate_steps,
        "slam_stall_terminate_penalty": slam_stall_terminate_penalty,
        "slam_control_shield": slam_control_shield,
        "slam_shield_dist": slam_shield_dist,
        "slam_shield_steer": slam_shield_steer,
        "slam_risk_penalty": slam_risk_penalty,
        "slam_global_safety_dist": slam_global_safety_dist,
        "slam_global_safety_penalty": slam_global_safety_penalty,
    }

    env = make_vec_env(
        NavEnv,
        n_envs=n_envs,
        vec_env_cls=vec_cls,
        env_kwargs=env_kwargs,
    )
    eval_env = make_vec_env(
        NavEnv,
        n_envs=eval_n_envs,
        vec_env_cls=vec_cls,
        env_kwargs=env_kwargs,
    )

    print(f"[td3] Observation space: {env.observation_space}")
    print(f"[td3] Action space:      {env.action_space}")
    print(f"[td3] Training for {total_steps:,} steps on device={device}...\n")

    action_dim = env.action_space.shape[0]
    action_noise = NormalActionNoise(
        mean=np.zeros(action_dim),
        sigma=float(noise_sigma) * np.ones(action_dim),
    )

    if load_model:
        print(f"[td3] loading existing model: {load_path}")
        model = TD3.load(load_path, env=env, device=device)
        model.action_noise = action_noise
        model.learning_rate = learning_rate
        model.batch_size = batch_size
        model.tensorboard_log = log_dir
    else:
        arch = net_arch if net_arch is not None else [256, 256]
        print(f"[td3] policy net_arch={arch}")
        model = TD3(
            policy="MlpPolicy",
            env=env,
            learning_rate=learning_rate,
            batch_size=batch_size,
            train_freq=(1, "step"),
            gradient_steps=1,
            learning_starts=5000,
            buffer_size=300_000,
            gamma=0.99,
            tau=0.005,
            policy_delay=2,
            target_policy_noise=0.2,
            target_noise_clip=0.5,
            action_noise=action_noise,
            policy_kwargs=dict(net_arch=arch),
            tensorboard_log=log_dir,
            device=device,
            verbose=0,
        )

    callbacks = [
        ProgressCallback(total_steps),
        EvalCallback(
            eval_env,
            best_model_save_path=os.path.dirname(save_path),
            log_path=log_dir,
            eval_freq=max(5_000 // max(n_envs, 1), 1),
            n_eval_episodes=20,
            deterministic=True,
            verbose=1,
        ),
        CheckpointCallback(
            save_freq=max(50_000 // max(n_envs, 1), 1),
            save_path=os.path.dirname(save_path),
            name_prefix="td3_nav_checkpoint",
        ),
    ]

    model.learn(total_timesteps=total_steps, callback=callbacks, progress_bar=False)

    model.save(save_path)
    print(f"\n[td3] model saved to: {save_path}.zip")
    env.close()
    eval_env.close()

    print("\n[td3] Running final evaluation (50 episodes)...")
    test_env = NavEnv(**env_kwargs)
    successes, collisions, timeouts = 0, 0, 0
    for _ in range(50):
        obs, _ = test_env.reset()
        done = False
        trunc = False
        while not (done or trunc):
            action, _ = model.predict(obs, deterministic=True)
            obs, _, done, trunc, _ = test_env.step(action)
        dist = np.hypot(test_env.gx - test_env.rx, test_env.gy - test_env.ry)
        if dist < 0.4:
            successes += 1
        elif trunc:
            timeouts += 1
        else:
            collisions += 1

    print(f"  Goal reached: {successes}/50 ({successes * 2}%)")
    print(f"  Timeouts:     {timeouts}/50")
    print(f"  Collisions:   {collisions}/50")
    test_env.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=250_000)
    parser.add_argument("--save-path", default="models/td3_nav_robot_hard")
    parser.add_argument("--n-envs", type=int, default=1)
    parser.add_argument("--difficulty", choices=["normal", "hard"], default="hard")
    parser.add_argument("--device", default="cuda", help="Torch device (cuda, cpu, auto).")
    parser.add_argument("--no-random-reset", action="store_true")
    parser.add_argument("--fixed-start", default="-6.0,-6.0,0.0")
    parser.add_argument("--fixed-goal", default="6.0,6.0")
    parser.add_argument("--sim-dt", type=float, default=0.1)
    parser.add_argument("--max-lin", type=float, default=0.5)
    parser.add_argument("--max-ang", type=float, default=0.5)
    parser.add_argument("--max-steps", type=int, default=700,
                        help="Episode length horizon before timeout.")
    parser.add_argument("--goal-min-dist", type=float, default=2.0,
                        help="Minimum start-goal distance for random reset curriculum.")
    parser.add_argument("--goal-max-dist", type=float, default=9.0,
                        help="Maximum start-goal distance for random reset curriculum.")
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--noise-sigma", type=float, default=0.12,
                        help="Stddev for TD3 exploration action noise.")
    parser.add_argument("--net-arch", default="256,256",
                        help="Policy network hidden sizes, comma-separated (e.g. 512,512,256).")
    parser.add_argument("--load-model", default="", help="Optional TD3 model path to continue training from.")
    parser.add_argument("--lidar-fov-deg", type=float, default=120.0,
                        help="Front lidar field of view in degrees for observations.")
    parser.add_argument("--full-360-lidar", action="store_true",
                        help="Use 360-degree simulated lidar in observations (default is front-only).")
    parser.add_argument("--active-slam", action="store_true",
                        help="Enable active-SLAM-inspired reward shaping (exploration + front safety).")
    parser.add_argument("--slam-explore-bonus", type=float, default=0.03)
    parser.add_argument("--slam-safety-penalty", type=float, default=0.25)
    parser.add_argument("--slam-safe-dist", type=float, default=0.9)
    parser.add_argument("--slam-danger-dist", type=float, default=0.45)
    parser.add_argument("--slam-forward-bonus", type=float, default=0.02)
    parser.add_argument("--slam-heading-bonus", type=float, default=0.015)
    parser.add_argument("--slam-stall-penalty", type=float, default=0.02)
    parser.add_argument("--slam-progress-epsilon", type=float, default=0.002)
    parser.add_argument("--timeout-distance-penalty", type=float, default=0.8)
    parser.add_argument("--slam-idle-penalty", type=float, default=0.005)
    parser.add_argument("--slam-spin-penalty", type=float, default=0.01)
    parser.add_argument("--slam-stall-terminate-steps", type=int, default=140)
    parser.add_argument("--slam-stall-terminate-penalty", type=float, default=8.0)
    parser.add_argument("--no-slam-control-shield", action="store_true",
                        help="Disable active-SLAM control shield (soft brake/steer near obstacle).")
    parser.add_argument("--slam-shield-dist", type=float, default=0.70)
    parser.add_argument("--slam-shield-steer", type=float, default=0.35)
    parser.add_argument("--slam-risk-penalty", type=float, default=0.25)
    parser.add_argument("--slam-global-safety-dist", type=float, default=0.75)
    parser.add_argument("--slam-global-safety-penalty", type=float, default=0.20)
    args = parser.parse_args()

    save_path = os.path.join(os.path.dirname(__file__), args.save_path)
    fixed_start = _parse_start(args.fixed_start)
    fixed_goal = _parse_goal(args.fixed_goal)

    train(
        total_steps=args.steps,
        save_path=save_path,
        n_envs=args.n_envs,
        difficulty=args.difficulty,
        device=args.device,
        random_reset=not args.no_random_reset,
        fixed_start=fixed_start,
        fixed_goal=fixed_goal,
        sim_dt=args.sim_dt,
        max_lin=args.max_lin,
        max_ang=args.max_ang,
        max_steps=args.max_steps,
        goal_min_dist=args.goal_min_dist,
        goal_max_dist=args.goal_max_dist,
        learning_rate=args.learning_rate,
        batch_size=args.batch_size,
        noise_sigma=args.noise_sigma,
        net_arch=_parse_net_arch(args.net_arch),
        load_model=args.load_model,
        lidar_front_only=not args.full_360_lidar,
        lidar_fov_deg=args.lidar_fov_deg,
        active_slam=args.active_slam,
        slam_explore_bonus=args.slam_explore_bonus,
        slam_safety_penalty=args.slam_safety_penalty,
        slam_safe_dist=args.slam_safe_dist,
        slam_danger_dist=args.slam_danger_dist,
        slam_forward_bonus=args.slam_forward_bonus,
        slam_heading_bonus=args.slam_heading_bonus,
        slam_stall_penalty=args.slam_stall_penalty,
        slam_progress_epsilon=args.slam_progress_epsilon,
        timeout_distance_penalty=args.timeout_distance_penalty,
        slam_idle_penalty=args.slam_idle_penalty,
        slam_spin_penalty=args.slam_spin_penalty,
        slam_stall_terminate_steps=args.slam_stall_terminate_steps,
        slam_stall_terminate_penalty=args.slam_stall_terminate_penalty,
        slam_control_shield=not args.no_slam_control_shield,
        slam_shield_dist=args.slam_shield_dist,
        slam_shield_steer=args.slam_shield_steer,
        slam_risk_penalty=args.slam_risk_penalty,
        slam_global_safety_dist=args.slam_global_safety_dist,
        slam_global_safety_penalty=args.slam_global_safety_penalty,
    )
