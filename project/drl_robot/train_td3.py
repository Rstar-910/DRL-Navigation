"""
train_td3.py - Train a TD3 agent for mobile robot navigation.

Usage:
    python3 train_td3.py --steps 250000 --save-path models/td3_nav_robot_hard
"""

import argparse
import os
import sys

# Ensure the drl_robot directory is on the path
sys.path.insert(0, os.path.dirname(__file__))

import numpy as np
from stable_baselines3 import TD3
from stable_baselines3.common.callbacks import BaseCallback, CheckpointCallback, EvalCallback
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.noise import NormalActionNoise
from stable_baselines3.common.vec_env import SubprocVecEnv

from nav_env import NavEnv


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
    learning_rate: float = 3e-4,
    batch_size: int = 256,
):
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    log_dir = os.path.join(os.path.dirname(save_path), "..", "logs")
    os.makedirs(log_dir, exist_ok=True)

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
        sigma=0.10 * np.ones(action_dim),
    )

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
        policy_kwargs=dict(net_arch=[256, 256]),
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
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--batch-size", type=int, default=256)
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
        learning_rate=args.learning_rate,
        batch_size=args.batch_size,
    )
