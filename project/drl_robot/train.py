"""
train.py — Train a PPO agent for mobile robot navigation.

Usage:
    python3 train.py [--steps 200000] [--save-path models/ppo_nav_robot]

The training runs entirely in Python (fast kinematic simulation, no Gazebo GUI).
On a CPU it takes ~5-10 minutes for 200k steps.
After training the model is saved and ready for demo with run_demo.py.
"""

import argparse
import os
import sys
from typing import List

# Ensure the drl_robot directory is on the path
sys.path.insert(0, os.path.dirname(__file__))

from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.callbacks import (
    EvalCallback, CheckpointCallback, BaseCallback
)
from stable_baselines3.common.vec_env import SubprocVecEnv
import numpy as np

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
    n_envs: int = 8,
    difficulty: str = "normal",
    device: str = "auto",
    random_reset: bool = True,
    fixed_start=None,
    fixed_goal=None,
    sim_dt: float = 0.1,
    max_lin: float = 0.5,
    max_ang: float = 1.0,
    ent_coef: float = 0.01,
    net_arch=None,
):
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    log_dir = os.path.join(os.path.dirname(save_path), "..", "logs")
    os.makedirs(log_dir, exist_ok=True)

    print(f"[train] Creating {n_envs} parallel NavEnv environments (difficulty={difficulty})...")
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
    eval_env = make_vec_env(NavEnv, n_envs=eval_n_envs, vec_env_cls=vec_cls, env_kwargs=env_kwargs)

    print(f"[train] Observation space: {env.observation_space}")
    print(f"[train] Action space:      {env.action_space}")
    print(f"[train] Training for {total_steps:,} steps with PPO on device={device}...\n")

    arch = net_arch if net_arch is not None else [256, 256]
    print(f"[train] policy net_arch={arch}")

    model = PPO(
        policy="MlpPolicy",
        env=env,
        n_steps=2048,
        batch_size=256,
        n_epochs=10,
        gamma=0.99,
        gae_lambda=0.95,
        clip_range=0.2,
        ent_coef=ent_coef,
        learning_rate=3e-4,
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
            eval_freq=max(5_000 // n_envs, 1),
            n_eval_episodes=20,
            deterministic=True,
            verbose=1,
        ),
        CheckpointCallback(
            save_freq=max(50_000 // n_envs, 1),
            save_path=os.path.dirname(save_path),
            name_prefix="ppo_nav_checkpoint",
        ),
    ]

    model.learn(total_timesteps=total_steps, callback=callbacks, progress_bar=False)

    model.save(save_path)
    print(f"\n[train] ✅ Model saved to: {save_path}.zip")
    env.close()
    eval_env.close()

    # Quick evaluation
    print("\n[train] Running final evaluation (50 episodes)...")
    test_env = NavEnv(**env_kwargs)
    successes, collisions, timeouts = 0, 0, 0
    for _ in range(50):
        obs, _ = test_env.reset()
        done = False
        trunc = False
        while not (done or trunc):
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, done, trunc, info = test_env.step(action)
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
    return model


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=200_000)
    parser.add_argument("--save-path", default="models/ppo_nav_robot_hard")
    parser.add_argument("--n-envs", type=int, default=8)
    parser.add_argument("--difficulty", choices=["normal", "hard"], default="hard")
    parser.add_argument("--device", default="cuda",
                        help="Torch device (e.g., cuda, cpu, auto).")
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
    parser.add_argument("--ent-coef", type=float, default=0.001,
                        help="Entropy coefficient; lower means less random policy.")
    parser.add_argument("--net-arch", default="256,256",
                        help="Policy network hidden sizes, comma-separated (e.g. 512,512,256).")
    args = parser.parse_args()

    save_path = os.path.join(os.path.dirname(__file__), args.save_path)
    fixed_start = _parse_start(args.fixed_start)
    fixed_goal = _parse_goal(args.fixed_goal)
    train(
        args.steps,
        save_path,
        args.n_envs,
        args.difficulty,
        args.device,
        random_reset=not args.no_random_reset,
        fixed_start=fixed_start,
        fixed_goal=fixed_goal,
        sim_dt=args.sim_dt,
        max_lin=args.max_lin,
        max_ang=args.max_ang,
        ent_coef=args.ent_coef,
        net_arch=_parse_net_arch(args.net_arch),
    )
