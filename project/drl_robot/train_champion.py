"""
train_champion.py - Multi-algorithm curriculum trainer and automatic champion selector.

This script trains PPO, TD3, and SAC across one or more random seeds using a
normal -> hard curriculum, then picks the best-performing run on hard difficulty.

Usage:
  python3 train_champion.py --device cuda
"""

import argparse
import json
import os
import shutil
import sys
from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np
from stable_baselines3 import PPO, SAC, TD3
from stable_baselines3.common.callbacks import BaseCallback, CheckpointCallback, EvalCallback
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.noise import NormalActionNoise
from stable_baselines3.common.vec_env import SubprocVecEnv

sys.path.insert(0, os.path.dirname(__file__))
from nav_env import NavEnv


ALGO_SET = {"ppo", "td3", "sac"}


@dataclass
class EvalStats:
    success: int
    timeout: int
    collision: int
    avg_steps: float

    @property
    def success_rate(self) -> float:
        total = self.success + self.timeout + self.collision
        return float(self.success) / max(total, 1)


class ProgressCallback(BaseCallback):
    """Compact periodic progress logs."""

    def __init__(self, total_steps: int, tag: str, verbose: int = 0):
        super().__init__(verbose)
        self.total_steps = int(total_steps)
        self.tag = tag
        self._last_print = 0

    def _on_step(self) -> bool:
        if self.num_timesteps - self._last_print >= 10_000:
            pct = 100.0 * self.num_timesteps / max(self.total_steps, 1)
            print(f"[{self.tag}] {pct:5.1f}%  ({self.num_timesteps:,}/{self.total_steps:,})")
            self._last_print = self.num_timesteps
        return True


def _algo_class(algo: str):
    if algo == "ppo":
        return PPO
    if algo == "td3":
        return TD3
    if algo == "sac":
        return SAC
    raise ValueError(f"Unsupported algo: {algo}")


def _build_model(algo: str, env, seed: int, device: str, lr: float, log_dir: str):
    if algo == "ppo":
        return PPO(
            policy="MlpPolicy",
            env=env,
            learning_rate=lr,
            n_steps=2048,
            batch_size=256,
            n_epochs=10,
            gamma=0.99,
            gae_lambda=0.95,
            clip_range=0.2,
            ent_coef=0.001,
            seed=seed,
            policy_kwargs=dict(net_arch=[256, 256]),
            tensorboard_log=log_dir,
            device=device,
            verbose=0,
        )

    if algo == "td3":
        action_dim = env.action_space.shape[0]
        noise = NormalActionNoise(mean=np.zeros(action_dim), sigma=0.10 * np.ones(action_dim))
        return TD3(
            policy="MlpPolicy",
            env=env,
            learning_rate=lr,
            batch_size=256,
            train_freq=(1, "step"),
            gradient_steps=1,
            learning_starts=5_000,
            buffer_size=400_000,
            gamma=0.99,
            tau=0.005,
            policy_delay=2,
            target_policy_noise=0.2,
            target_noise_clip=0.5,
            action_noise=noise,
            seed=seed,
            policy_kwargs=dict(net_arch=[256, 256]),
            tensorboard_log=log_dir,
            device=device,
            verbose=0,
        )

    if algo == "sac":
        return SAC(
            policy="MlpPolicy",
            env=env,
            learning_rate=lr,
            batch_size=256,
            train_freq=(1, "step"),
            gradient_steps=1,
            learning_starts=5_000,
            buffer_size=400_000,
            gamma=0.99,
            tau=0.005,
            ent_coef="auto",
            seed=seed,
            policy_kwargs=dict(net_arch=[256, 256]),
            tensorboard_log=log_dir,
            device=device,
            verbose=0,
        )

    raise ValueError(f"Unsupported algo: {algo}")


def _make_vec(n_envs: int, env_kwargs: Dict):
    vec_cls = SubprocVecEnv if n_envs > 1 else None
    return make_vec_env(NavEnv, n_envs=n_envs, vec_env_cls=vec_cls, env_kwargs=env_kwargs)


def _evaluate(model, env_kwargs: Dict, episodes: int) -> EvalStats:
    env = NavEnv(**env_kwargs)
    success = 0
    timeout = 0
    collision = 0
    steps_list: List[int] = []

    for _ in range(episodes):
        obs, _ = env.reset()
        done = False
        trunc = False
        n = 0
        while not (done or trunc):
            action, _ = model.predict(obs, deterministic=True)
            obs, _, done, trunc, _ = env.step(action)
            n += 1

        dist = np.hypot(env.gx - env.rx, env.gy - env.ry)
        if dist < 0.4:
            success += 1
        elif trunc:
            timeout += 1
        else:
            collision += 1
        steps_list.append(n)

    env.close()
    return EvalStats(
        success=success,
        timeout=timeout,
        collision=collision,
        avg_steps=float(np.mean(steps_list)) if steps_list else 0.0,
    )


def _score(hard: EvalStats, normal: EvalStats) -> float:
    # Prioritize hard-map success first; use normal-map success and penalties as tie-breakers.
    return (
        1000.0 * hard.success_rate
        + 100.0 * normal.success_rate
        - 0.3 * hard.collision
        - 0.1 * hard.timeout
        - 0.01 * hard.avg_steps
    )


def _parse_csv_ints(s: str) -> List[int]:
    out = []
    for tok in s.split(","):
        tok = tok.strip()
        if tok:
            out.append(int(tok))
    if not out:
        raise ValueError("Expected at least one integer value")
    return out


def _parse_csv_algos(s: str) -> List[str]:
    out = []
    for tok in s.split(","):
        t = tok.strip().lower()
        if not t:
            continue
        if t not in ALGO_SET:
            raise ValueError(f"Unsupported algorithm '{t}'. Allowed: {sorted(ALGO_SET)}")
        out.append(t)
    if not out:
        raise ValueError("Expected at least one algorithm")
    return out


def train_champion(args: argparse.Namespace):
    base_dir = os.path.dirname(__file__)
    models_dir = os.path.join(base_dir, "models")
    logs_dir = os.path.join(base_dir, "logs", "champion")
    os.makedirs(models_dir, exist_ok=True)
    os.makedirs(logs_dir, exist_ok=True)

    algos = _parse_csv_algos(args.algos)
    seeds = _parse_csv_ints(args.seeds)

    print("[champion] configuration")
    print(f"  algos:        {algos}")
    print(f"  seeds:        {seeds}")
    print(f"  normal_steps: {args.normal_steps:,}")
    print(f"  hard_steps:   {args.hard_steps:,}")
    print(f"  n_envs:       {args.n_envs}")
    print(f"  device:       {args.device}")

    all_results = []
    champion = None

    for algo in algos:
        for seed in seeds:
            run_name = f"{algo}_seed{seed}"
            run_dir = os.path.join(logs_dir, run_name)
            os.makedirs(run_dir, exist_ok=True)

            print(f"\n[champion] ===== RUN {run_name} =====")

            normal_kwargs = {
                "difficulty": "normal",
                "random_reset": True,
                "sim_dt": args.sim_dt,
                "max_lin_vel": args.max_lin,
                "max_ang_vel": args.max_ang,
            }
            hard_kwargs = {
                "difficulty": "hard",
                "random_reset": True,
                "sim_dt": args.sim_dt,
                "max_lin_vel": args.max_lin,
                "max_ang_vel": args.max_ang,
            }

            env = _make_vec(args.n_envs, normal_kwargs)
            model = _build_model(
                algo=algo,
                env=env,
                seed=seed,
                device=args.device,
                lr=args.learning_rate,
                log_dir=run_dir,
            )

            eval_env_n = _make_vec(1, normal_kwargs)
            cb_normal = [
                ProgressCallback(args.normal_steps, f"{run_name}:normal"),
                EvalCallback(
                    eval_env_n,
                    best_model_save_path=run_dir,
                    log_path=run_dir,
                    eval_freq=max(5_000 // max(args.n_envs, 1), 1),
                    n_eval_episodes=args.eval_episodes,
                    deterministic=True,
                    verbose=0,
                ),
                CheckpointCallback(
                    save_freq=max(50_000 // max(args.n_envs, 1), 1),
                    save_path=run_dir,
                    name_prefix=f"{run_name}_normal_ckpt",
                ),
            ]
            print(f"[champion] training {run_name} on normal map...")
            model.learn(total_timesteps=args.normal_steps, callback=cb_normal, progress_bar=False)
            eval_env_n.close()

            env_h = _make_vec(args.n_envs, hard_kwargs)
            model.set_env(env_h)
            eval_env_h = _make_vec(1, hard_kwargs)
            cb_hard = [
                ProgressCallback(args.hard_steps, f"{run_name}:hard"),
                EvalCallback(
                    eval_env_h,
                    best_model_save_path=run_dir,
                    log_path=run_dir,
                    eval_freq=max(5_000 // max(args.n_envs, 1), 1),
                    n_eval_episodes=args.eval_episodes,
                    deterministic=True,
                    verbose=0,
                ),
                CheckpointCallback(
                    save_freq=max(50_000 // max(args.n_envs, 1), 1),
                    save_path=run_dir,
                    name_prefix=f"{run_name}_hard_ckpt",
                ),
            ]
            print(f"[champion] fine-tuning {run_name} on hard map...")
            model.learn(
                total_timesteps=args.hard_steps,
                callback=cb_hard,
                progress_bar=False,
                reset_num_timesteps=False,
            )
            eval_env_h.close()
            env_h.close()
            env.close()

            final_path = os.path.join(models_dir, f"champion_{run_name}")
            model.save(final_path)

            hard_eval = _evaluate(model, hard_kwargs, args.final_eval_episodes)
            normal_eval = _evaluate(model, normal_kwargs, args.final_eval_episodes)
            score = _score(hard_eval, normal_eval)

            result = {
                "algo": algo,
                "seed": seed,
                "run_name": run_name,
                "model_path": final_path + ".zip",
                "hard": {
                    "success": hard_eval.success,
                    "timeout": hard_eval.timeout,
                    "collision": hard_eval.collision,
                    "avg_steps": hard_eval.avg_steps,
                    "success_rate": hard_eval.success_rate,
                },
                "normal": {
                    "success": normal_eval.success,
                    "timeout": normal_eval.timeout,
                    "collision": normal_eval.collision,
                    "avg_steps": normal_eval.avg_steps,
                    "success_rate": normal_eval.success_rate,
                },
                "score": score,
            }
            all_results.append(result)

            print(
                f"[champion] {run_name} hard success={hard_eval.success}/{args.final_eval_episodes} "
                f"({100.0 * hard_eval.success_rate:.1f}%), score={score:.2f}"
            )

            if champion is None or result["score"] > champion["score"]:
                champion = result

    if champion is None:
        raise RuntimeError("No training runs were completed")

    champion_zip = champion["model_path"]
    best_out = os.path.join(models_dir, "nav_champion.zip")
    shutil.copyfile(champion_zip, best_out)

    summary = {
        "config": {
            "algos": algos,
            "seeds": seeds,
            "normal_steps": args.normal_steps,
            "hard_steps": args.hard_steps,
            "n_envs": args.n_envs,
            "device": args.device,
            "learning_rate": args.learning_rate,
            "sim_dt": args.sim_dt,
            "max_lin": args.max_lin,
            "max_ang": args.max_ang,
            "eval_episodes": args.eval_episodes,
            "final_eval_episodes": args.final_eval_episodes,
        },
        "champion": champion,
        "runs": all_results,
    }

    summary_path = os.path.join(models_dir, "nav_champion_meta.json")
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("\n[champion] ===== FINAL CHAMPION =====")
    print(f"  run:          {champion['run_name']}")
    print(f"  algo:         {champion['algo']}")
    print(f"  hard success: {100.0 * champion['hard']['success_rate']:.1f}%")
    print(f"  score:        {champion['score']:.2f}")
    print(f"  model:        {best_out}")
    print(f"  metadata:     {summary_path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--algos", default="ppo,td3,sac", help="Comma-separated: ppo,td3,sac")
    parser.add_argument("--seeds", default="0,1", help="Comma-separated integer seeds")
    parser.add_argument("--normal-steps", type=int, default=250_000)
    parser.add_argument("--hard-steps", type=int, default=350_000)
    parser.add_argument("--n-envs", type=int, default=8)
    parser.add_argument("--device", default="cuda", help="cuda, cpu, or auto")
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--sim-dt", type=float, default=0.08)
    parser.add_argument("--max-lin", type=float, default=0.25)
    parser.add_argument("--max-ang", type=float, default=0.6)
    parser.add_argument("--eval-episodes", type=int, default=10)
    parser.add_argument("--final-eval-episodes", type=int, default=100)
    args = parser.parse_args()

    train_champion(args)


if __name__ == "__main__":
    main()
