"""
train_dqn.py - Train a DQN policy for the NavEnv maze and save solved step traces.

Outputs:
- models/dqn_nav_robot.pt                 (weights)
- models/dqn_nav_robot_meta.npz           (normalization metadata)
- logs/dqn_solved_steps.jsonl             (step-by-step solved episodes)

Usage:
  python3 drl_robot/train_dqn.py --episodes 500 --difficulty hard
"""

import argparse
import json
import math
import os
import random
from collections import deque
from dataclasses import dataclass
from typing import Deque, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.tensorboard import SummaryWriter

from nav_env import NavEnv


ACTION_TABLE = np.array(
    [
        [0.50, 0.00],
        [0.35, 0.70],
        [0.35, -0.70],
        [0.20, 1.00],
        [0.20, -1.00],
        [0.00, 1.00],
        [0.00, -1.00],
        [0.00, 0.00],
        [-0.20, 0.00],
    ],
    dtype=np.float32,
)


class QNet(nn.Module):
    def __init__(self, obs_dim: int, act_dim: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim, 256),
            nn.ReLU(),
            nn.Linear(256, 256),
            nn.ReLU(),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Linear(128, act_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


@dataclass
class Transition:
    obs: np.ndarray
    act: int
    rew: float
    nxt: np.ndarray
    done: float


class ReplayBuffer:
    def __init__(self, cap: int) -> None:
        self.buf: Deque[Transition] = deque(maxlen=cap)

    def add(self, t: Transition) -> None:
        self.buf.append(t)

    def sample(self, n: int) -> List[Transition]:
        return random.sample(self.buf, n)

    def __len__(self) -> int:
        return len(self.buf)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def eps_by_step(step: int, start: float, end: float, decay_steps: int) -> float:
    ratio = min(1.0, step / float(decay_steps))
    return start + (end - start) * ratio


def select_action(obs: np.ndarray, qnet: QNet, eps: float, device: torch.device) -> int:
    if random.random() < eps:
        return random.randrange(len(ACTION_TABLE))
    with torch.no_grad():
        t = torch.tensor(obs, dtype=torch.float32, device=device).unsqueeze(0)
        return int(torch.argmax(qnet(t), dim=1).item())


def train(args: argparse.Namespace) -> None:
    set_seed(args.seed)

    env_hard = NavEnv(render_mode=None, use_gazebo=False, difficulty=args.difficulty)
    env_hard.max_steps = args.max_steps
    env_easy = None
    if args.difficulty == "hard" and args.curriculum_episodes > 0:
        env_easy = NavEnv(render_mode=None, use_gazebo=False, difficulty="normal")
        env_easy.max_steps = args.max_steps

    device = torch.device("cuda" if torch.cuda.is_available() and args.device == "cuda" else "cpu")
    print(f"[dqn] device={device}")

    qnet = QNet(obs_dim=env_hard.observation_space.shape[0], act_dim=len(ACTION_TABLE)).to(device)
    tgt = QNet(obs_dim=env_hard.observation_space.shape[0], act_dim=len(ACTION_TABLE)).to(device)
    tgt.load_state_dict(qnet.state_dict())
    tgt.eval()

    opt = optim.Adam(qnet.parameters(), lr=args.lr)
    loss_fn = nn.SmoothL1Loss()
    buf = ReplayBuffer(args.replay_size)

    model_dir = os.path.join(os.path.dirname(__file__), "models")
    log_dir = os.path.join(os.path.dirname(__file__), "logs")
    os.makedirs(model_dir, exist_ok=True)
    os.makedirs(log_dir, exist_ok=True)

    root_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../../../"))
    tb_log_dir = args.tb_logdir or os.path.join(root_dir, "logs")
    os.makedirs(tb_log_dir, exist_ok=True)
    writer = SummaryWriter(log_dir=tb_log_dir)

    model_path = os.path.join(model_dir, args.model_name + ".pt")
    meta_path = os.path.join(model_dir, args.model_name + "_meta.npz")
    solved_path = os.path.join(log_dir, "dqn_solved_steps.jsonl")

    # Fresh run log file for solved trajectories.
    with open(solved_path, "w", encoding="utf-8"):
        pass

    step_count = 0
    best_success_window = -1.0
    success_hist: List[int] = []
    solved_count = 0

    for ep in range(1, args.episodes + 1):
        env = env_easy if (env_easy is not None and ep <= args.curriculum_episodes) else env_hard
        obs, _ = env.reset()
        done = False
        trunc = False
        ep_reward = 0.0
        ep_steps = 0
        trace = []
        last_loss = None

        while not (done or trunc):
            step_count += 1
            ep_steps += 1
            eps = eps_by_step(step_count, args.eps_start, args.eps_end, args.eps_decay_steps)
            a_idx = select_action(obs, qnet, eps, device)
            action = ACTION_TABLE[a_idx]

            nxt, rew, done, trunc, _ = env.step(action)
            ep_reward += rew

            # Record detailed step trace for solved-episode export.
            trace.append(
                {
                    "t": ep_steps,
                    "x": round(float(env.rx), 4),
                    "y": round(float(env.ry), 4),
                    "yaw": round(float(env.ryaw), 4),
                    "dist_to_goal": round(float(math.hypot(env.gx - env.rx, env.gy - env.ry)), 4),
                    "action_idx": int(a_idx),
                    "lin": round(float(action[0]), 3),
                    "ang": round(float(action[1]), 3),
                    "reward": round(float(rew), 4),
                }
            )

            buf.add(Transition(obs=obs, act=a_idx, rew=float(rew), nxt=nxt, done=float(done or trunc)))
            obs = nxt

            if len(buf) >= args.batch_size:
                batch = buf.sample(args.batch_size)
                b_obs = torch.tensor(np.array([b.obs for b in batch]), dtype=torch.float32, device=device)
                b_act = torch.tensor(np.array([b.act for b in batch]), dtype=torch.int64, device=device).unsqueeze(1)
                b_rew = torch.tensor(np.array([b.rew for b in batch]), dtype=torch.float32, device=device).unsqueeze(1)
                b_nxt = torch.tensor(np.array([b.nxt for b in batch]), dtype=torch.float32, device=device)
                b_done = torch.tensor(np.array([b.done for b in batch]), dtype=torch.float32, device=device).unsqueeze(1)

                q = qnet(b_obs).gather(1, b_act)
                with torch.no_grad():
                    nxt_q = tgt(b_nxt).max(dim=1, keepdim=True)[0]
                    y = b_rew + args.gamma * (1.0 - b_done) * nxt_q

                loss = loss_fn(q, y)
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(qnet.parameters(), 8.0)
                opt.step()
                last_loss = float(loss.item())

            if step_count % args.target_sync == 0:
                tgt.load_state_dict(qnet.state_dict())

        success = 1 if math.hypot(env.gx - env.rx, env.gy - env.ry) < 0.4 else 0
        success_hist.append(success)
        win = float(np.mean(success_hist[-50:])) if success_hist else 0.0

        writer.add_scalar("train/episode_reward", ep_reward, ep)
        writer.add_scalar("train/episode_steps", ep_steps, ep)
        writer.add_scalar("train/success", success, ep)
        writer.add_scalar("train/success50", win, ep)
        writer.add_scalar("train/epsilon", eps, ep)
        if last_loss is not None:
            writer.add_scalar("train/loss", last_loss, ep)

        if success:
            solved_count += 1
            row = {
                "episode": ep,
                "difficulty": env.difficulty,
                "start": [round(float(trace[0]["x"]), 4), round(float(trace[0]["y"]), 4)],
                "goal": [round(float(env.gx), 4), round(float(env.gy), 4)],
                "steps": ep_steps,
                "episode_reward": round(float(ep_reward), 4),
                "trace": trace,
            }
            with open(solved_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(row) + "\n")

        if ep % args.log_every == 0:
            print(
                f"[dqn] ep={ep:4d} reward={ep_reward:8.2f} steps={ep_steps:3d} "
                f"success={success} success50={win:5.2f} solved={solved_count} eps={eps:5.3f}"
            )

        if win > best_success_window:
            best_success_window = win
            torch.save(
                {
                    "qnet": qnet.state_dict(),
                    "action_table": ACTION_TABLE,
                    "obs_dim": env_hard.observation_space.shape[0],
                    "difficulty": args.difficulty,
                },
                model_path,
            )
            np.savez(
                meta_path,
                action_table=ACTION_TABLE,
                difficulty=np.array([args.difficulty]),
                best_success_window=np.array([best_success_window], dtype=np.float32),
            )

        if args.stop_after_solved > 0 and solved_count >= args.stop_after_solved:
            print(f"[dqn] early stop: solved trajectories reached {solved_count}")
            break

    writer.flush()
    writer.close()

    print("\n[dqn] training complete")
    print(f"[dqn] weights:      {model_path}")
    print(f"[dqn] solved steps: {solved_path}")
    print(f"[dqn] solved count: {solved_count}")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--episodes", type=int, default=500)
    p.add_argument("--difficulty", choices=["normal", "hard"], default="hard")
    p.add_argument("--max-steps", type=int, default=350)
    p.add_argument("--curriculum-episodes", type=int, default=120,
                   help="Only used when difficulty=hard. First N episodes train on normal map.")
    p.add_argument("--stop-after-solved", type=int, default=20,
                   help="Early stop when at least this many solved trajectories are logged.")
    p.add_argument("--gamma", type=float, default=0.99)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--replay-size", type=int, default=120000)
    p.add_argument("--target-sync", type=int, default=500)
    p.add_argument("--eps-start", type=float, default=1.0)
    p.add_argument("--eps-end", type=float, default=0.05)
    p.add_argument("--eps-decay-steps", type=int, default=120000)
    p.add_argument("--log-every", type=int, default=10)
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--model-name", default="dqn_nav_robot")
    p.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    p.add_argument("--tb-logdir", default=None,
                   help="TensorBoard log directory (default: workspace-root/logs)")
    return p.parse_args()


if __name__ == "__main__":
    train(parse_args())
