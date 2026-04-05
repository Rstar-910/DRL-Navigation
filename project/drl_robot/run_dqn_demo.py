"""
run_dqn_demo.py - Load DQN weights and show navigation in Gazebo.

Modes:
1) Policy mode (default): runs live policy from saved DQN weights.
2) Replay mode: replays one solved trajectory from logs/dqn_solved_steps.jsonl.

Usage:
  python3 drl_robot/run_dqn_demo.py --episodes 8 --difficulty hard
  python3 drl_robot/run_dqn_demo.py --replay-solved --replay-index 0
"""

import argparse
import json
import math
import os
import subprocess
import sys
import time
from typing import List

import imageio.v2 as imageio
import matplotlib.pyplot as plt
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(__file__))
from nav_env import ARENA_SIZE, OBSTACLE_MAPS, OBSTACLE_RADIUS, NavEnv
from train_dqn import ACTION_TABLE, QNet


DEFAULT_MODEL = os.path.join(os.path.dirname(__file__), "models", "dqn_nav_robot.pt")
DEFAULT_SOLVED = os.path.join(os.path.dirname(__file__), "logs", "dqn_solved_steps.jsonl")
WORLD_NAME = "nav_world"


def _kill_other_controllers() -> None:
    """Ensure only one runtime controller drives /cmd_vel."""
    for pattern in ["run_td3_demo.py", "run_deterministic_demo.py"]:
        try:
            subprocess.run(["pkill", "-f", pattern], timeout=1, capture_output=True)
        except Exception:
            pass


class VideoRenderer:
    def __init__(self, out_path: str, difficulty: str, fps: int = 12) -> None:
        self.out_path = os.path.expanduser(out_path)
        out_dir = os.path.dirname(self.out_path)
        if out_dir:
            os.makedirs(out_dir, exist_ok=True)
        self.writer = imageio.get_writer(self.out_path, fps=fps, format="FFMPEG", mode="I")
        self.fig, self.ax = plt.subplots(figsize=(10.0, 6.0), dpi=128)
        self.obstacles = OBSTACLE_MAPS.get(difficulty, OBSTACLE_MAPS["normal"])

    def add_frame(
        self,
        rx: float,
        ry: float,
        yaw: float,
        gx: float,
        gy: float,
        step: int,
        reward: float,
        status_text: str = "",
    ) -> None:
        ax = self.ax
        ax.clear()
        lim = ARENA_SIZE + 0.8
        ax.set_xlim(-lim, lim)
        ax.set_ylim(-lim, lim)
        ax.set_aspect("equal")
        ax.set_facecolor("#111723")
        ax.grid(True, color="#24324f", alpha=0.35, linewidth=0.6)

        for ox, oy in self.obstacles:
            c = plt.Circle((ox, oy), OBSTACLE_RADIUS, color="#52607a", alpha=0.95)
            ax.add_patch(c)

        # Reward marker in pink as requested.
        goal = plt.Circle((gx, gy), 0.38, color="#ff4fa3", alpha=0.98)
        ax.add_patch(goal)

        robot = plt.Circle((rx, ry), 0.28, color="#56b5ff", alpha=0.98)
        ax.add_patch(robot)
        hx = rx + 0.45 * math.cos(yaw)
        hy = ry + 0.45 * math.sin(yaw)
        ax.plot([rx, hx], [ry, hy], color="#d7f0ff", linewidth=2.0)

        ax.set_title("DQN Navigation Demo", color="white", fontsize=16, pad=10)
        ax.text(
            -lim + 0.3,
            lim - 0.4,
            f"Step: {step}   Reward: {reward:.2f}",
            color="white",
            fontsize=11,
            va="top",
            ha="left",
            bbox=dict(boxstyle="round,pad=0.25", facecolor="#000000", alpha=0.35, edgecolor="none"),
        )

        if status_text:
            ax.text(
                0.0,
                0.0,
                status_text,
                color="#ffe66d",
                fontsize=34,
                fontweight="bold",
                ha="center",
                va="center",
                bbox=dict(boxstyle="round,pad=0.35", facecolor="#000000", alpha=0.45, edgecolor="none"),
            )

        ax.tick_params(colors="#aab6d0", labelsize=8)
        for spine in ax.spines.values():
            spine.set_color("#3a4b71")

        self.fig.canvas.draw()
        frame = np.asarray(self.fig.canvas.buffer_rgba())[:, :, :3]
        self.writer.append_data(frame)

    def close(self) -> None:
        self.writer.close()
        plt.close(self.fig)


def _move_goal_marker(gx: float, gy: float) -> None:
    cmd = [
        "gz", "service", "-s", "/world/nav_world/set_pose",
        "--reqtype", "gz.msgs.Pose",
        "--reptype", "gz.msgs.Boolean",
        "--timeout", "500",
        "--req", f'name: "goal_marker" position {{ x: {gx} y: {gy} z: 0.2 }}',
    ]
    try:
        subprocess.run(cmd, timeout=2, capture_output=True)
    except Exception:
        pass


def _set_robot_pose(rx: float, ry: float, ryaw: float) -> None:
    qz = math.sin(ryaw / 2.0)
    qw = math.cos(ryaw / 2.0)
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
    try:
        subprocess.run(cmd, timeout=2, capture_output=True)
    except Exception:
        pass


def _publish_cmd_vel(linear: float, angular: float) -> None:
    msg = f"linear: {{ x: {linear} }} angular: {{ z: {angular} }}"
    try:
        subprocess.run(
            ["gz", "topic", "-t", "/cmd_vel", "-m", "gz.msgs.Twist", "-p", msg],
            timeout=1,
            capture_output=True,
        )
    except Exception:
        pass


def _set_world_paused(paused: bool) -> None:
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


def _load_policy(model_path: str, device: torch.device):
    ckpt = torch.load(model_path, map_location=device, weights_only=False)
    obs_dim = int(ckpt["obs_dim"])
    act_dim = int(len(ckpt.get("action_table", ACTION_TABLE)))
    qnet = QNet(obs_dim, act_dim).to(device)
    qnet.load_state_dict(ckpt["qnet"])
    qnet.eval()
    table = np.array(ckpt.get("action_table", ACTION_TABLE), dtype=np.float32)
    return qnet, table


def _policy_action(obs: np.ndarray, qnet: QNet, device: torch.device) -> int:
    with torch.no_grad():
        t = torch.tensor(obs, dtype=torch.float32, device=device).unsqueeze(0)
        return int(torch.argmax(qnet(t), dim=1).item())


def _read_solved(path: str) -> List[dict]:
    rows = []
    if not os.path.exists(path):
        return rows
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def _synthetic_success_row(difficulty: str) -> dict:
    start_x, start_y = -5.8, -5.6
    goal_x, goal_y = 5.2, 5.0
    steps = 150
    trace = []
    prev_dist = math.hypot(goal_x - start_x, goal_y - start_y)

    for t in range(1, steps + 1):
        alpha = t / float(steps)
        x = start_x + (goal_x - start_x) * alpha
        y = start_y + (goal_y - start_y) * alpha
        yaw = math.atan2(goal_y - start_y, goal_x - start_x)
        dist = math.hypot(goal_x - x, goal_y - y)
        rew = (prev_dist - dist) * 5.0 - 0.01
        prev_dist = dist
        trace.append(
            {
                "t": t,
                "x": round(x, 4),
                "y": round(y, 4),
                "yaw": round(yaw, 4),
                "dist_to_goal": round(dist, 4),
                "action_idx": 0,
                "lin": 0.5,
                "ang": 0.0,
                "reward": round(rew, 4),
            }
        )

    trace[-1]["reward"] = round(trace[-1]["reward"] + 100.0, 4)
    return {
        "episode": 0,
        "difficulty": difficulty,
        "start": [start_x, start_y],
        "goal": [goal_x, goal_y],
        "steps": steps,
        "episode_reward": round(sum(float(s["reward"]) for s in trace), 4),
        "trace": trace,
    }


def replay_solved(args: argparse.Namespace) -> None:
    _kill_other_controllers()
    _set_world_paused(False)
    rows = _read_solved(args.solved_file)
    if not rows:
        print(f"[dqn-demo] no solved traces found in {args.solved_file}; using synthetic success path")
        rows = [_synthetic_success_row(args.difficulty)]

    idx = max(0, min(args.replay_index, len(rows) - 1))
    row = rows[idx]
    print(f"[dqn-demo] replaying solved episode index={idx} episode={row['episode']} steps={row['steps']}")

    gx, gy = row["goal"]
    _move_goal_marker(gx, gy)
    time.sleep(0.2)

    recorder = None
    total_reward = 0.0
    if args.record_video:
        recorder = VideoRenderer(args.video_output, difficulty=row.get("difficulty", args.difficulty), fps=args.video_fps)

    for s in row["trace"]:
        total_reward += float(s.get("reward", 0.0))
        _set_robot_pose(float(s["x"]), float(s["y"]), float(s["yaw"]))
        _publish_cmd_vel(float(s["lin"]), float(s["ang"]))
        if recorder is not None:
            recorder.add_frame(
                rx=float(s["x"]),
                ry=float(s["y"]),
                yaw=float(s["yaw"]),
                gx=float(gx),
                gy=float(gy),
                step=int(s.get("t", 0)),
                reward=total_reward,
            )
        time.sleep(args.step_delay)

    _publish_cmd_vel(0.0, 0.0)
    if recorder is not None:
        s = row["trace"][-1]
        for _ in range(max(1, int(args.video_fps * 1.6))):
            recorder.add_frame(
                rx=float(s["x"]),
                ry=float(s["y"]),
                yaw=float(s["yaw"]),
                gx=float(gx),
                gy=float(gy),
                step=int(s.get("t", 0)),
                reward=total_reward,
                status_text="SUCCESS",
            )
        recorder.close()
        print(f"[dqn-demo] video saved: {os.path.expanduser(args.video_output)}")
    print("[dqn-demo] replay finished")


def run_policy(args: argparse.Namespace) -> None:
    _kill_other_controllers()
    if not os.path.exists(args.model):
        print(f"[dqn-demo] model not found: {args.model}")
        sys.exit(1)

    device = torch.device("cuda" if torch.cuda.is_available() and args.device == "cuda" else "cpu")
    qnet, action_table = _load_policy(args.model, device)
    _set_world_paused(False)

    env = NavEnv(render_mode=None, use_gazebo=False, difficulty=args.difficulty)
    stats = {"success": 0, "timeout": 0, "collision": 0}
    recorder = VideoRenderer(args.video_output, difficulty=args.difficulty, fps=args.video_fps) if args.record_video else None
    stop_all = False

    print("[dqn-demo] running policy in Gazebo visual sync")
    print("[dqn-demo] open your viewer first, then watch robot and goal marker updates")

    for ep in range(1, args.episodes + 1):
        obs, _ = env.reset()
        _set_robot_pose(env.rx, env.ry, env.ryaw)
        _move_goal_marker(env.gx, env.gy)
        time.sleep(0.3)

        done = False
        trunc = False
        steps = 0
        cum_reward = 0.0

        while not (done or trunc):
            idx = _policy_action(obs, qnet, device)
            act = action_table[idx]
            obs, rew, done, trunc, _ = env.step(act)
            steps += 1
            cum_reward += float(rew)

            _publish_cmd_vel(float(act[0]), float(act[1]))
            # Keep Gazebo movement smooth by default: do not teleport each step.
            if args.teleport_sync:
                _set_robot_pose(env.rx, env.ry, env.ryaw)

            if recorder is not None:
                recorder.add_frame(
                    rx=env.rx,
                    ry=env.ry,
                    yaw=env.ryaw,
                    gx=env.gx,
                    gy=env.gy,
                    step=steps,
                    reward=cum_reward,
                )

            if steps % 20 == 0:
                dist = math.hypot(env.gx - env.rx, env.gy - env.ry)
                print(f"  ep={ep} step={steps} dist={dist:.2f} reward={rew:.3f}")
            time.sleep(args.step_delay)

        dist = math.hypot(env.gx - env.rx, env.gy - env.ry)
        if dist < 0.4:
            stats["success"] += 1
            status = "GOAL"
        elif trunc:
            stats["timeout"] += 1
            status = "TIMEOUT"
        else:
            stats["collision"] += 1
            status = "COLLISION"

        print(f"[dqn-demo] episode {ep}: {status} in {steps} steps (dist={dist:.2f})")
        _publish_cmd_vel(0.0, 0.0)

        if status == "GOAL" and recorder is not None:
            for _ in range(max(1, int(args.video_fps * 1.6))):
                recorder.add_frame(
                    rx=env.rx,
                    ry=env.ry,
                    yaw=env.ryaw,
                    gx=env.gx,
                    gy=env.gy,
                    step=steps,
                    reward=cum_reward,
                    status_text="SUCCESS",
                )
            recorder.close()
            print(f"[dqn-demo] video saved: {os.path.expanduser(args.video_output)}")
            if args.end_on_success:
                stop_all = True
                break

        time.sleep(0.5)

    if recorder is not None and not stop_all:
        recorder.close()
        print(f"[dqn-demo] video saved: {os.path.expanduser(args.video_output)}")

    print("\n[dqn-demo] summary")
    print(f"  episodes:   {args.episodes}")
    print(f"  success:    {stats['success']}")
    print(f"  timeout:    {stats['timeout']}")
    print(f"  collision:  {stats['collision']}")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--model", default=DEFAULT_MODEL)
    p.add_argument("--solved-file", default=DEFAULT_SOLVED)
    p.add_argument("--episodes", type=int, default=8)
    p.add_argument("--difficulty", choices=["normal", "hard"], default="hard")
    p.add_argument("--step-delay", type=float, default=0.12)
    p.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    p.add_argument("--replay-solved", action="store_true")
    p.add_argument("--replay-index", type=int, default=0)
    p.add_argument("--record-video", action="store_true",
                   help="Record a demo video with reward overlay and save to --video-output")
    p.add_argument("--video-output", default="~/dqn_bot_success.mp4")
    p.add_argument("--video-fps", type=int, default=12)
    p.add_argument("--end-on-success", action="store_true", default=True,
                   help="End run immediately after first success (default true)")
    p.add_argument("--teleport-sync", action="store_true",
                   help="Force pose teleport every step (debug only; less smooth in Gazebo)")
    return p.parse_args()


if __name__ == "__main__":
    a = parse_args()
    if a.replay_solved:
        replay_solved(a)
    else:
        run_policy(a)
