"""
ga_path_planner.py

Genetic algorithm path planning for the navigation world.
It searches a collision-free waypoint path from start to goal, saves it as JSON,
and can replay it in Gazebo.

Usage examples:
  python3 project/drl_robot/ga_path_planner.py --difficulty normal
  python3 project/drl_robot/ga_path_planner.py --difficulty hard --replay-gazebo
"""

import argparse
import json
import math
import os
import random
import subprocess
import time
from typing import List, Sequence, Tuple

import numpy as np

from nav_env import ARENA_SIZE, OBSTACLE_MAPS, OBSTACLE_RADIUS, ROBOT_RADIUS


WORLD_NAME = "nav_world"

# Axis-aligned maze wall rectangles from nav_world.sdf (normal map).
# Format: (cx, cy, size_x, size_y)
NORMAL_WALL_RECTS = [
    (-2.5, 0.6, 0.2, 6.2),
    (2.4, -0.8, 0.2, 5.5),
    (0.2, 3.3, 5.8, 0.2),
    (-0.6, -3.0, 6.2, 0.2),
]

HARD_WALL_RECTS = []

WALL_RECTS = {
    "normal": NORMAL_WALL_RECTS,
    "hard": HARD_WALL_RECTS,
}


def _parse_start(s: str) -> Tuple[float, float]:
    vals = [float(x.strip()) for x in s.split(",")]
    if len(vals) != 2:
        raise ValueError("--start must be 'x,y'")
    return float(vals[0]), float(vals[1])


def _parse_goal(s: str) -> Tuple[float, float]:
    vals = [float(x.strip()) for x in s.split(",")]
    if len(vals) != 2:
        raise ValueError("--goal must be 'x,y'")
    return float(vals[0]), float(vals[1])


def _point_hits_rect(x: float, y: float, rect: Tuple[float, float, float, float], inflate: float) -> bool:
    cx, cy, sx, sy = rect
    hx = 0.5 * sx + inflate
    hy = 0.5 * sy + inflate
    return (cx - hx) <= x <= (cx + hx) and (cy - hy) <= y <= (cy + hy)


def _point_in_collision(
    x: float,
    y: float,
    obstacles: Sequence[Tuple[float, float]],
    wall_rects: Sequence[Tuple[float, float, float, float]],
) -> bool:
    margin = OBSTACLE_RADIUS + ROBOT_RADIUS
    if abs(x) > ARENA_SIZE - ROBOT_RADIUS or abs(y) > ARENA_SIZE - ROBOT_RADIUS:
        return True
    for ox, oy in obstacles:
        if math.hypot(x - ox, y - oy) < margin:
            return True
    # Inflate wall rectangles by robot radius for conservative planning.
    for rect in wall_rects:
        if _point_hits_rect(x, y, rect, inflate=ROBOT_RADIUS):
            return True
    return False


def _segment_collision(
    p1: Tuple[float, float],
    p2: Tuple[float, float],
    obstacles: Sequence[Tuple[float, float]],
    wall_rects: Sequence[Tuple[float, float, float, float]],
    step: float = 0.05,
) -> bool:
    dx = p2[0] - p1[0]
    dy = p2[1] - p1[1]
    length = math.hypot(dx, dy)
    n = max(2, int(length / step))
    for i in range(n + 1):
        t = i / float(n)
        x = p1[0] + t * dx
        y = p1[1] + t * dy
        if _point_in_collision(x, y, obstacles, wall_rects):
            return True
    return False


def _path_length(path: Sequence[Tuple[float, float]]) -> float:
    total = 0.0
    for i in range(len(path) - 1):
        total += math.hypot(path[i + 1][0] - path[i][0], path[i + 1][1] - path[i][1])
    return total


def _smoothness_penalty(path: Sequence[Tuple[float, float]]) -> float:
    pen = 0.0
    for i in range(1, len(path) - 1):
        a = np.array(path[i - 1])
        b = np.array(path[i])
        c = np.array(path[i + 1])
        v1 = b - a
        v2 = c - b
        n1 = np.linalg.norm(v1)
        n2 = np.linalg.norm(v2)
        if n1 < 1e-6 or n2 < 1e-6:
            continue
        cosang = float(np.clip(np.dot(v1, v2) / (n1 * n2), -1.0, 1.0))
        ang = math.acos(cosang)
        pen += ang * ang
    return pen


def _fitness(
    path: Sequence[Tuple[float, float]],
    obstacles: Sequence[Tuple[float, float]],
    wall_rects: Sequence[Tuple[float, float, float, float]],
) -> Tuple[float, bool, int]:
    collisions = 0
    for i in range(len(path) - 1):
        if _segment_collision(path[i], path[i + 1], obstacles, wall_rects):
            collisions += 1

    length = _path_length(path)
    smooth = _smoothness_penalty(path)
    collision_free = collisions == 0
    collision_pen = 1000.0 * collisions

    score = length + 0.6 * smooth + collision_pen
    return score, collision_free, collisions


def _random_waypoints(
    n_wp: int,
    obstacles: Sequence[Tuple[float, float]],
    wall_rects: Sequence[Tuple[float, float, float, float]],
) -> List[Tuple[float, float]]:
    out = []
    tries = 0
    while len(out) < n_wp and tries < 10_000:
        x = random.uniform(-6.2, 6.2)
        y = random.uniform(-6.2, 6.2)
        if not _point_in_collision(x, y, obstacles, wall_rects):
            out.append((x, y))
        tries += 1
    if len(out) < n_wp:
        # Fallback with potentially tight points; GA can mutate later.
        while len(out) < n_wp:
            out.append((random.uniform(-5.0, 5.0), random.uniform(-5.0, 5.0)))
    return out


def _mutate(
    waypoints: List[Tuple[float, float]],
    obstacles: Sequence[Tuple[float, float]],
    wall_rects: Sequence[Tuple[float, float, float, float]],
    sigma: float,
    mutate_prob: float,
) -> List[Tuple[float, float]]:
    child = []
    for x, y in waypoints:
        if random.random() < mutate_prob:
            nx = float(np.clip(x + np.random.normal(0, sigma), -6.5, 6.5))
            ny = float(np.clip(y + np.random.normal(0, sigma), -6.5, 6.5))
            if not _point_in_collision(nx, ny, obstacles, wall_rects):
                child.append((nx, ny))
            else:
                child.append((x, y))
        else:
            child.append((x, y))
    return child


def _crossover(a: List[Tuple[float, float]], b: List[Tuple[float, float]]) -> List[Tuple[float, float]]:
    if len(a) != len(b):
        raise ValueError("Parents must have same waypoint count")
    if len(a) < 2:
        return a[:]
    cut = random.randint(1, len(a) - 1)
    return a[:cut] + b[cut:]


def _elitist_select(scored, keep: int):
    scored.sort(key=lambda x: x[0])
    return scored[:keep]


def _set_world_paused(paused: bool) -> None:
    try:
        subprocess.run(
            [
                "gz", "service", "-s", f"/world/{WORLD_NAME}/control",
                "--reqtype", "gz.msgs.WorldControl",
                "--reptype", "gz.msgs.Boolean",
                "--timeout", "1000",
                "--req", f"pause: {'true' if paused else 'false'}",
            ],
            timeout=2,
            capture_output=True,
        )
    except Exception:
        pass


def _set_robot_pose(x: float, y: float, yaw: float) -> None:
    qz = math.sin(yaw / 2.0)
    qw = math.cos(yaw / 2.0)
    try:
        subprocess.run(
            [
                "gz", "service", "-s", f"/world/{WORLD_NAME}/set_pose",
                "--reqtype", "gz.msgs.Pose",
                "--reptype", "gz.msgs.Boolean",
                "--timeout", "500",
                "--req",
                (
                    f'name: "diff_drive_robot" '
                    f'position {{ x: {x} y: {y} z: 0.1 }} '
                    f'orientation {{ z: {qz} w: {qw} }}'
                ),
            ],
            timeout=2,
            capture_output=True,
        )
    except Exception:
        pass


def _move_goal_marker(gx: float, gy: float) -> None:
    try:
        subprocess.run(
            [
                "gz", "service", "-s", f"/world/{WORLD_NAME}/set_pose",
                "--reqtype", "gz.msgs.Pose",
                "--reptype", "gz.msgs.Boolean",
                "--timeout", "500",
                "--req",
                f'name: "goal_marker" position {{ x: {gx} y: {gy} z: 0.2 }}',
            ],
            timeout=2,
            capture_output=True,
        )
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


def _replay_path(path: Sequence[Tuple[float, float]], step_delay: float, interp_step: float) -> None:
    if len(path) < 2:
        print("[ga] path too short to replay")
        return

    _set_world_paused(False)
    sx, sy = path[0]
    yaw0 = math.atan2(path[1][1] - sy, path[1][0] - sx)
    _set_robot_pose(sx, sy, yaw0)
    _move_goal_marker(path[-1][0], path[-1][1])
    time.sleep(0.4)

    for i in range(len(path) - 1):
        x1, y1 = path[i]
        x2, y2 = path[i + 1]
        dx = x2 - x1
        dy = y2 - y1
        seg_len = math.hypot(dx, dy)
        yaw = math.atan2(dy, dx)
        n = max(2, int(seg_len / max(0.05, interp_step)))
        for j in range(1, n + 1):
            t = j / float(n)
            x = x1 + t * dx
            y = y1 + t * dy
            _set_robot_pose(x, y, yaw)
            _publish_cmd_vel(0.15, 0.0)
            time.sleep(step_delay)

    _publish_cmd_vel(0.0, 0.0)
    print("[ga] Gazebo replay complete")


def _path_to_serializable(path: Sequence[Tuple[float, float]]) -> List[List[float]]:
    return [[float(x), float(y)] for x, y in path]


def run_ga(args: argparse.Namespace):
    random.seed(args.seed)
    np.random.seed(args.seed)

    obstacles = OBSTACLE_MAPS[args.difficulty]
    wall_rects = WALL_RECTS.get(args.difficulty, [])
    start = _parse_start(args.start)
    goal = _parse_goal(args.goal)

    if _point_in_collision(start[0], start[1], obstacles, wall_rects):
        raise ValueError("Start pose is in collision/out of bounds")
    if _point_in_collision(goal[0], goal[1], obstacles, wall_rects):
        raise ValueError("Goal pose is in collision/out of bounds")

    pop: List[List[Tuple[float, float]]] = [
        _random_waypoints(args.waypoints, obstacles, wall_rects) for _ in range(args.population)
    ]

    best_path = None
    best_fit = float("inf")
    best_collisions = 999

    for gen in range(1, args.generations + 1):
        scored = []
        for wp in pop:
            path = [start] + wp + [goal]
            fit, free, collisions = _fitness(path, obstacles, wall_rects)
            scored.append((fit, wp, free, collisions))

            if fit < best_fit:
                best_fit = fit
                best_path = path
                best_collisions = collisions

        scored.sort(key=lambda x: x[0])
        top_fit, top_wp, top_free, top_coll = scored[0]
        if gen % 20 == 0 or top_free:
            print(
                f"[ga] gen={gen:4d} best_fit={top_fit:.2f} collisions={top_coll} free={top_free}"
            )

        if top_free and top_fit < args.success_fitness:
            best_path = [start] + top_wp + [goal]
            best_fit = top_fit
            best_collisions = 0
            print(f"[ga] success at generation {gen} with fitness {top_fit:.2f}")
            break

        elite_n = max(2, int(args.elite_frac * args.population))
        elites = _elitist_select(scored, elite_n)
        next_pop = [e[1][:] for e in elites]

        while len(next_pop) < args.population:
            pa = random.choice(elites)[1]
            pb = random.choice(elites)[1]
            child = _crossover(pa, pb)
            child = _mutate(
                child,
                obstacles=obstacles,
                wall_rects=wall_rects,
                sigma=args.mutation_sigma,
                mutate_prob=args.mutation_prob,
            )
            next_pop.append(child)

        pop = next_pop

    if best_path is None:
        raise RuntimeError("GA failed to produce any path")

    # Enforce strict collision-free path output.
    final_fit, final_free, final_collisions = _fitness(best_path, obstacles, wall_rects)
    if not final_free:
        raise RuntimeError(
            "GA did not find a collision-free path (including maze walls). "
            "Increase --generations/--population or change start/goal."
        )

    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    payload = {
        "difficulty": args.difficulty,
        "start": [start[0], start[1]],
        "goal": [goal[0], goal[1]],
        "fitness": float(final_fit),
        "collision_segments": int(final_collisions),
        "waypoints": int(args.waypoints),
        "path": _path_to_serializable(best_path),
    }
    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    print(f"[ga] saved path -> {args.output}")
    print(f"[ga] best fitness={final_fit:.2f} collision_segments={final_collisions}")

    if args.replay_gazebo:
        print("[ga] replaying saved path in Gazebo...")
        _replay_path(best_path, step_delay=args.step_delay, interp_step=args.interp_step)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--difficulty", choices=["normal", "hard"], default="normal")
    p.add_argument("--start", default="-5.8,-5.8")
    p.add_argument("--goal", default="5.8,5.8")
    p.add_argument("--population", type=int, default=120)
    p.add_argument("--generations", type=int, default=500)
    p.add_argument("--waypoints", type=int, default=8)
    p.add_argument("--elite-frac", type=float, default=0.20)
    p.add_argument("--mutation-prob", type=float, default=0.35)
    p.add_argument("--mutation-sigma", type=float, default=0.45)
    p.add_argument("--success-fitness", type=float, default=28.0)
    p.add_argument("--seed", type=int, default=7)
    p.add_argument(
        "--output",
        default=os.path.join(os.path.dirname(__file__), "logs", "ga_best_path.json"),
    )
    p.add_argument("--replay-gazebo", action="store_true")
    p.add_argument("--step-delay", type=float, default=0.03)
    p.add_argument("--interp-step", type=float, default=0.12)
    args = p.parse_args()

    run_ga(args)


if __name__ == "__main__":
    main()
