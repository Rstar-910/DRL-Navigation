import json
import math
import os

from stable_baselines3 import TD3

from nav_env import NavEnv


def run_case(model, case):
    sx, sy, syaw, gx, gy = case
    env = NavEnv(
        render_mode=None,
        use_gazebo=False,
        difficulty="normal",
        random_reset=False,
        fixed_start=(sx, sy, syaw),
        fixed_goal=(gx, gy),
        sim_dt=0.08,
        max_lin_vel=0.25,
        max_ang_vel=0.6,
        max_steps=700,
    )
    obs, _ = env.reset()
    done = False
    trunc = False
    steps = 0

    while not (done or trunc):
        action, _ = model.predict(obs, deterministic=True)
        obs, _, done, trunc, _ = env.step(action)
        steps += 1

    dist = math.hypot(env.gx - env.rx, env.gy - env.ry)
    row = {
        "start": [sx, sy, syaw],
        "goal": [gx, gy],
        "steps": steps,
        "done": bool(done),
        "trunc": bool(trunc),
        "final_dist": dist,
        "success": dist < 0.4,
    }
    env.close()
    return row


def main():
    model = TD3.load("project/drl_robot/models/td3_nav_active_slam_solution")
    cases = [
        (-5.8, -5.8, 0.0, -2.5, -5.8),
        (-5.8, -5.8, 0.0, -1.5, -4.8),
        (-5.2, -5.2, 0.0, -1.8, -5.2),
        (-4.8, -4.8, 0.0, -1.2, -4.2),
        (-4.5, -2.0, 0.0, -1.0, -1.5),
        (-3.5, -3.0, 0.0, 0.0, -2.5),
        (-2.0, -4.5, 0.0, 1.0, -3.5),
        (-5.0, 3.0, 0.0, -1.0, 3.5),
        (-3.0, 4.0, 0.0, 1.0, 4.5),
    ]

    result = {"found": False, "trials": []}
    for case in cases:
        try:
            row = run_case(model, case)
        except ValueError as exc:
            sx, sy, syaw, gx, gy = case
            row = {
                "start": [sx, sy, syaw],
                "goal": [gx, gy],
                "error": str(exc),
                "success": False,
            }
        result["trials"].append(row)
        if row.get("success"):
            result["found"] = True
            result["solution"] = row
            break

    out = "project/drl_robot/logs/td3_solution_case.json"
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)

    print("found=", result["found"])
    if result["found"]:
        s = result["solution"]
        print("solution_start=", s["start"])
        print("solution_goal=", s["goal"])
        print("solution_steps=", s["steps"])
        print("final_dist=", round(s["final_dist"], 3))


if __name__ == "__main__":
    main()
