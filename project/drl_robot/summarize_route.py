import json
import math
import sys


def main(path: str) -> None:
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)

    start = data.get("start")
    goal = data.get("goal")
    trace = data.get("trace", [])

    if not trace:
        print("steps=0")
        print("goal_reached=False")
        return

    last = trace[-1]
    lx = float(last.get("x", 0.0))
    ly = float(last.get("y", 0.0))
    gx = float(goal[0]) if goal else 0.0
    gy = float(goal[1]) if goal else 0.0
    final_dist = math.hypot(gx - lx, gy - ly)
    goal_reached = final_dist < 0.4

    print("start=", start)
    print("goal=", goal)
    print("steps=", int(last.get("step", len(trace))))
    print("done=", bool(last.get("done", False)))
    print("trunc=", bool(last.get("trunc", False)))
    print("final_dist=", round(final_dist, 3))
    print("goal_reached=", goal_reached)


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("Usage: summarize_route.py <route_json_path>")
    main(sys.argv[1])
