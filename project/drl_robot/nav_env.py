"""
nav_env.py — Gymnasium environment for mobile robot navigation in Gazebo Harmonic.

Observation (16-D):
  [0]   dx to goal (normalized by arena_size)
  [1]   dy to goal (normalized)
  [2]   distance to goal (normalized)
  [3]   yaw error to goal (rad / pi)
  [4-15] 12 simulated lidar rays (normalized 0-1, 1=clear 5m, 0=obstacle at 0m)

Action (2-D continuous):
  [0]  linear velocity  [-0.5, 0.5] m/s
  [1]  angular velocity [-1.0, 1.0] rad/s

Reward:
  Dense shaping: Δ(prev_dist - curr_dist) * 5   (approach reward)
  Goal bonus:   +100  when dist < 0.4 m
  Collision:    -50   when dist to obstacle < 0.25 m or out of bounds
  Time step:    -0.01 (small penalty per step)

Episode ends when:
  - Goal reached (dist < 0.4 m)
  - Collision (dist to obstacle < 0.25 m)
  - Out of bounds (|x| or |y| > 7.5 m)
  - Max 500 steps exceeded

Note: This environment drives Gazebo via gz-transport Python bindings
      (gz.transport / gz.msgs). It spawns a headless gz-sim process
      for training, or connects to an existing GUI process for demo.
"""

import math
import time
import subprocess
import os
import signal
import numpy as np
import gymnasium as gym
from gymnasium import spaces

# Obstacle positions (static, matching the standard SDF world)
OBSTACLES = [
    (2.0,  3.0),
    (-3.0, 2.0),
    (4.0, -2.0),
    (-1.0, -4.0),
    (-5.0, -1.0),
]
HARD_OBSTACLES = [
    (-5.8,  4.8), (-4.6,  3.1), (-3.4,  1.3),
    (-2.2, -0.2), (-1.0, -1.8), ( 0.2, -3.4),
    ( 1.6, -5.0),
    (-4.8, -4.2), (-2.8, -2.6), (-0.8, -1.0),
    ( 1.2,  0.6), ( 3.2,  2.1), ( 5.2,  3.6),
    ( 4.2, -2.2), ( 2.4, -3.8),
]
OBSTACLE_MAPS = {
    "normal": OBSTACLES,
    "hard": HARD_OBSTACLES,
}
OBSTACLE_RADIUS = 0.65   # safe clearance radius
ARENA_SIZE = 7.0          # x, y in [-ARENA_SIZE, ARENA_SIZE]
MAX_DIST   = ARENA_SIZE * 1.42  # max diagonal across arena (for obs normalization)
ROBOT_RADIUS = 0.3
MAX_LIDAR_RANGE = 5.0
N_LIDAR = 12              # simulated lidar rays (30° apart)


def _ray_dist(rx, ry, angle, obstacles, walls=ARENA_SIZE):
    """Cast a single lidar ray and return nearest hit distance."""
    dx = math.cos(angle)
    dy = math.sin(angle)
    min_d = MAX_LIDAR_RANGE

    # Check arena walls
    for t in [
        (walls - rx) / (dx + 1e-9),
        (-walls - rx) / (dx + 1e-9),
        (walls - ry) / (dy + 1e-9),
        (-walls - ry) / (dy + 1e-9),
    ]:
        if 0 < t < min_d:
            min_d = t

    # Check obstacles (approximate as circles)
    for ox, oy in obstacles:
        fx, fy = ox - rx, oy - ry
        proj = fx * dx + fy * dy
        if proj < 0:
            continue
        perp = abs(fx * dy - fy * dx)
        if perp < OBSTACLE_RADIUS:
            hit = proj - math.sqrt(max(0, OBSTACLE_RADIUS**2 - perp**2))
            if 0 < hit < min_d:
                min_d = hit

    return min_d


def _simulate_lidar(rx, ry, yaw, obstacles):
    """Return 12 normalized lidar readings for the robot at (rx, ry, yaw)."""
    rays = []
    for i in range(N_LIDAR):
        angle = yaw + i * (2 * math.pi / N_LIDAR)
        d = _ray_dist(rx, ry, angle, obstacles)
        rays.append(d / MAX_LIDAR_RANGE)
    return np.array(rays, dtype=np.float32)


def _robot_in_collision(rx, ry, obstacles):
    """Return True if robot overlaps any obstacle or wall."""
    if abs(rx) > ARENA_SIZE - ROBOT_RADIUS or abs(ry) > ARENA_SIZE - ROBOT_RADIUS:
        return True
    for ox, oy in obstacles:
        if math.hypot(rx - ox, ry - oy) < OBSTACLE_RADIUS + ROBOT_RADIUS:
            return True
    return False


class NavEnv(gym.Env):
    """Gymnasium environment for Diff-drive robot navigation in Gazebo."""

    metadata = {"render_modes": ["human"], "render_fps": 10}

    def __init__(
        self,
        render_mode=None,
        use_gazebo=False,
        gz_display=":1",
        difficulty="normal",
        random_reset=True,
        fixed_start=None,
        fixed_goal=None,
        sim_dt=0.1,
        max_lin_vel=0.5,
        max_ang_vel=1.0,
    ):
        super().__init__()
        self.render_mode = render_mode
        self.use_gazebo = use_gazebo
        self.gz_display = gz_display
        self.difficulty = difficulty
        self.obstacles = OBSTACLE_MAPS.get(difficulty, OBSTACLES)
        self.random_reset = random_reset
        self.fixed_start = fixed_start
        self.fixed_goal = fixed_goal
        self.sim_dt = float(sim_dt)
        self.max_lin_vel = float(max_lin_vel)
        self.max_ang_vel = float(max_ang_vel)

        # Observation and action spaces
        self.observation_space = spaces.Box(
            low=-1.0, high=1.0, shape=(16,), dtype=np.float32
        )
        self.action_space = spaces.Box(
            low=np.array([-self.max_lin_vel, -self.max_ang_vel], dtype=np.float32),
            high=np.array([self.max_lin_vel, self.max_ang_vel], dtype=np.float32),
        )

        # Internal state
        self.rx = self.ry = self.ryaw = 0.0
        self.gx = self.gy = 5.0
        self.prev_dist = 0.0
        self.step_count = 0
        self.max_steps = 500
        self._gz_proc = None

        # Gazebo integration (lazy bindings)
        self._gz_node = None
        self._cmd_pub = None
        self._pose_sub = None
        self._latest_pose = None

        if use_gazebo:
            self._start_gazebo()
            self._setup_gz_transport()

    # ------------------------------------------------------------------
    # Gazebo process management
    # ------------------------------------------------------------------
    def _start_gazebo(self):
        world = os.path.join(os.path.dirname(__file__), "world", "nav_world.sdf")
        env = os.environ.copy()
        env["GZ_VERSION"] = "harmonic"

        if self.render_mode == "human":
            env["DISPLAY"] = self.gz_display
            cmd = ["gz", "sim", world]
        else:
            # Headless — server only
            cmd = ["gz", "sim", "-s", world]

        print(f"[NavEnv] Starting Gazebo: {' '.join(cmd)}")
        self._gz_proc = subprocess.Popen(
            cmd, env=env,
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL
        )
        time.sleep(4)  # wait for world to load

    def _setup_gz_transport(self):
        """Initialise gz-transport publisher for /cmd_vel."""
        try:
            import gz.transport13 as transport
            import gz.msgs10.twist_pb2 as twist_pb2
            self._gz_node = transport.Node()
            self._cmd_pub = self._gz_node.advertise("/cmd_vel", twist_pb2.Twist)
            self._twist_pb2 = twist_pb2
            print("[NavEnv] gz-transport ready.")
        except ImportError:
            print("[NavEnv] WARNING: gz.transport not available; using simulation-only mode.")
            self._gz_node = None

    def _publish_cmd_vel(self, linear, angular):
        if self._gz_node and self._cmd_pub:
            msg = self._twist_pb2.Twist()
            msg.linear.x = float(linear)
            msg.angular.z = float(angular)
            self._cmd_pub.publish(msg)

    # ------------------------------------------------------------------
    # Gymnasium API
    # ------------------------------------------------------------------
    def _get_obs(self):
        dx = np.clip((self.gx - self.rx) / MAX_DIST, -1, 1)
        dy = np.clip((self.gy - self.ry) / MAX_DIST, -1, 1)
        dist = np.clip(math.hypot(self.gx - self.rx, self.gy - self.ry) / MAX_DIST, 0, 1)
        angle_to_goal = math.atan2(self.gy - self.ry, self.gx - self.rx)
        yaw_err = (angle_to_goal - self.ryaw + math.pi) % (2 * math.pi) - math.pi
        yaw_err /= math.pi

        lidar = _simulate_lidar(self.rx, self.ry, self.ryaw, self.obstacles)
        obs = np.array([dx, dy, dist, yaw_err], dtype=np.float32)
        return np.clip(np.concatenate([obs, lidar]), -1, 1)


    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        rng = self.np_random

        if not self.random_reset and self.fixed_start is not None and self.fixed_goal is not None:
            self.rx = float(self.fixed_start[0])
            self.ry = float(self.fixed_start[1])
            self.ryaw = float(self.fixed_start[2])
            self.gx = float(self.fixed_goal[0])
            self.gy = float(self.fixed_goal[1])
            if _robot_in_collision(self.rx, self.ry, self.obstacles):
                raise ValueError(
                    f"Invalid fixed_start=({self.rx:.2f}, {self.ry:.2f}): in collision or out of bounds"
                )
            if _robot_in_collision(self.gx, self.gy, self.obstacles):
                raise ValueError(
                    f"Invalid fixed_goal=({self.gx:.2f}, {self.gy:.2f}): in collision or out of bounds"
                )
            if math.hypot(self.gx - self.rx, self.gy - self.ry) < 2.0:
                raise ValueError("Invalid fixed start/goal: distance must be >= 2.0m")
        else:
            # Randomise robot start — away from walls and obstacles
            while True:
                self.rx = rng.uniform(-6.0, 6.0)
                self.ry = rng.uniform(-6.0, 6.0)
                if not _robot_in_collision(self.rx, self.ry, self.obstacles):
                    break
            self.ryaw = rng.uniform(-math.pi, math.pi)

            while True:
                self.gx = rng.uniform(-5.5, 5.5)
                self.gy = rng.uniform(-5.5, 5.5)
                if (not _robot_in_collision(self.gx, self.gy, self.obstacles)
                        and 2.0 < math.hypot(self.gx - self.rx, self.gy - self.ry) < 9.0):
                    break


        self.prev_dist = math.hypot(self.gx - self.rx, self.gy - self.ry)
        self.step_count = 0
        return self._get_obs(), {}

    def step(self, action):
        lin = float(np.clip(action[0], -self.max_lin_vel, self.max_lin_vel))
        ang = float(np.clip(action[1], -self.max_ang_vel, self.max_ang_vel))

        # Simulate kinematic update
        dt = self.sim_dt
        self.ryaw += ang * dt
        self.ryaw = (self.ryaw + math.pi) % (2 * math.pi) - math.pi
        self.rx += lin * math.cos(self.ryaw) * dt
        self.ry += lin * math.sin(self.ryaw) * dt

        # Clamp to arena
        self.rx = np.clip(self.rx, -ARENA_SIZE, ARENA_SIZE)
        self.ry = np.clip(self.ry, -ARENA_SIZE, ARENA_SIZE)

        # Optionally publish to real Gazebo
        if self.use_gazebo and self._gz_node:
            self._publish_cmd_vel(lin, ang)

        curr_dist = math.hypot(self.gx - self.rx, self.gy - self.ry)
        self.step_count += 1

        # Reward
        reward = (self.prev_dist - curr_dist) * 5.0  # approach shaping
        reward -= 0.01                                # time penalty
        terminated = False

        if curr_dist < 0.4:
            reward += 100.0
            terminated = True
        elif _robot_in_collision(self.rx, self.ry, self.obstacles):
            reward -= 50.0
            terminated = True

        truncated = self.step_count >= self.max_steps
        self.prev_dist = curr_dist
        return self._get_obs(), reward, terminated, truncated, {}

    def close(self):
        if self._gz_proc and self._gz_proc.poll() is None:
            os.killpg(os.getpgid(self._gz_proc.pid), signal.SIGTERM)
            self._gz_proc.wait()
