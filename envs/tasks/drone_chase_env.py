"""Gymnasium environment for chasing a second, physically-simulated drone.

Unlike :class:`DroneTargetEnv` (kinematic Dubins target), here the target is a
real QuadX drone with identical physics that flies a non-self-intersecting
waypoint plan (see :mod:`envs.targets.waypoint_plan`) using velocity control.
The pursuer (the agent) must intercept it.

Observation (Dict):
    depth: (H, W, 1) float32 — pursuer's depth camera (the target drone is a
        physical body, so it is actually visible in the image).
    state: (15,) = pursuer pos (3) + pursuer vel (3) + wind (3)
                   + target relative pos (3) + target velocity (3).

Action: (3,) desired velocity in [-1, 1] for the pursuer.
"""

from __future__ import annotations

from typing import Any

import gymnasium
import numpy as np

from envs.core.config import EnvConfig
from envs.core.wind_model import OUWindModel
from envs.backends.pyflyt_chase_backend import PyFlytChaseBackend
from envs.targets.waypoint_plan import WaypointPlan

_REWARD_TIME_PENALTY = -0.01
_STATE_DIM = 15


class DroneChaseEnv(gymnasium.Env):
    """Pursue a second drone that flies a non-crossing waypoint route."""

    metadata = {"render_modes": ["human"]}

    def __init__(
        self,
        config: EnvConfig | None = None,
        config_path: str | None = None,
        backend: PyFlytChaseBackend | None = None,
        render_mode: str | None = None,
    ) -> None:
        super().__init__()
        if config is not None:
            self.config = config
        elif config_path is not None:
            self.config = EnvConfig.from_yaml(config_path)
        else:
            self.config = EnvConfig()
        if getattr(self.config, "backend", "pyflyt").lower() != "pyflyt":
            raise ValueError("DroneChaseEnv only supports the PyFlyt backend.")
        self.backend = backend or PyFlytChaseBackend(
            image_width=self.config.image_width,
            image_height=self.config.image_height,
            agent_hz=self.config.agent_hz,
            render=(render_mode == "human"),
            drone_model=self.config.drone_model,
        )

        obs_spaces = {
            "state": gymnasium.spaces.Box(-np.inf, np.inf, shape=(_STATE_DIM,), dtype=np.float32),
        }
        if self.config.observe_depth:
            obs_spaces["depth"] = gymnasium.spaces.Box(
                0.0, 100.0,
                shape=(self.config.image_height, self.config.image_width, 1),
                dtype=np.float32,
            )
        self.observation_space = gymnasium.spaces.Dict(obs_spaces)
        self.action_space = gymnasium.spaces.Box(-1.0, 1.0, shape=(3,), dtype=np.float32)

        self._dt = 1.0 / self.config.agent_hz
        self._wind = OUWindModel(
            theta=self.config.wind_ou_theta,
            sigma=self.config.wind_ou_sigma,
            strength=self.config.wind_strength,
            dt=self._dt,
        )
        self._plan: WaypointPlan | None = None
        self._step_count = 0
        self._positions: list[np.ndarray] = []
        self._target_positions: list[np.ndarray] = []
        # Recorded for post-hoc behaviour analysis only — nothing in the reward,
        # the observation, or the dynamics reads these, so past results stay
        # comparable. Velocity lets the analysis ask whether the drone was
        # actually flying AT the target; orientation exposes attitude wobble that
        # a position track hides.
        self._velocities: list[np.ndarray] = []
        self._orientations: list[np.ndarray] = []
        self._target_velocities: list[np.ndarray] = []
        self._prev_dist: float | None = None
        self._caught = False

    def reset(
        self, *, seed: int | None = None, options: dict[str, Any] | None = None
    ) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
        super().reset(seed=seed)
        rng = self.np_random

        # Non-self-intersecting waypoint plan for the target drone.
        self._plan = WaypointPlan.sample(
            n=self.config.chase_num_waypoints,
            dome_size=self.config.flight_dome_size,
            rng=rng,
            min_separation=self.config.chase_min_separation,
            altitude_range=(self.config.target_altitude_min, self.config.target_altitude_max),
            method=self.config.chase_ordering,
            reach=self.config.chase_waypoint_reach,
            loop=True,
            spawn_radius=self.config.chase_spawn_radius,
        )
        # Target starts at the first waypoint and heads to the next.
        target_start = self._plan.waypoints[0].astype(np.float32)
        self._plan._i = 1 if len(self._plan.waypoints) > 1 else 0

        self._step_count = 0
        self._positions = []
        self._target_positions = []
        self._velocities = []
        self._orientations = []
        self._target_velocities = []
        self._prev_dist = None
        self._caught = False

        obstacles = self._generate_obstacles(rng)
        base = np.array(self.config.base_position, dtype=np.float32)
        backend_seed = int(rng.integers(0, 2**31)) if seed is not None else None
        self.backend.reset(
            drone_start=base,
            target_start=target_start,
            obstacles=obstacles,
            waypoints=self._plan.waypoints,
            seed=backend_seed,
        )

        wind_seed = int(rng.integers(0, 2**31)) if seed is not None else None
        self._wind.reset(seed=wind_seed)

        return self._build_obs(), self._build_info()

    def step(
        self, action: np.ndarray
    ) -> tuple[dict[str, np.ndarray], float, bool, bool, dict[str, Any]]:
        action = np.asarray(action, dtype=np.float32).clip(-1.0, 1.0)
        self.backend.apply_action(action)

        # Drive the target drone toward its current waypoint (P-controller,
        # speed-capped) — real velocity control, same physics as the pursuer.
        self.backend.set_target_action(self._target_command())

        if self.config.wind_enabled:
            self.backend.apply_wind(self._wind.step())

        self.backend.step_simulation()
        self._step_count += 1

        drone = self.backend.get_drone_state()
        target = self.backend.get_target_state()
        self._positions.append(drone.position.copy())
        self._target_positions.append(target.position.copy())
        self._velocities.append(drone.velocity.copy())
        self._orientations.append(drone.orientation.copy())
        self._target_velocities.append(target.velocity.copy())

        # Advance the target's plan if it reached its current waypoint.
        self._plan.advance_if_reached(target.position)

        reward = _REWARD_TIME_PENALTY
        terminated = False

        if drone.collision:
            reward += self.config.collision_penalty
            terminated = True

        curr_dist = float(np.linalg.norm(drone.position - target.position))
        if not terminated and curr_dist < self.config.target_reach_distance:
            reward += self.config.target_catch_reward
            # Time-decaying bonus: catching earlier is worth more (see config).
            if self.config.catch_time_bonus > 0.0:
                remaining_frac = max(
                    0.0,
                    (self.config.max_episode_steps - self._step_count)
                    / self.config.max_episode_steps,
                )
                reward += self.config.catch_time_bonus * remaining_frac
            terminated = True
            self._caught = True

        if not terminated and self.config.reward_shaping > 0.0:
            if self._prev_dist is not None:
                reward += self.config.reward_shaping * (self._prev_dist - curr_dist)
        # Non-telescoping distance penalty: being far from the target costs at every
        # step, so loitering while the target roams a large dome is continuously
        # penalised and active pursuit pays off. Applied whether or not caught this
        # step (a catch sets terminated but the step still spent time at distance).
        if self.config.distance_penalty > 0.0:
            reward -= self.config.distance_penalty * curr_dist
        # Dense pursuer ground-avoidance: penalise flying below the safety margin,
        # ramping toward the ground, so the pursuer gets an early "keep altitude"
        # gradient instead of only the sparse terminal crash penalty.
        if self.config.pursuer_ground_penalty > 0.0:
            alt = float(drone.position[2])
            if alt < self.config.pursuer_ground_margin:
                reward -= self.config.pursuer_ground_penalty * (
                    self.config.pursuer_ground_margin - alt
                )
        self._prev_dist = curr_dist

        truncated = self._step_count >= self.config.max_episode_steps
        return self._build_obs(), float(reward), terminated, truncated, self._build_info()

    def close(self) -> None:
        self.backend.close()

    # -- Properties -------------------------------------------------------

    @property
    def positions(self) -> list[np.ndarray]:
        return self._positions

    @property
    def target_positions(self) -> list[np.ndarray]:
        return self._target_positions

    @property
    def velocities(self) -> list[np.ndarray]:
        """Drone world-frame velocity per step. Analysis only."""
        return self._velocities

    @property
    def orientations(self) -> list[np.ndarray]:
        """Drone orientation quaternion (x, y, z, w) per step. Analysis only."""
        return self._orientations

    @property
    def target_velocities(self) -> list[np.ndarray]:
        """Target world-frame velocity per step. Analysis only."""
        return self._target_velocities

    # -- Helpers ----------------------------------------------------------

    def _target_command(self) -> np.ndarray:
        """Velocity command (in [-1,1]^3) driving the target toward its waypoint."""
        target = self.backend.get_target_state()
        goal = self._plan.current()
        cmd = self.config.chase_target_gain * (goal - target.position)
        cap = self.config.chase_target_speed_cap
        return np.clip(cmd, -cap, cap).astype(np.float32)

    def _build_obs(self) -> dict[str, np.ndarray]:
        drone = self.backend.get_drone_state()
        target = self.backend.get_target_state()
        wind = self._wind.current if self.config.wind_enabled else np.zeros(3, dtype=np.float32)

        target_pos = target.position
        target_vel = target.velocity
        if self.config.target_position_noise > 0.0:
            target_pos = target_pos + self.np_random.normal(
                0.0, self.config.target_position_noise, size=3
            ).astype(np.float32)
        if not self.config.target_observe_velocity:
            target_vel = np.zeros(3, dtype=np.float32)

        state_vec = np.concatenate(
            [
                drone.position,
                drone.velocity,
                wind,
                target_pos - drone.position,
                target_vel,
            ]
        ).astype(np.float32)
        obs = {"state": state_vec}
        if self.config.observe_depth:
            # Aim at the TRUE target position (not the noised one) so the
            # camera geometry is honest; the noise only perturbs the state
            # channel. With camera_aim_target off this is the old behaviour.
            aim = target.position if self.config.camera_aim_target else None
            obs["depth"] = np.clip(
                self.backend.get_depth_image(aim_point=aim), 0.0, 100.0
            )
        return obs

    def _build_info(self) -> dict[str, Any]:
        drone_pos = self._positions[-1] if self._positions else None
        tgt_pos = self._target_positions[-1] if self._target_positions else None
        dist = (
            float(np.linalg.norm(drone_pos - tgt_pos))
            if drone_pos is not None and tgt_pos is not None
            else float("nan")
        )
        return {
            "is_success": self._caught,
            "distance_to_target": dist,
            "step_count": self._step_count,
        }

    def _generate_obstacles(self, rng: np.random.Generator) -> list[dict]:
        if self.config.obstacle_layout == "corridor":
            return self._generate_corridor_obstacles(rng)
        obstacles = []
        dome = self.config.flight_dome_size
        lo, hi = self.config.obstacle_size_range
        for _ in range(self.config.num_obstacles):
            pos = rng.uniform(low=[-dome / 2, -dome / 2, 1.0], high=[dome / 2, dome / 2, dome / 2])
            obstacles.append({"position": pos, "size": float(rng.uniform(lo, hi))})
        return obstacles

    def _route_clearance(self, xy: np.ndarray) -> float:
        """Horizontal distance from `xy` to the target's route polyline."""
        wps = self._plan.waypoints
        best = float("inf")
        for a, b in zip(wps, np.roll(wps, -1, axis=0)):
            seg = (b - a)[:2]
            n2 = float(seg @ seg)
            if n2 < 1e-9:
                d = float(np.linalg.norm(xy - a[:2]))
            else:
                t = float(np.clip((xy - a[:2]) @ seg / n2, 0.0, 1.0))
                d = float(np.linalg.norm(xy - (a[:2] + t * seg)))
            best = min(best, d)
        return best

    def _generate_corridor_obstacles(self, rng: np.random.Generator) -> list[dict]:
        """Tall pillars in a band alongside the target's route.

        Placement is deliberately asymmetric. The target is obstacle-blind --
        it runs a P-controller to its next waypoint and will happily fly
        through anything in the way -- so every pillar is kept at least
        `band_lo` metres clear of the WHOLE route, not just the segment it was
        sampled from (the route loops, so an offset from one segment can land
        on another). The pursuer gets no such protection: it cuts corners to
        intercept, which is exactly where the pillars are.

        Pillars are grounded and tall, so they cannot be overflown at the
        3-8 m chase altitude, and they are the only obstacle shape that will
        block line-of-sight if occlusion is added later.
        """
        cfg = self.config
        band_lo, band_hi = cfg.obstacle_route_band
        size_lo, size_hi = cfg.obstacle_size_range
        h_lo, h_hi = cfg.obstacle_height_range
        spawn_xy = np.asarray(cfg.base_position, dtype=np.float64)[:2]
        wps = self._plan.waypoints

        # Sample positions along the route by arc length, so a long leg gets
        # proportionally more pillars than a short one -- but only over the
        # opening stretch, which is the part the chase actually flies.
        segs = [(a, b) for a, b in zip(wps, np.roll(wps, -1, axis=0))]
        lens = np.array([np.linalg.norm((b - a)[:2]) for a, b in segs], dtype=np.float64)
        if lens.sum() <= 0:
            return []
        keep = int(np.searchsorted(np.cumsum(lens), cfg.obstacle_route_extent) + 1)
        segs, lens = segs[:keep], lens[:keep]
        cum = np.cumsum(lens / lens.sum())

        obstacles: list[dict] = []
        attempts = 0
        max_attempts = 60 * max(1, cfg.num_obstacles)
        while len(obstacles) < cfg.num_obstacles and attempts < max_attempts:
            attempts += 1
            a, b = segs[int(np.searchsorted(cum, rng.random()))]
            seg = (b - a)[:2]
            n = float(np.linalg.norm(seg))
            if n < 1e-6:
                continue
            along = a[:2] + rng.random() * seg
            normal = np.array([-seg[1], seg[0]]) / n
            offset = rng.uniform(band_lo, band_hi) * (1.0 if rng.random() < 0.5 else -1.0)
            xy = along + normal * offset

            half_w = float(rng.uniform(size_lo, size_hi)) / 2.0
            # Clearances are measured to the pillar's FACE, not its centre, so
            # a wide pillar is pushed further out than a narrow one.
            if self._route_clearance(xy) - half_w < band_lo:
                continue
            if float(np.linalg.norm(xy - spawn_xy)) - half_w < cfg.obstacle_spawn_clearance:
                continue
            if any(float(np.linalg.norm(xy - o["position"][:2]))
                   < half_w + o["half_extents"][0] + 1.0 for o in obstacles):
                continue

            height = float(rng.uniform(h_lo, h_hi))
            obstacles.append({
                "position": np.array([xy[0], xy[1], height / 2.0], dtype=np.float64),
                "size": half_w * 2.0,
                "half_extents": [half_w, half_w, height / 2.0],
            })
        return obstacles
