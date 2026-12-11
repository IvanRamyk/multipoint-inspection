"""Chase a second drone through a field of ground-anchored pillars.

A SUBCLASS of :class:`envs.tasks.drone_chase_env.DroneChaseEnv`. The open-air
chase (E5, ~99.3%) is a published result of that class as it stands, so this
campaign adds a class instead of knobs: no existing file changes, and no
existing result can move because of an obstacle experiment.

What it adds to the parent:

* a per-episode pillar field from :mod:`envs.obstacles`, generated under hard
  geometric invariants and audited at 1000 seeds before any of this ran
  (``scripts/check_obstacles.py``);
* an optional dense altitude ceiling, the mirror of the ``pursuer_ground_penalty``
  that removed the last 2.5% of crashes in E5;
* ``crash_cause`` in ``info``, so a drop in crashes can never be reported
  without saying what the drone stopped hitting.

Observation and action spaces are unchanged. The pillars are deliberately NOT in
the state vector: the question this task asks is whether the world model can
learn to avoid a hazard it can only perceive, so putting pillar coordinates in
the state would answer a different and much easier question. An oracle variant
is a precommitted ablation arm, not the default.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from envs.backends.pyflyt_obstacle_backend import PyFlytObstacleBackend
from envs.obstacles.config import ObstacleEnvConfig
from envs.obstacles.pillars import PillarField, generate_pillar_field
from envs.tasks.drone_chase_env import DroneChaseEnv

# Mixed into the episode seed so the obstacle field has its own random stream.
_OBSTACLE_STREAM = 0xB57AC1E


class DroneObstacleChaseEnv(DroneChaseEnv):
    """Two-drone chase through a static pillar field."""

    def __init__(
        self,
        config: ObstacleEnvConfig | None = None,
        config_path: str | None = None,
        backend: PyFlytObstacleBackend | None = None,
        render_mode: str | None = None,
    ) -> None:
        if config is None:
            config = (
                ObstacleEnvConfig.from_yaml(config_path)
                if config_path is not None
                else ObstacleEnvConfig()
            )
        if not isinstance(config, ObstacleEnvConfig):
            raise TypeError(
                "DroneObstacleChaseEnv needs an ObstacleEnvConfig; "
                f"got {type(config).__name__}. Load it with "
                "ObstacleEnvConfig.from_yaml(...)."
            )
        if backend is None:
            backend = PyFlytObstacleBackend(
                image_width=config.image_width,
                image_height=config.image_height,
                agent_hz=config.agent_hz,
                render=(render_mode == "human"),
                drone_model=config.drone_model,
                yaw_mode=config.yaw_mode,
                yaw_rate_gain=config.yaw_rate_gain,
                yaw_rate_max=config.yaw_rate_max,
                yaw_min_speed=config.yaw_min_speed,
            )
        self._episode_seed: int | None = None
        self._field: PillarField | None = None
        self._gen_cfg = config.pillar_gen_config()
        super().__init__(
            config=config, backend=backend, render_mode=render_mode
        )

    # -- Episode ----------------------------------------------------------

    def reset(
        self, *, seed: int | None = None, options: dict[str, Any] | None = None
    ) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
        """Reset, recording the seed so the pillar field can derive its own stream."""
        self._episode_seed = seed
        return super().reset(seed=seed, options=options)

    def _generate_obstacles(self, rng: np.random.Generator) -> list[dict]:
        """Generate this episode's pillar field.

        Called by the parent's ``reset`` after the target's route exists, which
        is what the invariants are defined against.

        The field draws from a DEDICATED random stream keyed on the episode
        seed, not from the episode generator. Drawing from the episode
        generator would shift every later draw — the backend seed, the wind —
        so an obstacle-free run and an obstacle run of the same seed would no
        longer share a route or a wind trace, and the two would stop being
        comparable. When no seed was given, it falls back to a draw from the
        episode generator, matching what the parent's legacy generator would
        have consumed.

        Args:
            rng: the episode's generator (fallback source only).

        Returns:
            Backend spawn specs, one per placed pillar.
        """
        if self._gen_cfg.count <= 0:
            self._field = PillarField(pillars=[], requested=0, attempts=0)
            return []

        base_seed = (
            int(self._episode_seed)
            if self._episode_seed is not None
            else int(rng.integers(0, 2**31))
        )
        obstacle_rng = np.random.default_rng(
            np.random.SeedSequence([base_seed, _OBSTACLE_STREAM])
        )
        self._field = generate_pillar_field(
            waypoints=self._plan.waypoints.astype(float),
            spawn=np.array(self.config.base_position, dtype=float),
            cfg=self._gen_cfg,
            rng=obstacle_rng,
            loop=True,
        )
        return self._field.to_backend_boxes()

    def _target_command(self) -> np.ndarray:
        """Velocity command driving the target toward its waypoint.

        Overridden to offer magnitude capping. The parent clips each axis
        independently, which both inflates the speed (up to ``cap * sqrt(3)``)
        and bends the heading away from the waypoint, so the target does not
        fly the route the pillar field was cleared around. Under
        ``target_velocity_cap_mode: "axis"`` this defers to the parent exactly.

        Returns:
            (3,) velocity command in [-1, 1].
        """
        if self.config.target_velocity_cap_mode == "axis":
            return super()._target_command()
        if self.config.target_velocity_cap_mode != "magnitude":
            raise ValueError(
                "target_velocity_cap_mode must be 'axis' or 'magnitude', got "
                f"{self.config.target_velocity_cap_mode!r}"
            )

        target = self.backend.get_target_state()
        goal = self._plan.current()
        cmd = self.config.chase_target_gain * (goal - target.position)
        cap = self.config.chase_target_speed_cap
        norm = float(np.linalg.norm(cmd))
        if norm > cap:
            cmd = cmd * (cap / norm)
        return cmd.astype(np.float32)

    def step(
        self, action: np.ndarray
    ) -> tuple[dict[str, np.ndarray], float, bool, bool, dict[str, Any]]:
        """Step the parent task, then apply the dense altitude ceiling.

        The ceiling mirrors ``pursuer_ground_penalty``: a sparse terminal
        penalty gives no gradient until the drone is already where it should not
        be, which is exactly why the dense ground penalty — not a bigger crash
        penalty — was what removed the residual crashes in E5.
        """
        obs, reward, terminated, truncated, info = super().step(action)

        if self.config.ceiling_penalty > 0.0 and self.config.flight_ceiling > 0.0:
            altitude = float(self.backend.get_drone_state().position[2])
            if altitude > self.config.flight_ceiling:
                reward -= self.config.ceiling_penalty * (
                    altitude - self.config.flight_ceiling
                )

        return obs, float(reward), terminated, truncated, info

    def _build_info(self) -> dict[str, Any]:
        """Parent info plus crash attribution and field provenance."""
        info = super()._build_info()
        info["crash_cause"] = self.backend.last_crash_cause
        info["n_pillars"] = 0 if self._field is None else len(self._field.pillars)
        info["pillar_shortfall"] = 0 if self._field is None else self._field.shortfall
        return info

    # -- Analysis ---------------------------------------------------------

    @property
    def pillar_field(self) -> PillarField | None:
        """This episode's generated field. Analysis and rendering only."""
        return self._field
