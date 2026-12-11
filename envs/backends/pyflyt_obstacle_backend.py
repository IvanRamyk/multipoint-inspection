"""PyFlyt chase backend with a pillar field, yaw control and crash attribution.

A SUBCLASS of :class:`PyFlytChaseBackend`, adding only what the obstacle task
needs and changing nothing in the base backends — the open-air chase result was
produced by those files as they stand.

Three additions:

1. **Non-cubic, ground-anchored obstacles.** The base backends hardcode
   ``half_extents=[obs["size"] / 2] * 3``, i.e. cubes, and the legacy generator
   floats them at ``z ~ U(1, dome/2)``. A pillar is a vertical prism standing on
   the ground plane. Rather than duplicate the parent's long ``reset``, this
   calls it with an EMPTY obstacle list and spawns the pillars afterwards, then
   re-registers bodies so the contact array covers them.

2. **Yaw control.** The base ``apply_action`` writes a yaw rate of exactly zero
   into the mode-6 setpoint, so the airframe holds its spawn heading forever
   while translating in any ground-frame direction. The depth camera is rigidly
   bolted to the body +X axis (``get_depth_image`` builds its view matrix from
   ``rot @ [1, 0, 0]``), so it ends up pointing somewhere unrelated to the
   flight path. Measured on the stock backend: a constant +Y command gives
   |yaw - course| = 90.0 deg with 0.00 deg of yaw drift across the episode. At
   90 deg FOV that leaves an obstacle dead ahead out of frame. ``yaw_mode``
   fixes it, and defaults to the old behaviour so nothing historical moves.

3. **Crash attribution.** The base collision check already tests the ground
   plane and each obstacle id separately and then collapses both into one
   boolean. Keeping the distinction costs nothing and means "crashes went down"
   can never be reported without saying into what.
"""

from __future__ import annotations

import numpy as np

from envs.core.sim_backend import DroneState
from envs.backends.pyflyt_chase_backend import PyFlytChaseBackend
from envs.backends.pyflyt_backend import _MAX_SPEED

_CRASH_NONE = "none"
_CRASH_GROUND = "ground"
_CRASH_PILLAR = "pillar"


class PyFlytObstacleBackend(PyFlytChaseBackend):
    """Chase backend that also carries a static pillar field."""

    def __init__(
        self,
        *args,
        yaw_mode: str = "fixed",
        yaw_rate_gain: float = 2.0,
        yaw_rate_max: float = 2.0,
        yaw_min_speed: float = 0.3,
        **kwargs,
    ) -> None:
        super().__init__(*args, **kwargs)
        if yaw_mode not in ("fixed", "velocity", "target"):
            raise ValueError(
                f"yaw_mode must be 'fixed', 'velocity' or 'target', got {yaw_mode!r}"
            )
        self._yaw_mode = yaw_mode
        self._yaw_gain = float(yaw_rate_gain)
        self._yaw_max = float(yaw_rate_max)
        self._yaw_min_speed = float(yaw_min_speed)
        self._last_crash_cause: str = _CRASH_NONE
        self._pillar_ids: list[int] = []

    # -- Reset ------------------------------------------------------------

    def reset(  # type: ignore[override]
        self,
        drone_start: np.ndarray,
        target_start: np.ndarray,
        obstacles: list[dict],
        waypoints: np.ndarray | None = None,
        seed: int | None = None,
    ) -> None:
        """Reset, spawning ``obstacles`` as ground-anchored boxes.

        Each obstacle dict may carry ``half_extents`` (a 3-list, for a pillar)
        or the legacy ``size`` (a scalar, for a cube). ``position`` is the box
        CENTRE in both cases, so a pillar of height h is centred at z = h/2.

        Args:
            drone_start: (3,) pursuer spawn.
            target_start: (3,) target drone spawn.
            obstacles: obstacle specs, as above.
            waypoints: optional target route, drawn as visual markers.
            seed: backend seed.
        """
        # Hand the parent an empty field and spawn ours afterwards: the parent's
        # reset builds the Aviary, both drones and the route markers, and none
        # of that needs duplicating here just to change a box's proportions.
        super().reset(
            drone_start=drone_start,
            target_start=target_start,
            obstacles=[],
            waypoints=waypoints,
            seed=seed,
        )

        self._last_crash_cause = _CRASH_NONE
        self._pillar_ids = []
        for obs in obstacles:
            half_extents = obs.get("half_extents")
            if half_extents is None:
                half_extents = [float(obs["size"]) / 2.0] * 3
            oid = self._spawn_box(
                position=np.asarray(obs["position"], dtype=float),
                half_extents=[float(h) for h in half_extents],
                color=[0.45, 0.45, 0.5, 1.0],
            )
            self._pillar_ids.append(oid)
            # The parent's collision check iterates _obstacle_ids, so pillars
            # must land there to be lethal at all.
            self._obstacle_ids.append(oid)

        if self._pillar_ids:
            # Contact tracking is built per body; new bodies must be registered
            # or contact_array will not have rows for them.
            self._aviary.register_all_new_bodies()

    # -- Action -----------------------------------------------------------

    def _current_yaw(self) -> float:
        """Current yaw of the pursuer, radians, from the Aviary euler state."""
        return float(self._aviary.state(0)[1][2])

    def _yaw_rate_command(self, vx: float, vy: float) -> float:
        """Yaw rate that turns the nose toward the chosen heading reference."""
        if self._yaw_mode == "fixed":
            return 0.0

        if self._yaw_mode == "velocity":
            if float(np.hypot(vx, vy)) < self._yaw_min_speed:
                # Below this speed the commanded direction is mostly noise and
                # chasing it would spin the airframe (and the camera) on the spot.
                return 0.0
            desired = float(np.arctan2(vy, vx))
        else:  # "target"
            tgt = self.get_target_state().position
            own = self._aviary.state(0)[3]
            desired = float(np.arctan2(tgt[1] - own[1], tgt[0] - own[0]))

        err = (desired - self._current_yaw() + np.pi) % (2.0 * np.pi) - np.pi
        return float(np.clip(self._yaw_gain * err, -self._yaw_max, self._yaw_max))

    def apply_action(self, velocity: np.ndarray) -> None:
        """Apply a desired ground-frame velocity, with yaw per ``yaw_mode``.

        Args:
            velocity: (3,) desired velocity, each component in [-1, 1].
        """
        vx = float(velocity[0]) * _MAX_SPEED
        vy = float(velocity[1]) * _MAX_SPEED
        vz = float(velocity[2]) * _MAX_SPEED
        # apply_wind() adds its bias on top of this, so it must be recorded
        # exactly as the parent does.
        self._last_cmd_vel = np.array([vx, vy, vz], dtype=np.float64)
        yaw_rate = self._yaw_rate_command(vx, vy)
        # Mode 6 setpoint: (vx, vy, yaw_rate, vz)
        self._aviary.set_setpoint(0, np.array([vx, vy, yaw_rate, vz]))

    # -- Sensing ----------------------------------------------------------

    def get_drone_state(self) -> DroneState:
        """Pursuer state, additionally recording what any collision was with."""
        state = super().get_drone_state()
        self._last_crash_cause = _CRASH_NONE
        if state.collision:
            av = self._aviary
            self._last_crash_cause = _CRASH_PILLAR
            if av.contact_array is not None and av.contact_array[self._drone_id][av.planeId]:
                self._last_crash_cause = _CRASH_GROUND
        return state

    @property
    def last_crash_cause(self) -> str:
        """``"ground"``, ``"pillar"`` or ``"none"`` for the latest state read.

        Exposed as a backend property rather than a new ``DroneState`` field so
        that ``envs/core/sim_backend.py`` — shared with the AirSim backend and
        every existing task — does not change.
        """
        return self._last_crash_cause

    @property
    def pillar_ids(self) -> list[int]:
        """PyBullet body ids of the spawned pillars."""
        return list(self._pillar_ids)
