"""Configuration for the pillar-field chase task.

A SUBCLASS of :class:`envs.core.config.EnvConfig` rather than new fields on it.
The open-air chase result (E5, ~99.3%) was produced by `EnvConfig`,
`DroneChaseEnv` and `PyFlytBackend` as they stand; adding obstacle knobs to
those files puts the headline result's code path one careless edit away from
every future obstacle experiment. Subclassing keeps the obstacle campaign
strictly additive: no existing file changes, so no existing result can move.

``EnvConfig.from_yaml`` does ``cls(**data)``, so it is inherited correctly —
loading this class from YAML yields this class. Only the list-to-tuple coercion
has to be extended for the new tuple-valued keys.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Tuple

import yaml

from envs.core.config import EnvConfig


@dataclass
class ObstacleEnvConfig(EnvConfig):
    """EnvConfig plus the pillar field, camera pointing and altitude ceiling.

    Attributes:
        pillar_count: pillars attempted per episode. 0 disables the field, which
            makes this config behave exactly like its parent.
        pillar_field_radius: radius of the origin-centred sampling disk.
        pillar_width_range: footprint full-width range, sampled per axis.
        pillar_height_range: pillar height range. Keep the floor above
            ``target_altitude_max`` so there is no free overflight lane.
        pillar_lane_fraction: share of placements aimed at the pursuer's
            interception chords — the knob that decides whether the field is
            relevant or merely present.
        pillar_lane_band: lateral spread around those chords.
        pillar_route_fraction: share of placements flanking the target's own
            route, so obstacles matter for the whole chase and not just its
            opening. Drawn from the same uniform as the lane share, so the two
            must sum to at most 1.
        pillar_route_band: how far from the route flanking pillars may stand.
        pillar_route_span: metres of route, from the target's spawn, that are
            flanked. Route legs run 100-250 m while a ~17 s chase covers ~35 m
            of them, so flanking whole legs wastes most pillars.
        pillar_clear_spawn: clearance kept from the pursuer's spawn.
        pillar_clear_waypoint: clearance kept from every target waypoint.
        pillar_clear_route: clearance kept from the target's route. The target
            drone is a P-controller with no avoidance, so a pillar on its route
            breaks the episode rather than hardening it.
        pillar_clear_pillar: minimum gap between pillars, and so the narrowest
            slot the field can ever present.

        target_velocity_cap_mode: how the target's velocity command is limited.
            ``"axis"`` reproduces the parent exactly: ``np.clip(cmd, -cap, cap)``,
            which bounds each AXIS independently. With two or three axes
            saturated the commanded vector's magnitude reaches ``cap * sqrt(3)``
            and its direction becomes diagonal rather than pointed at the
            waypoint — so the target flies a staircase, not its route. Measured
            on the unmodified task and config: 2.78 m/s mean and 3.43 m/s peak
            against a documented 2.00 m/s, deviating from the planned leg by a
            median of 3.2 m and up to 12.9 m. ``"magnitude"`` scales the vector
            instead, so the target holds the documented speed and actually flies
            the route. The pillar field's route-clearance invariant is defined
            against the planned polyline, so it is only meaningful under
            ``"magnitude"``; ``"axis"`` is kept as the default so the parent's
            behaviour — and every result measured on it — is untouched.

        yaw_mode: how the airframe points. ``"fixed"`` reproduces the base
            backend exactly — yaw rate is held at zero, the drone keeps its
            spawn heading, and the body-mounted depth camera therefore stares at
            a fixed world direction while the drone translates in any direction.
            Measured: flying due +Y at 3.4 m/s, |yaw - course| = 90.0 deg with
            0.00 deg of yaw drift over the whole episode. ``"velocity"`` yaws the
            nose toward the commanded velocity (course hold), which is what makes
            a forward depth camera informative. ``"target"`` points it at the
            target instead.
        yaw_rate_gain: P-gain of the yaw controller.
        yaw_rate_max: yaw-rate saturation, rad/s.
        yaw_min_speed: below this commanded ground speed the heading command is
            held, so the nose does not chase direction noise at a hover.

        flight_ceiling: altitude above which the dense ceiling penalty applies.
            0 disables, reproducing the parent's behaviour. The mirror of
            ``pursuer_ground_margin``; needed only once the field is dense enough
            that climbing over everything beats going around, which
            ``scripts/check_obstacles.py``'s ``overfly_cheaper_frac`` gate
            measures rather than assumes.
        ceiling_penalty: per-metre penalty above the ceiling.
    """

    # -- Pillar field ---------------------------------------------------------
    pillar_count: int = 20
    pillar_field_radius: float = 80.0
    pillar_width_range: Tuple[float, float] = (2.0, 6.0)
    pillar_height_range: Tuple[float, float] = (14.0, 22.0)
    pillar_lane_fraction: float = 0.45
    pillar_lane_band: float = 4.0
    pillar_lane_waypoints: int = 3
    pillar_route_fraction: float = 0.35
    pillar_route_band: float = 9.0
    pillar_route_legs: int = 3
    pillar_route_span: float = 90.0
    pillar_clear_spawn: float = 6.0
    pillar_clear_waypoint: float = 4.0
    pillar_clear_route: float = 3.0
    pillar_clear_pillar: float = 4.0

    # -- Target controller ----------------------------------------------------
    target_velocity_cap_mode: str = "axis"

    # -- Camera pointing ------------------------------------------------------
    yaw_mode: str = "fixed"
    yaw_rate_gain: float = 2.0
    yaw_rate_max: float = 2.0
    yaw_min_speed: float = 0.3

    # -- Altitude ceiling -----------------------------------------------------
    flight_ceiling: float = 0.0
    ceiling_penalty: float = 0.0

    _TUPLE_KEYS = (
        "base_position",
        "obstacle_size_range",
        "pillar_width_range",
        "pillar_height_range",
    )

    @classmethod
    def from_yaml(cls, path: str | Path) -> "ObstacleEnvConfig":
        """Load from YAML, coercing every tuple-valued key from a list.

        Overridden rather than inherited because the parent coerces only its own
        two tuple keys; a list left uncoerced would silently become a list-typed
        field and break equality and hashing of the config.
        """
        with open(path, "r") as f:
            data = yaml.safe_load(f) or {}
        for key in cls._TUPLE_KEYS:
            if key in data and isinstance(data[key], list):
                data[key] = tuple(data[key])
        return cls(**data)

    def pillar_gen_config(self):
        """Build the generator config this env config describes.

        Returns:
            :class:`envs.obstacles.pillars.PillarGenConfig` with these knobs.
        """
        from envs.obstacles.pillars import PillarGenConfig

        return PillarGenConfig(
            count=self.pillar_count,
            field_radius=self.pillar_field_radius,
            width_range=tuple(self.pillar_width_range),
            height_range=tuple(self.pillar_height_range),
            lane_fraction=self.pillar_lane_fraction,
            lane_band=self.pillar_lane_band,
            lane_waypoints=self.pillar_lane_waypoints,
            route_fraction=self.pillar_route_fraction,
            route_band=self.pillar_route_band,
            route_legs=self.pillar_route_legs,
            route_span=self.pillar_route_span,
            clear_spawn=self.pillar_clear_spawn,
            clear_waypoint=self.pillar_clear_waypoint,
            clear_route=self.pillar_clear_route,
            clear_pillar=self.pillar_clear_pillar,
        )
