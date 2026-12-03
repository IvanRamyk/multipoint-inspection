"""Environment configuration dataclass."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Tuple

import yaml


@dataclass
class EnvConfig:
    """Configuration for DroneInspectionEnv.

    All physical units are in meters and seconds unless noted otherwise.
    """

    num_waypoints: int = 5
    flight_dome_size: float = 50.0
    waypoint_reach_distance: float = 1.0
    base_position: Tuple[float, float, float] = (0.0, 0.0, 1.0)

    # Wind (Ornstein-Uhlenbeck process)
    wind_enabled: bool = True
    wind_strength: float = 0.25
    wind_ou_theta: float = 0.15
    wind_ou_sigma: float = 0.2

    # Obstacles
    num_obstacles: int = 5
    obstacle_size_range: Tuple[float, float] = (1.0, 3.0)

    # Obstacle LAYOUT. "uniform" is the original behaviour: cubes scattered
    # uniformly over the whole dome. That is a no-op on the chase configs,
    # where the dome is 500 m but the chase happens within ~55 m of the
    # origin, so a 1-3 m cube essentially never lands anywhere relevant.
    #
    # "corridor" places tall pillars in a band alongside the target's own
    # route. The asymmetry is the point: the target follows that route and
    # is obstacle-blind (a P-controller to the next waypoint), so pillars
    # must stay clear of it or the target simply flies into them. The
    # pursuer cuts corners to intercept, so the same pillars are squarely
    # in ITS way. Obstacles hinder the chaser without breaking the chased.
    obstacle_layout: str = "uniform"
    # Band, in metres, measured from the target's route centreline. The low
    # value is the target's safety margin, the high value is how far out
    # pillars still stand a chance of mattering to the pursuer.
    obstacle_route_band: Tuple[float, float] = (4.0, 12.0)
    # Keep this clear around the pursuer's spawn so it never starts inside
    # a pillar (or close enough that its first action is unavoidably fatal).
    obstacle_spawn_clearance: float = 8.0
    # How many metres of route, measured as arc length from the target's
    # START, to populate. The full route is ~1.2 km but the chase is over
    # long before that: measured with the scripted pursuer, the target covers
    # a mean of 70 m and a p90 of 152 m before it is caught. Spreading
    # pillars over the whole loop puts one every ~85 m, which the pursuer
    # essentially never meets; concentrating them over the stretch that is
    # actually flown is what makes them an obstacle rather than scenery.
    obstacle_route_extent: float = 200.0
    # Pillars, not cubes: a 3 m cube at a 3-8 m flight altitude is trivially
    # overflown, which makes it decoration. Height is drawn from this range
    # and the pillar is grounded at z=0, so avoidance has to be horizontal.
    obstacle_height_range: Tuple[float, float] = (10.0, 22.0)

    # Timing
    max_episode_steps: int = 1000
    agent_hz: int = 30

    # Depth camera
    image_width: int = 64
    image_height: int = 64
    # Aim the depth camera from the pursuer toward the target's world position
    # instead of along the (yaw-pinned) body-forward axis. Only meaningful with
    # observe_depth. This is what makes the camera see pillars in the flight
    # path: with yaw pinned near 0, body-forward stares at world +x forever.
    camera_aim_target: bool = False

    # Simulator backend: "pyflyt" (PyBullet, default) or "airsim" (Cosys-AirSim,
    # requires Linux/Windows + Unreal Engine 5; not available on macOS).
    backend: str = "pyflyt"

    # Potential-based reward shaping coefficient.
    # reward += reward_shaping * (prev_target_dist - curr_target_dist) each step
    # where target = nearest unvisited waypoint, or base if all visited.
    # 0.0 disables shaping.
    reward_shaping: float = 0.0

    # Non-telescoping per-step distance penalty (chase task): reward -= distance_penalty
    # * current_distance_to_target every step. Unlike the potential-based shaping above
    # (which telescopes to net closure and is policy-invariant), this penalises being far
    # at *every* step, so waiting for the target costs continuously and active pursuit is
    # rewarded. 0.0 disables it.
    distance_penalty: float = 0.0

    # Collision penalty (negative). Default −100 matches the original spec;
    # override per-config to soften for sanity tasks where collisions are mostly
    # ground/dome hits rather than meaningful obstacles.
    collision_penalty: float = -100.0

    # Dense pursuer ground-avoidance penalty. The terminal collision_penalty is
    # sparse — the policy gets no gradient to avoid the ground until it already
    # crashed. This penalises the PURSUER for flying below `pursuer_ground_margin`
    # metres, ramping linearly toward the ground: reward -= pursuer_ground_penalty
    # * max(0, margin - altitude) each step. Gives an early "pull up" signal so it
    # stops diving into the ground mid-chase. Set the margin below the target's
    # minimum altitude so legitimate low catches are not penalised. 0 disables.
    pursuer_ground_margin: float = 0.0
    pursuer_ground_penalty: float = 0.0

    # -- Moving-target task (DroneTargetEnv) ----------------------------------
    # A single target moves through the dome; the drone must intercept it.
    # target_mode selects the motion model: "static" (never moves — for the L0
    # smoke test), "car2d" (Dubins car at fixed altitude), or "airplane3d"
    # (Dubins airplane that also wanders in altitude).
    target_mode: str = "car2d"
    target_speed: float = 1.0                 # m/s forward speed
    target_turn_rate_max: float = 0.8         # rad/s max heading rate
    target_ou_theta: float = 0.5              # OU mean-reversion for turn rate
    target_ou_sigma: float = 1.5              # OU volatility for turn rate
    target_altitude: float = 2.0              # fixed altitude (static / car2d)
    target_spawn_radius_frac: float = 0.5     # spawn dist from centre, × dome/2
    target_boundary_frac: float = 0.8         # steer inward beyond this × dome/2
    target_reach_distance: float = 1.5        # catch radius (mission success)
    # airplane3d altitude band:
    target_climb_rate_max: float = 1.0        # m/s max vertical speed
    target_altitude_min: float = 1.5
    target_altitude_max: float = 6.0
    # Reward for intercepting the target (episode terminates on success).
    target_catch_reward: float = 60.0
    # Extra catch reward that decays linearly with elapsed time: on catch,
    # reward += catch_time_bonus * (steps_remaining / max_episode_steps). So an
    # immediate catch earns the full bonus and a last-second catch earns ~0 —
    # this makes catching AS EARLY AS POSSIBLE strictly optimal (on top of the
    # flat target_catch_reward), rather than merely catching eventually. 0 = off.
    catch_time_bonus: float = 0.0
    # Partial observability knobs (harder levels): drop the target velocity from
    # the observation and/or add Gaussian noise (meters) to the observed target
    # position. Noise affects perception only — reward/catch use the true state.
    target_observe_velocity: bool = True
    target_position_noise: float = 0.0

    # -- Chase task (DroneChaseEnv): target is a SECOND real drone -------------
    # The target drone flies a non-self-intersecting waypoint plan (2-opt) using
    # velocity control, with the same physics as the pursuer.
    chase_num_waypoints: int = 8              # points in the target's route
    chase_min_separation: float = 3.0         # min xy spacing between waypoints
    chase_ordering: str = "2opt"              # "2opt" (natural) or "angular"
    # Radius (m) within which the target's FIRST waypoint (its spawn) is sampled.
    # Decouples spawn from waypoint spread: keep this small so the chase starts
    # close, while flight_dome_size can be large so the target then roams far and
    # loitering fails. 0.0 = use the dome radius (flight_dome_size/2), i.e. legacy.
    chase_spawn_radius: float = 0.0
    chase_target_speed_cap: float = 0.4       # target velocity cap in [0,1] (×_MAX_SPEED)
    chase_target_gain: float = 0.5            # P-gain of the target's waypoint follower
    chase_waypoint_reach: float = 1.5         # target advances to next waypoint within this

    # PyFlyt QuadX drone model (both pursuer and target use it). "cf2x" is the
    # default nano Crazyflie-2 (~9 cm, 27 g). "primitive_drone" is a ~45 cm
    # motor-to-motor, 1 kg quad shipped pre-tuned by PyFlyt for velocity control —
    # a more realistic, larger airframe. Resolved from PyFlyt's models/vehicles/.
    drone_model: str = "cf2x"

    # Whether the observation includes the depth camera image. For the chase task
    # the target's relative position + velocity are already in the `state` vector
    # (and there are no obstacles), so the depth image carries no extra task
    # information — dropping it removes the CNN encoder + image reconstruction from
    # the world model (the dominant DreamerV3 compute) AND the per-step camera
    # render (~29% of env step). Set False for fast state-only pursuit training.
    observe_depth: bool = True

    @classmethod
    def from_yaml(cls, path: str | Path) -> EnvConfig:
        """Load configuration from a YAML file.

        Args:
            path: Path to the YAML configuration file.

        Returns:
            An EnvConfig instance with values from the file.
        """
        with open(path, "r") as f:
            data = yaml.safe_load(f)
        # Convert list values to tuples where needed
        if "base_position" in data and isinstance(data["base_position"], list):
            data["base_position"] = tuple(data["base_position"])
        for key in ("obstacle_size_range", "obstacle_route_band",
                    "obstacle_height_range"):
            if key in data and isinstance(data[key], list):
                data[key] = tuple(data[key])
        return cls(**data)
