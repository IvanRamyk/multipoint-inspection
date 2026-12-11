"""Ground-anchored pillar fields for the chase task, generated under invariants.

Design, and why it is not "random boxes":

* **Grounded.** A pillar runs from ``z = 0`` to ``z = height``. The legacy
  generator sampled ``z ~ U(1, dome/2)``, i.e. cubes hovering up to 250 m in the
  air in a 500 m dome — "fly underneath" was always available and the field was
  physically meaningless.
* **Placed where the chase happens, not over the dome.** 8 boxes of 1-3 m in a
  500 m dome cover 0.016% of the area; a pursuer sweeping ~40 m of lane meets one
  with probability under 1%. Obstacles that are never encountered cost compute
  and teach nothing. Pillars are sampled in a ``field_radius`` region around the
  action, and preferentially on the *pursuit lanes*.
* **The target's corridor stays clear, the pursuer's shortcut does not.** The
  target drone follows its waypoint plan with a P-controller and has no
  avoidance whatsoever: a pillar on its route does not make the task harder, it
  makes the episode broken. So the route keeps a hard clearance. The pursuer,
  though, flies the *chord* toward an intercept point — a different curve — and
  that is exactly where pillars are aimed. "Go around or cut through" becomes a
  real decision rather than decoration.
* **No silent fallback.** ``waypoint_plan.generate_points`` accepts its last
  rejected candidate when crowded (``else: pts.append(cand)``), which is how a
  minimum-separation guarantee quietly stops holding. Here a placement that
  cannot satisfy the invariants is *dropped*, and the shortfall is reported in
  ``PillarField.requested`` vs ``len(field.pillars)`` so an audit can see it.

Footprints are axis-aligned (no yaw) so every predicate in
:mod:`envs.obstacles.geometry` is exact rather than approximate. Rotated
footprints would need OBB distances and are deliberately out of scope.
"""

from __future__ import annotations

from dataclasses import dataclass, field as _dc_field

import numpy as np

from envs.obstacles.geometry import (
    aabb_gap,
    point_aabb_distance,
    segment_aabb_distance,
)


@dataclass(frozen=True)
class Pillar:
    """A vertical box standing on the ground plane.

    Attributes:
        cx: footprint centre x (m).
        cy: footprint centre y (m).
        hx: footprint half-extent along x (m).
        hy: footprint half-extent along y (m).
        height: top surface altitude (m); the base is always z = 0.
    """

    cx: float
    cy: float
    hx: float
    hy: float
    height: float

    @property
    def lo(self) -> np.ndarray:
        """(3,) minimum corner."""
        return np.array([self.cx - self.hx, self.cy - self.hy, 0.0])

    @property
    def hi(self) -> np.ndarray:
        """(3,) maximum corner."""
        return np.array([self.cx + self.hx, self.cy + self.hy, self.height])

    @property
    def footprint_area(self) -> float:
        """Ground area occupied (m^2)."""
        return 4.0 * self.hx * self.hy

    def to_backend_box(self) -> dict:
        """Spawn spec for the PyBullet backend: centre position + half extents.

        The box centre sits at ``height/2`` so the base rests on the ground.
        """
        return {
            "position": np.array([self.cx, self.cy, self.height / 2.0]),
            "half_extents": [self.hx, self.hy, self.height / 2.0],
        }


@dataclass
class PillarGenConfig:
    """Knobs for :func:`generate_pillar_field`.

    Clearances are **surface** distances, in metres.

    Attributes:
        count: how many pillars to attempt to place.
        field_radius: pillars are sampled within this radius of the origin.
        width_range: footprint full-width range, sampled per axis.
        height_range: pillar height range.
        lane_fraction: fraction of placement attempts aimed at a pursuit lane
            rather than sampled uniformly in the field. This is the knob that
            decides whether obstacles are *relevant* or merely present.
        lane_band: lateral offset range around a lane for lane-aimed attempts.
        lane_waypoints: how many of the target's leading waypoints define lanes.
        route_fraction: fraction of attempts placed alongside the target's own
            route instead. A disk around the origin only covers the opening of
            the chase: the target's waypoints are drawn from the whole dome, so
            it leaves any origin-centred field within seconds and the rest of
            the episode is flown in open air. Flanking its route keeps the
            pursuer weaving for the whole chase. ``route_fraction`` and
            ``lane_fraction`` are drawn from one uniform and so must sum to <= 1.
        route_band: how far from the route flanking pillars may stand. Must
            exceed ``clear_route``, which still holds — the corridor itself
            stays clear, the pillars line it.
        route_legs: how many leading route legs may be flanked.
        route_span: metres of route, measured from the target's spawn, that are
            actually flanked. Route legs run 100-250 m because waypoints are
            drawn from the whole dome, but a chase that ends in ~17 s only
            covers ~35 m of them at the target's 2 m/s. Flanking whole legs
            therefore spends most pillars where no episode ever flies. This
            truncates the flanked route to the stretch that is really contested.
        clear_spawn: minimum clearance from the pursuer's spawn point.
        clear_waypoint: minimum clearance from every target waypoint.
        clear_route: minimum clearance from every target route segment.
        clear_pillar: minimum gap between two pillars. Also the narrowest slot
            the field can present, so keep it comfortably above the airframe.
        max_attempts: rejection-sampling attempts per pillar.
    """

    count: int = 12
    field_radius: float = 80.0
    width_range: tuple[float, float] = (2.0, 6.0)
    height_range: tuple[float, float] = (14.0, 22.0)
    lane_fraction: float = 0.45
    lane_band: float = 4.0
    lane_waypoints: int = 3
    route_fraction: float = 0.35
    route_band: float = 9.0
    route_legs: int = 3
    route_span: float = 90.0
    clear_spawn: float = 6.0
    clear_waypoint: float = 4.0
    clear_route: float = 3.0
    clear_pillar: float = 4.0
    max_attempts: int = 400

    def considered_legs(
        self, waypoints: np.ndarray, loop: bool = True
    ) -> list[tuple[np.ndarray, np.ndarray]]:
        """The stretch of route this config flanks, as sub-segments.

        Walks the route from the target's spawn and stops after ``route_span``
        metres (or ``route_legs`` legs, whichever comes first), truncating the
        leg it stops inside. Returning sub-segments rather than whole legs is
        what keeps pillars in the contested stretch instead of smeared over a
        250 m leg the episode never reaches.
        """
        legs = _route_segments(waypoints, loop=loop)[: self.route_legs]
        out: list[tuple[np.ndarray, np.ndarray]] = []
        budget = float(self.route_span)
        for a, b in legs:
            if budget <= 0.0:
                break
            a = np.asarray(a, dtype=float)
            b = np.asarray(b, dtype=float)
            length = float(np.linalg.norm(b - a))
            if length < 1e-9:
                continue
            if length <= budget:
                out.append((a, b))
                budget -= length
            else:
                out.append((a, a + (budget / length) * (b - a)))
                budget = 0.0
        return out

    def contains(self, pillar: "Pillar", legs: list) -> bool:
        """Whether a pillar lies in the generator's region.

        The region is the union of the origin-centred field disk and a band of
        width ``route_band`` around the flanked route legs — so a pillar far
        out along the target's route is legal, while a pillar in neither place
        is not. Generator and audit share this one definition, so "outside the
        field" means the same thing in both.
        """
        if np.hypot(pillar.cx, pillar.cy) + max(pillar.hx, pillar.hy) <= self.field_radius + 1e-9:
            return True
        if self.route_fraction > 0.0:
            for a, b in legs:
                if segment_aabb_distance(a, b, pillar.lo, pillar.hi) <= self.route_band + 1e-9:
                    return True
        return False


@dataclass
class PillarField:
    """A generated field plus the provenance an audit needs.

    Attributes:
        pillars: the placed pillars.
        requested: how many were asked for (a shortfall means the invariants
            could not be satisfied — never silently padded).
        attempts: total rejection-sampling attempts consumed.
    """

    pillars: list[Pillar] = _dc_field(default_factory=list)
    requested: int = 0
    attempts: int = 0

    @property
    def shortfall(self) -> int:
        """How many requested pillars could not be placed legally."""
        return self.requested - len(self.pillars)

    def rects2d(self) -> list[tuple[np.ndarray, np.ndarray]]:
        """Footprints as (lo, hi) pairs for 2-D pathfinding."""
        return [(p.lo, p.hi) for p in self.pillars]

    def to_backend_boxes(self) -> list[dict]:
        """Spawn specs for the simulator backend."""
        return [p.to_backend_box() for p in self.pillars]


def _route_segments(waypoints: np.ndarray, loop: bool = True) -> list[tuple[np.ndarray, np.ndarray]]:
    """Consecutive waypoint pairs, including the closing leg when looping."""
    wps = np.asarray(waypoints, dtype=float)
    segs = [(wps[i], wps[i + 1]) for i in range(len(wps) - 1)]
    if loop and len(wps) > 2:
        segs.append((wps[-1], wps[0]))
    return segs


def generate_pillar_field(
    waypoints: np.ndarray,
    spawn: np.ndarray,
    cfg: PillarGenConfig,
    rng: np.random.Generator,
    loop: bool = True,
) -> PillarField:
    """Generate a pillar field that satisfies every hard invariant, or reports why not.

    Invariants enforced at placement time (so a generated field never needs
    repairing):

    1. footprint inside ``field_radius``;
    2. clearance >= ``clear_spawn`` from the pursuer spawn;
    3. clearance >= ``clear_waypoint`` from every target waypoint (3-D, so a
       short pillar under a high waypoint is correctly allowed);
    4. clearance >= ``clear_route`` from every target route segment, closing leg
       included — the target has no avoidance behaviour, so its corridor must be
       clear or the episode is broken rather than hard;
    5. gap >= ``clear_pillar`` from every already-placed pillar.

    Args:
        waypoints: (K, 3) the target's ordered route.
        spawn: (3,) the pursuer's spawn position.
        cfg: generator configuration.
        rng: numpy generator. Pass a *dedicated* stream, not the episode's main
            one, so that enabling obstacles does not shift the random draws that
            produce routes, wind and backend seeds — otherwise obstacle-free
            baselines stop being reproducible.
        loop: whether the target's route closes back to its first waypoint.

    Returns:
        A :class:`PillarField`. ``field.shortfall > 0`` means the requested
        density is geometrically impossible for this route; that is a finding
        about the configuration, not something to paper over.
    """
    wps = np.asarray(waypoints, dtype=float)
    spawn = np.asarray(spawn, dtype=float)
    segs = _route_segments(wps, loop=loop)
    lanes = [
        (spawn, wps[j])
        for j in range(min(cfg.lane_waypoints, len(wps)))
    ]

    legs = cfg.considered_legs(wps, loop=loop)
    placed: list[Pillar] = []
    attempts_total = 0

    for _ in range(cfg.count):
        for _ in range(cfg.max_attempts):
            attempts_total += 1

            hx = 0.5 * float(rng.uniform(*cfg.width_range))
            hy = 0.5 * float(rng.uniform(*cfg.width_range))
            height = float(rng.uniform(*cfg.height_range))

            u = float(rng.random())
            if legs and u < cfg.route_fraction:
                # Flank the target's own route: offset sideways by at least the
                # corridor clearance, so the route stays open but is lined.
                a, b = legs[int(rng.integers(len(legs)))]
                t = float(rng.uniform(0.05, 0.95))
                base = a[:2] + t * (b[:2] - a[:2])
                d = b[:2] - a[:2]
                n = np.linalg.norm(d)
                if n < 1e-6:
                    continue
                perp = np.array([-d[1], d[0]]) / n
                mag = float(rng.uniform(cfg.clear_route + 1.0, cfg.route_band))
                off = mag if rng.random() < 0.5 else -mag
                cx, cy = base + off * perp
            elif lanes and u < cfg.route_fraction + cfg.lane_fraction:
                # Aim at a pursuit lane: a point along it, pushed sideways.
                a, b = lanes[int(rng.integers(len(lanes)))]
                t = float(rng.uniform(0.15, 0.95))
                base = a[:2] + t * (b[:2] - a[:2])
                d = b[:2] - a[:2]
                n = np.linalg.norm(d)
                if n < 1e-6:
                    continue
                perp = np.array([-d[1], d[0]]) / n
                off = float(rng.uniform(-cfg.lane_band, cfg.lane_band))
                cx, cy = base + off * perp
            else:
                ang = rng.uniform(0.0, 2.0 * np.pi)
                rad = cfg.field_radius * np.sqrt(rng.uniform(0.0, 1.0))
                cx, cy = rad * np.cos(ang), rad * np.sin(ang)

            cand = Pillar(float(cx), float(cy), hx, hy, height)
            lo, hi = cand.lo, cand.hi

            # (1) inside the generator's region (field disk or route band).
            if not cfg.contains(cand, legs):
                continue
            # (2) pursuer spawn clearance.
            if point_aabb_distance(spawn, lo, hi) < cfg.clear_spawn:
                continue
            # (3) waypoint clearance.
            if any(point_aabb_distance(w, lo, hi) < cfg.clear_waypoint for w in wps):
                continue
            # (4) route-corridor clearance.
            if any(segment_aabb_distance(a, b, lo, hi) < cfg.clear_route for a, b in segs):
                continue
            # (5) mutual separation.
            if any(aabb_gap(lo, hi, p.lo, p.hi) < cfg.clear_pillar for p in placed):
                continue

            placed.append(cand)
            break

    return PillarField(pillars=placed, requested=cfg.count, attempts=attempts_total)
