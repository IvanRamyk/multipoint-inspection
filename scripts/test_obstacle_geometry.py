#!/usr/bin/env python
"""L0 of the obstacle verification ladder: the geometry predicates themselves.

Every distributional claim the obstacle audit makes rests on these primitives,
so they are checked against hand-computable geometry first. Runs in under a
second and needs no simulator.

    scripts/test_obstacle_geometry.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from envs.obstacles.geometry import (  # noqa: E402
    aabb_gap,
    grid_corridor_radius,
    grid_shortest_path,
    point_aabb_distance,
    segment_aabb_distance,
)
from envs.obstacles.pillars import (  # noqa: E402
    PillarGenConfig,
    generate_pillar_field,
)

_FAILURES: list[str] = []


def check(name: str, got, want, tol: float = 1e-6) -> None:
    """Assert approximate equality and record rather than raise, so all cases run."""
    if want is None:
        ok = got is None
    elif got is None:
        ok = False
    else:
        ok = abs(float(got) - float(want)) <= tol
    status = "ok  " if ok else "FAIL"
    print(f"  [{status}] {name:48s} got {got!r}  want {want!r}")
    if not ok:
        _FAILURES.append(name)


def _box(x0, y0, x1, y1, h=20.0):
    return (np.array([x0, y0, 0.0]), np.array([x1, y1, h]))


def test_point_and_gap() -> None:
    print("point / gap predicates")
    lo, hi = np.array([5.0, -1.0, 0.0]), np.array([7.0, 1.0, 20.0])
    check("point inside box -> 0", point_aabb_distance(np.array([6.0, 0.0, 5.0]), lo, hi), 0.0)
    check("point 3 m to the side", point_aabb_distance(np.array([6.0, 4.0, 5.0]), lo, hi), 3.0)
    check("point 5 m above the top", point_aabb_distance(np.array([6.0, 0.0, 25.0]), lo, hi), 5.0)
    # Corner case: 3 m past the +x face and 3 m past the +y face -> sqrt(18).
    check("point on a corner diagonal",
          point_aabb_distance(np.array([10.0, 4.0, 5.0]), lo, hi), np.sqrt(18.0))
    check("box gap 2 m", aabb_gap(lo, hi, np.array([9.0, -1.0, 0.0]), np.array([11.0, 1.0, 20.0])), 2.0)
    check("boxes overlapping -> 0",
          aabb_gap(lo, hi, np.array([6.0, -1.0, 0.0]), np.array([8.0, 1.0, 20.0])), 0.0)


def test_segment() -> None:
    print("segment vs box")
    lo, hi = np.array([5.0, -1.0, 0.0]), np.array([7.0, 1.0, 20.0])
    check("segment through the box -> 0",
          segment_aabb_distance(np.array([0.0, 0.0, 5.0]), np.array([12.0, 0.0, 5.0]), lo, hi), 0.0)
    check("segment 3 m beside",
          segment_aabb_distance(np.array([0.0, 4.0, 5.0]), np.array([12.0, 4.0, 5.0]), lo, hi), 3.0)
    check("segment 5 m over the 20 m top",
          segment_aabb_distance(np.array([0.0, 0.0, 25.0]), np.array([12.0, 0.0, 25.0]), lo, hi), 5.0)
    check("segment ending short of the box",
          segment_aabb_distance(np.array([0.0, 0.0, 5.0]), np.array([2.0, 0.0, 5.0]), lo, hi), 3.0)
    # A short pillar must NOT conflict with a waypoint above it: this is why the
    # clearance test is 3-D and not a footprint test.
    short = (np.array([5.0, -1.0, 0.0]), np.array([7.0, 1.0, 4.0]))
    check("waypoint 6 m above a 4 m pillar",
          point_aabb_distance(np.array([6.0, 0.0, 10.0]), *short), 6.0)


def test_pathfinding() -> None:
    print("pathfinding: detour and corridor")
    start, goal = np.array([0.0, 0.0]), np.array([20.0, 0.0])

    def room(w):
        """A closed room whose only exit is a doorway of half-width ``w``."""
        return [
            _box(-11, -11, -10, 11), _box(-11, 10, 11, 11), _box(-11, -11, 11, -10),
            _box(10, -11, 11, -w), _box(10, w, 11, 11),
        ]

    for w in (3.0, 1.5, 0.5):
        check(f"corridor radius through a {2 * w:.0f} m doorway",
              grid_corridor_radius(start, goal, room(w), resolution=0.25, margin=12.0, cap=12.0),
              w, tol=0.13)

    sealed = [_box(-11, -11, -10, 11), _box(-11, 10, 11, 11),
              _box(-11, -11, 11, -10), _box(10, -11, 11, 11)]
    length, _, _ = grid_shortest_path(start, goal, sealed, inflate=0.5,
                                      resolution=0.25, margin=12.0)
    check("sealed room has no path", length, None)
    check("sealed room corridor radius 0",
          grid_corridor_radius(start, goal, sealed, resolution=0.25, margin=12.0, cap=12.0), 0.0)

    # The free-space reference must be the octile distance on the same grid, so
    # an empty field has a detour ratio of exactly 1 — including on an oblique
    # heading, where dividing by the Euclidean straight line would report ~1.08.
    for gx, gy in ((20.0, 0.0), (20.0, 9.0), (17.0, 13.0)):
        L, free, _ = grid_shortest_path(start, np.array([gx, gy]), [],
                                        inflate=1.0, resolution=0.5)
        check(f"empty field detour ratio at ({gx:.0f},{gy:.0f})", L / free, 1.0, tol=1e-6)

    # An isolated pillar squarely on an oblique line does NOT lengthen the
    # octile path, and that is a true property of the metric rather than a bug:
    # on an 8-connected grid the free-space geodesic is massively degenerate
    # (diagonal steps can be reordered at will), so a small obstacle is routed
    # around for free. The practical consequence is recorded here because it
    # decides how the audit is gated: detour ratio cannot detect sparse
    # obstacles, so bite is gated on blocked sight-lines and detour is used
    # only as an upper bound against mazes.
    small = [_box(8.0, 2.0, 12.0, 6.0)]
    L, free, _ = grid_shortest_path(start, np.array([20.0, 9.0]), small,
                                    inflate=1.0, resolution=0.5)
    check("isolated pillar costs no octile length", L / free, 1.0, tol=1e-6)

    # A wall that blocks every geodesic must lengthen it, so the metric is not
    # simply blind to obstacles. The wall has to reach ABOVE the staircase
    # envelope of the geodesic family (here y = 9 at the goal), not merely
    # across the straight line — a wall to y = 6 is still routed around for
    # free, which is the same degeneracy as the isolated pillar above.
    wall = [_box(8.0, -40.0, 12.0, 20.0)]
    L, free, _ = grid_shortest_path(start, np.array([20.0, 9.0]), wall,
                                    inflate=1.0, resolution=0.5)
    check("a blocking wall does lengthen the path", float(L / free > 1.02), 1.0)


def test_generator_invariants() -> None:
    print("generator: invariants hold and placement is deterministic")
    rng = np.random.default_rng(7)
    wps = np.array([[20.0, 0.0, 5.0], [40.0, 20.0, 6.0], [10.0, 40.0, 4.0],
                    [-20.0, 10.0, 7.0]], dtype=float)
    spawn = np.array([0.0, 0.0, 1.0])
    cfg = PillarGenConfig(count=20, field_radius=60.0)

    a = generate_pillar_field(wps, spawn, cfg, np.random.default_rng(7))
    b = generate_pillar_field(wps, spawn, cfg, np.random.default_rng(7))
    check("same seed -> identical field", float(a.pillars == b.pillars), 1.0)
    check("grounded: every base at z=0",
          float(all(p.lo[2] == 0.0 for p in a.pillars)), 1.0)
    check("spawn clearance respected",
          float(min(point_aabb_distance(spawn, p.lo, p.hi) for p in a.pillars) >= cfg.clear_spawn),
          1.0)
    worst_wp = min(point_aabb_distance(w, p.lo, p.hi) for p in a.pillars for w in wps)
    check("waypoint clearance respected", float(worst_wp >= cfg.clear_waypoint), 1.0)
    segs = [(wps[i], wps[i + 1]) for i in range(len(wps) - 1)] + [(wps[-1], wps[0])]
    worst_seg = min(segment_aabb_distance(s, e, p.lo, p.hi) for p in a.pillars for s, e in segs)
    check("route clearance respected", float(worst_seg >= cfg.clear_route), 1.0)
    worst_gap = min(
        aabb_gap(p.lo, p.hi, q.lo, q.hi)
        for i, p in enumerate(a.pillars) for q in a.pillars[i + 1:]
    )
    check("mutual separation respected", float(worst_gap >= cfg.clear_pillar), 1.0)

    # A density that cannot fit must be REPORTED, never silently padded.
    tight = PillarGenConfig(count=200, field_radius=25.0, clear_pillar=10.0)
    f = generate_pillar_field(wps, spawn, tight, np.random.default_rng(1))
    check("impossible density reports a shortfall", float(f.shortfall > 0), 1.0)
    check("shortfall accounting is consistent",
          float(len(f.pillars) + f.shortfall == f.requested), 1.0)

    # Backend hand-off: the box centre must sit at height/2 so the base is grounded.
    p0 = a.pillars[0]
    box = p0.to_backend_box()
    check("backend box centre at height/2", box["position"][2], p0.height / 2.0)
    check("backend half-extent z", box["half_extents"][2], p0.height / 2.0)


def main() -> int:
    for t in (test_point_and_gap, test_segment, test_pathfinding, test_generator_invariants):
        t()
        print()
    if _FAILURES:
        print(f"FAILED: {len(_FAILURES)} check(s): {', '.join(_FAILURES)}")
        return 1
    print("all geometry checks passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
