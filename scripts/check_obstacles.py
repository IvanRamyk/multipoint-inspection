#!/usr/bin/env python
"""Audit an obstacle generator geometrically, over thousands of seeds, no physics.

This is level L1 of the obstacle verification ladder. It answers "are the
obstacles generated *well*?" with numbers rather than screenshots, and it costs
seconds — so it runs before a single GPU-hour is spent.

Two classes of check, and the distinction matters:

**Hard invariants** must hold on every seed. A single violation is a bug, not a
statistic: a pillar overlapping the pursuer's spawn means episodes that
terminate at step 0 with the full collision penalty and no log line; a pillar on
the target's route means the target drone (a P-controller with no avoidance)
flies into it and the episode is broken rather than hard.

**Distributional criteria** have target *bands*, because both tails are failures
in different ways. A field no path ever has to deviate around is decoration that
costs compute and teaches nothing; a field that quadruples every path is a maze,
not a chase. The gate that catches the first failure is the detour ratio — the
shortest obstacle-free path over the straight line — and it is the single most
informative number here.

Usage:
    scripts/check_obstacles.py --config configs/target/chase_pursuit_big_v3.yaml \\
        --seeds 2000 --json /tmp/obstacle_audit.json

Exit code is 0 only when every gate passes.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from envs.core.config import EnvConfig                      # noqa: E402
from envs.obstacles.geometry import (                        # noqa: E402
    aabb_gap,
    grid_corridor_radius,
    grid_shortest_path,
    path_min_clearance,
    point_aabb_distance,
    segment_aabb_distance,
)
from envs.obstacles.pillars import (                         # noqa: E402
    PillarGenConfig,
    _route_segments,
    generate_pillar_field,
)
from envs.targets.waypoint_plan import WaypointPlan          # noqa: E402


# -- Precommitted gates -------------------------------------------------------
# Written before any number from this generator was seen. Changing one is an
# override on the record, not an edit (see experiments/constitution.md).
GATES = {
    # Hard invariants: zero tolerance.
    "violations_total": ("==", 0),
    "connectivity_failures": ("==", 0),
    "determinism_mismatches": ("==", 0),
    # The generator must be able to satisfy the requested density.
    "shortfall_seed_frac": ("<=", 0.05),
    # Relevance: the naive straight-line pursuit must actually be lethal often
    # enough to be worth learning around. This — not the detour ratio — is the
    # difficulty mechanism of a sparse pillar field: going around an isolated
    # pillar costs well under 1% of path length, but failing to costs the full
    # collision penalty. A field can be genuinely hard while lengthening no
    # path at all, so bite is gated on blocked sight-lines, and path length is
    # gated only from above, as an anti-maze guard.
    "lane_encounters_median": (">=", 1.0),
    "los_blocked_frac": (">=", 0.50),
    # Anti-maze: obstacles must not turn interception into a labyrinth.
    "detour_p95": ("<=", 2.50),
    # Fairness: the airframe must fit through what it is asked to thread.
    # NB this is the WIDEST available corridor, not the clearance along the
    # shortest path. The latter is pinned to whatever inflation radius A* ran
    # with and therefore cannot measure whether the drone has room — a gate
    # written against it is unsatisfiable by construction, whatever the field
    # looks like. Kept below as context only.
    "corridor_radius_p5": (">=", 2.0),
    # The field must pose a LATERAL problem. There is no altitude ceiling in the
    # chase reward, so if climbing over the whole field is the shorter path the
    # agent will simply do that and the obstacles are bypassed rather than
    # solved. When a denser rung trips this gate, a ceiling term becomes
    # mandatory rather than optional.
    "overfly_cheaper_frac": ("<=", 0.20),
}


def _obstacle_rng(seed: int) -> np.random.Generator:
    """A dedicated RNG stream for obstacles, derived from the episode seed.

    Deliberately *not* the episode's main generator: drawing obstacle samples
    from that stream would shift every subsequent draw (route, wind, backend
    seed), so obstacle-free baselines would stop reproducing. Every chase config
    in the repo currently sets ``num_obstacles: 0``, which consumes no draws at
    all — that clean slate is worth preserving.
    """
    return np.random.default_rng(np.random.SeedSequence([int(seed), 0xB57AC1E]))


def _route_for_seed(cfg: EnvConfig, seed: int) -> WaypointPlan:
    """Reproduce exactly the route ``DroneChaseEnv.reset(seed=seed)`` would build."""
    from gymnasium.utils import seeding

    rng, _ = seeding.np_random(seed)
    return WaypointPlan.sample(
        n=cfg.chase_num_waypoints,
        dome_size=cfg.flight_dome_size,
        rng=rng,
        min_separation=cfg.chase_min_separation,
        altitude_range=(cfg.target_altitude_min, cfg.target_altitude_max),
        method=cfg.chase_ordering,
        reach=cfg.chase_waypoint_reach,
        loop=True,
        spawn_radius=cfg.chase_spawn_radius,
    )


def audit_seed(
    cfg: EnvConfig,
    gen: PillarGenConfig,
    seed: int,
    inflate: float,
    probe: float,
    ceiling: float | None,
    resolution: float,
    with_paths: bool,
) -> dict:
    """Generate one seed's field and measure every invariant and statistic on it.

    The invariants are re-derived here from the geometry primitives rather than
    trusted from the generator's own accept/reject decisions — a generator that
    validates itself proves nothing.
    """
    plan = _route_for_seed(cfg, seed)
    wps = plan.waypoints.astype(float)
    spawn = np.array(cfg.base_position, dtype=float)
    field = generate_pillar_field(wps, spawn, gen, _obstacle_rng(seed), loop=True)
    segs = _route_segments(wps, loop=True)
    legs = gen.considered_legs(wps, loop=True)

    # -- Hard invariants, re-derived ---------------------------------------
    v = {
        "outside_field": 0,
        "spawn_clearance": 0,
        "waypoint_clearance": 0,
        "route_clearance": 0,
        "pillar_overlap": 0,
        "not_grounded": 0,
    }
    for i, p in enumerate(field.pillars):
        lo, hi = p.lo, p.hi
        if not gen.contains(p, legs):
            v["outside_field"] += 1
        if point_aabb_distance(spawn, lo, hi) < gen.clear_spawn - 1e-6:
            v["spawn_clearance"] += 1
        if any(point_aabb_distance(w, lo, hi) < gen.clear_waypoint - 1e-6 for w in wps):
            v["waypoint_clearance"] += 1
        if any(
            segment_aabb_distance(a, b, lo, hi) < gen.clear_route - 1e-6
            for a, b in segs
        ):
            v["route_clearance"] += 1
        if any(
            aabb_gap(lo, hi, q.lo, q.hi) < gen.clear_pillar - 1e-6
            for q in field.pillars[i + 1 :]
        ):
            v["pillar_overlap"] += 1
        if abs(lo[2]) > 1e-9:
            v["not_grounded"] += 1

    rects = field.rects2d()

    # -- Relevance ----------------------------------------------------------
    # The initial pursuit lane: pursuer spawn -> the target's own spawn. This is
    # the chord a lead-pursuit policy actually flies, as opposed to the target's
    # route, which the invariants above keep clear.
    lane_a, lane_b = spawn, wps[0]
    lane_encounters = sum(
        1 for p in field.pillars
        if segment_aabb_distance(lane_a, lane_b, p.lo, p.hi) < probe
    )
    los_blocked = any(
        segment_aabb_distance(lane_a, lane_b, p.lo, p.hi) <= 0.0 for p in field.pillars
    )

    # -- Bite ---------------------------------------------------------------
    detour = None
    clearance = None
    corridor = None
    connected = True
    if with_paths:
        # grid_shortest_path returns the octile free-space reference measured
        # on the SAME grid, so the ratio is free of discretisation bias (see its
        # docstring — an earlier version of this audit divided by the Euclidean
        # straight line and reported a 6.8% median "detour" that was entirely
        # grid artefact).
        length, free_length, path = grid_shortest_path(
            spawn[:2], lane_b[:2], rects, inflate=inflate, resolution=resolution
        )
        if length is None:
            connected = False
        else:
            detour = length / max(free_length, 1e-6)
            clearance = path_min_clearance(path, rects)
        corridor = grid_corridor_radius(
            spawn[:2], lane_b[:2], rects, resolution=resolution
        )

    overfly = (
        float(np.mean([p.height < ceiling for p in field.pillars]))
        if ceiling is not None and field.pillars
        else None
    )
    over_ratio = overfly_ratio(lane_a, lane_b, field.pillars, inflate)
    footprint = sum(p.footprint_area for p in field.pillars)

    return {
        "seed": seed,
        "n_pillars": len(field.pillars),
        "shortfall": field.shortfall,
        "attempts": field.attempts,
        "violations": v,
        "violations_total": int(sum(v.values())),
        "lane_encounters": lane_encounters,
        "los_blocked": bool(los_blocked),
        "detour": detour,
        "path_clearance": clearance,
        "corridor_radius": corridor,
        "connected": connected,
        "overfly_frac": overfly,
        "overfly_ratio": over_ratio,
        "overfly_cheaper": (
            None if detour is None else bool(over_ratio < detour - 1e-9)
        ),
        "occupancy": footprint / (np.pi * gen.field_radius ** 2),
        "initial_separation": float(np.linalg.norm(wps[0] - spawn)),
    }


def overfly_ratio(
    a: np.ndarray, b: np.ndarray, pillars, inflate: float, safety: float = 1.5
) -> float:
    """Path-length ratio of the cheapest "just climb over everything" strategy.

    A pillar field is only a *lateral* navigation problem if going around is
    cheaper than going over. Nothing in the chase reward or the simulator caps
    altitude — the dome is not a physical boundary (see AGENTS.md gotcha 3) and
    there is no ceiling term to mirror ``pursuer_ground_penalty`` — so climbing
    is always legal. Whether it is *attractive* is a question about path length,
    and this computes it instead of assuming it.

    The strategy modelled: climb to just above the tallest pillar blocking the
    lane, traverse the whole blocked span at that altitude, descend to the goal.
    Both endpoints sit at the target's low altitude, so the climb is paid twice,
    which is what makes overflying expensive for a *sparse* field and cheap for
    a dense one — one climb clears any number of pillars.

    Args:
        a: (3,) lane start (pursuer spawn).
        b: (3,) lane end (target spawn).
        pillars: the field's pillars.
        inflate: lateral distance from the lane that counts as blocking.
        safety: metres of clearance kept above the tallest blocker.

    Returns:
        Ratio of the overfly path length to the straight-line distance; 1.0
        when nothing blocks the lane.
    """
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    d = b - a
    span = float(np.linalg.norm(d))
    if span < 1e-6:
        return 1.0

    blockers = [
        p for p in pillars
        if segment_aabb_distance(a, b, p.lo, p.hi) < inflate
    ]
    if not blockers:
        return 1.0

    # Where along the lane the blocked span starts and ends.
    ts = []
    for p in blockers:
        for corner_x in (p.cx - p.hx, p.cx + p.hx):
            for corner_y in (p.cy - p.hy, p.cy + p.hy):
                t = float(np.dot(np.array([corner_x, corner_y]) - a[:2], d[:2])
                          / max(np.dot(d[:2], d[:2]), 1e-9))
                ts.append(np.clip(t, 0.0, 1.0))
    t0, t1 = min(ts), max(ts)
    h = max(p.height for p in blockers) + safety

    apex0 = a + t0 * d
    apex1 = a + t1 * d
    apex0 = np.array([apex0[0], apex0[1], h])
    apex1 = np.array([apex1[0], apex1[1], h])
    length = (
        float(np.linalg.norm(apex0 - a))
        + float(np.linalg.norm(apex1 - apex0))
        + float(np.linalg.norm(b - apex1))
    )
    return length / span


def _pct(xs: list[float], q: float) -> float:
    return float(np.percentile(xs, q)) if xs else float("nan")


def summarize(rows: list[dict], determinism_mismatches: int) -> dict:
    """Aggregate per-seed audits into the numbers the gates are written against."""
    detours = [r["detour"] for r in rows if r["detour"] is not None]
    clears = [r["path_clearance"] for r in rows if r["path_clearance"] is not None]
    corridors = [r["corridor_radius"] for r in rows if r["corridor_radius"] is not None]
    overflies = [r["overfly_frac"] for r in rows if r["overfly_frac"] is not None]
    over_ratios = [r["overfly_ratio"] for r in rows if r["overfly_ratio"] is not None]
    cheaper = [r["overfly_cheaper"] for r in rows if r["overfly_cheaper"] is not None]
    n = len(rows)
    return {
        "seeds": n,
        "violations_total": int(sum(r["violations_total"] for r in rows)),
        "violations_by_kind": {
            k: int(sum(r["violations"][k] for r in rows)) for k in rows[0]["violations"]
        },
        "connectivity_failures": int(sum(not r["connected"] for r in rows)),
        "determinism_mismatches": determinism_mismatches,
        "shortfall_seed_frac": float(np.mean([r["shortfall"] > 0 for r in rows])),
        "pillars_mean": float(np.mean([r["n_pillars"] for r in rows])),
        "attempts_mean": float(np.mean([r["attempts"] for r in rows])),
        "lane_encounters_median": float(np.median([r["lane_encounters"] for r in rows])),
        "lane_encounters_mean": float(np.mean([r["lane_encounters"] for r in rows])),
        "lane_encounters_zero_frac": float(np.mean([r["lane_encounters"] == 0 for r in rows])),
        "los_blocked_frac": float(np.mean([r["los_blocked"] for r in rows])),
        "detour_median": _pct(detours, 50),
        "detour_p95": _pct(detours, 95),
        "detour_max": float(max(detours)) if detours else float("nan"),
        "detour_no_bite_frac": float(np.mean([d < 1.01 for d in detours])) if detours else 1.0,
        "path_clearance_p5": _pct(clears, 5),
        "path_clearance_median": _pct(clears, 50),
        "corridor_radius_p5": _pct(corridors, 5),
        "corridor_radius_median": _pct(corridors, 50),
        "corridor_radius_min": float(min(corridors)) if corridors else float("nan"),
        "overfly_frac": float(np.mean(overflies)) if overflies else None,
        "overfly_ratio_median": _pct(over_ratios, 50),
        "overfly_cheaper_frac": float(np.mean(cheaper)) if cheaper else 0.0,
        "occupancy_mean": float(np.mean([r["occupancy"] for r in rows])),
        "initial_separation_mean": float(np.mean([r["initial_separation"] for r in rows])),
    }


def check_gates(summary: dict) -> list[tuple[str, bool, str]]:
    """Evaluate every precommitted gate. Returns (name, passed, detail) rows."""
    out = []
    for name, (op, bound) in GATES.items():
        val = summary.get(name)
        if val is None or (isinstance(val, float) and np.isnan(val)):
            out.append((name, False, f"missing (gate {op} {bound})"))
            continue
        ok = {
            "==": val == bound,
            "<=": val <= bound,
            ">=": val >= bound,
        }[op]
        out.append((name, ok, f"{val:.4g} (gate {op} {bound})"))
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default="configs/target/chase_pursuit_big_v3.yaml",
                    help="env config whose route distribution to audit against")
    ap.add_argument("--seeds", type=int, default=2000)
    ap.add_argument("--seed-base", type=int, default=0,
                    help="first seed; keep audit seeds disjoint from eval seed banks")
    ap.add_argument("--count", type=int, default=12, help="pillars per episode")
    ap.add_argument("--field-radius", type=float, default=80.0)
    ap.add_argument("--width", type=float, nargs=2, default=[2.0, 6.0])
    ap.add_argument("--height", type=float, nargs=2, default=[14.0, 22.0])
    ap.add_argument("--lane-fraction", type=float, default=0.45)
    ap.add_argument("--lane-band", type=float, default=4.0)
    ap.add_argument("--route-fraction", type=float, default=0.35)
    ap.add_argument("--route-band", type=float, default=9.0)
    ap.add_argument("--clear-spawn", type=float, default=6.0)
    ap.add_argument("--clear-waypoint", type=float, default=4.0)
    ap.add_argument("--clear-route", type=float, default=3.0)
    ap.add_argument("--clear-pillar", type=float, default=4.0)
    ap.add_argument("--inflate", type=float, default=1.0,
                    help="airframe radius + safety used when testing passability")
    ap.add_argument("--probe", type=float, default=6.0,
                    help="distance from the pursuit lane that counts as an encounter")
    ap.add_argument("--ceiling", type=float, default=12.0,
                    help="candidate altitude cap; reports the overfly loophole")
    ap.add_argument("--resolution", type=float, default=1.0, help="A* grid cell (m)")
    ap.add_argument("--no-paths", action="store_true",
                    help="skip pathfinding (invariants only; much faster)")
    ap.add_argument("--json", default=None)
    args = ap.parse_args()

    cfg = EnvConfig.from_yaml(args.config)
    gen = PillarGenConfig(
        count=args.count,
        field_radius=args.field_radius,
        width_range=tuple(args.width),
        height_range=tuple(args.height),
        lane_fraction=args.lane_fraction,
        lane_band=args.lane_band,
        route_fraction=args.route_fraction,
        route_band=args.route_band,
        clear_spawn=args.clear_spawn,
        clear_waypoint=args.clear_waypoint,
        clear_route=args.clear_route,
        clear_pillar=args.clear_pillar,
    )

    t0 = time.time()
    rows = []
    for k in range(args.seeds):
        rows.append(audit_seed(
            cfg, gen, args.seed_base + k, args.inflate, args.probe,
            args.ceiling, args.resolution, not args.no_paths,
        ))
        if (k + 1) % 250 == 0:
            print(f"  ... {k + 1}/{args.seeds} seeds ({time.time() - t0:.0f}s)", flush=True)

    # Determinism: regenerate a sample of seeds and require identical fields.
    mismatches = 0
    for seed in [args.seed_base + i for i in range(0, min(args.seeds, 50))]:
        plan = _route_for_seed(cfg, seed)
        spawn = np.array(cfg.base_position, dtype=float)
        a = generate_pillar_field(plan.waypoints.astype(float), spawn, gen, _obstacle_rng(seed))
        b = generate_pillar_field(plan.waypoints.astype(float), spawn, gen, _obstacle_rng(seed))
        if a.pillars != b.pillars:
            mismatches += 1

    summary = summarize(rows, mismatches)
    summary["elapsed_s"] = time.time() - t0
    summary["config"] = args.config
    summary["generator"] = gen.__dict__.copy()

    gates = check_gates(summary)
    all_pass = all(ok for _, ok, _ in gates)

    print()
    print(f"obstacle audit — {args.config}")
    print(f"  {summary['seeds']} seeds, {summary['elapsed_s']:.0f}s, "
          f"{summary['pillars_mean']:.1f} pillars/episode "
          f"({summary['attempts_mean']:.0f} attempts), "
          f"occupancy {summary['occupancy_mean'] * 100:.1f}% of the field disk")
    print(f"  initial pursuer-target separation {summary['initial_separation_mean']:.1f} m")
    print()
    print("  HARD INVARIANTS")
    for k, n in summary["violations_by_kind"].items():
        print(f"    {k:22s} {n}")
    print()
    print("  GATES")
    for name, ok, detail in gates:
        print(f"    [{'PASS' if ok else 'FAIL'}] {name:26s} {detail}")
    print()
    print("  CONTEXT (not gated)")
    print(f"    lane encounters mean       {summary['lane_encounters_mean']:.2f}"
          f"  (zero on {summary['lane_encounters_zero_frac'] * 100:.1f}% of seeds)")
    print(f"    detour ratio               median {summary['detour_median']:.3f}"
          f"  p95 {summary['detour_p95']:.3f}  max {summary['detour_max']:.3f}")
    print(f"    corridor half-width        p5 {summary['corridor_radius_p5']:.2f} m"
          f"  median {summary['corridor_radius_median']:.2f} m"
          f"  min {summary['corridor_radius_min']:.2f} m")
    print(f"    shortest-path clearance    p5 {summary['path_clearance_p5']:.2f} m"
          f"  (pinned to --inflate {args.inflate:.2f}; diagnostic only)")
    print(f"    overfly path ratio         median {summary['overfly_ratio_median']:.3f}"
          f"  (cheaper than going around on "
          f"{summary['overfly_cheaper_frac'] * 100:.1f}% of seeds)")
    if summary["overfly_frac"] is not None:
        print(f"    overflyable below {args.ceiling:.0f} m      "
              f"{summary['overfly_frac'] * 100:.1f}% of pillars")
    print()
    print(f"  VERDICT: {'PASS' if all_pass else 'FAIL'}")

    if args.json:
        Path(args.json).parent.mkdir(parents=True, exist_ok=True)
        with open(args.json, "w") as f:
            json.dump({"summary": summary, "gates": [
                {"name": n, "passed": ok, "detail": d} for n, ok, d in gates
            ], "rows": rows}, f, indent=2, default=str)
        print(f"  wrote {args.json}")

    return 0 if all_pass else 1


if __name__ == "__main__":
    raise SystemExit(main())
