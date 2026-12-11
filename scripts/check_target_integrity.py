#!/usr/bin/env python
"""L4 of the obstacle verification ladder: does the TARGET survive the field?

L1 proves the pillar field keeps a hard clearance from the target's *planned*
route. But the route is a polyline and the target is a physical drone: a
P-controller with momentum that cuts and overshoots corners, so the path it
actually flies leaves the polyline. If that deviation exceeds the clearance the
invariant kept, the target clips a pillar.

That failure is invisible everywhere else in the codebase.
``PyFlytChaseBackend.get_target_state`` returns ``collision=False``
unconditionally — the target's contacts are never tracked — so a target that
tumbles into a pillar produces no flag, no log line and no terminated episode.
The pursuer simply chases a wreck, and the run looks like a batch of
unremarkable misses. This script reads ``contact_array`` for the target drone
directly, which is the only way to see it.

The pursuer is held at a hover and the episode is stepped through the BACKEND
rather than through ``env.step``, so neither a pursuer crash nor an accidental
catch can cut the measurement short.

    scripts/check_target_integrity.py --episodes 60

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

from envs.obstacles.config import ObstacleEnvConfig                     # noqa: E402
from envs.obstacles.geometry import point_aabb_distance                 # noqa: E402
from envs.tasks.drone_obstacle_chase_env import DroneObstacleChaseEnv   # noqa: E402

# Precommitted. The flown path must keep enough of the planned corridor that
# the airframe itself fits, with margin for the control error that is the whole
# point of measuring this.
GATES = {
    "pillar_contact_episodes": ("==", 0),
    "ground_contact_episodes": ("==", 0),
    "flown_clearance_min": (">=", 0.5),
    "flown_clearance_p1": (">=", 1.0),
}

_HOVER = np.zeros(3, dtype=np.float32)


def run_episode(env: DroneObstacleChaseEnv, seed: int, steps: int) -> dict:
    """Fly one episode with a hovering pursuer; measure the target's margins."""
    env.reset(seed=seed)
    av = env.backend._aviary
    target_id = env.backend._target_id
    pillar_ids = env.backend.pillar_ids
    pillars = env.pillar_field.pillars
    boxes = [(p.lo, p.hi) for p in pillars]

    hit_pillar = False
    hit_ground = False
    min_clearance = float("inf")
    waypoints_reached = 0
    positions = []

    for _ in range(steps):
        env.backend.apply_action(_HOVER)
        # The target's own controller, verbatim from the env.
        env.backend.set_target_action(env._target_command())
        env.backend.step_simulation()

        tgt = env.backend.get_target_state()
        positions.append(tgt.position.copy())
        if env._plan.advance_if_reached(tgt.position):
            waypoints_reached += 1

        if av.contact_array is not None:
            if av.contact_array[target_id][av.planeId]:
                hit_ground = True
            for pid in pillar_ids:
                if av.contact_array[target_id][pid]:
                    hit_pillar = True
                    break

        for lo, hi in boxes:
            d = point_aabb_distance(tgt.position, lo, hi)
            if d < min_clearance:
                min_clearance = d
        if hit_pillar or hit_ground:
            break

    return {
        "seed": seed,
        "hit_pillar": hit_pillar,
        "hit_ground": hit_ground,
        "min_clearance": None if min_clearance == float("inf") else float(min_clearance),
        "waypoints_reached": waypoints_reached,
        "steps": len(positions),
        "n_pillars": len(pillars),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default="configs/target/chase_pillars_l1.yaml")
    ap.add_argument("--episodes", type=int, default=60)
    ap.add_argument("--steps", type=int, default=900,
                    help="agent steps per episode (900 = 30 s, well past the "
                         "~17 s typical interception)")
    ap.add_argument("--seed-base", type=int, default=91000,
                    help="disjoint from every eval and audit seed bank")
    ap.add_argument("--json", default=None)
    args = ap.parse_args()

    cfg = ObstacleEnvConfig.from_yaml(args.config)
    cfg.observe_depth = False  # irrelevant here and dominates the step cost

    env = DroneObstacleChaseEnv(config=cfg)
    t0 = time.time()
    rows = []
    for k in range(args.episodes):
        rows.append(run_episode(env, args.seed_base + k, args.steps))
        if (k + 1) % 10 == 0:
            print(f"  ... {k + 1}/{args.episodes} episodes ({time.time() - t0:.0f}s)",
                  flush=True)
    env.close()

    clears = [r["min_clearance"] for r in rows if r["min_clearance"] is not None]
    summary = {
        "episodes": len(rows),
        "steps_per_episode": args.steps,
        "pillar_contact_episodes": int(sum(r["hit_pillar"] for r in rows)),
        "ground_contact_episodes": int(sum(r["hit_ground"] for r in rows)),
        "flown_clearance_min": float(min(clears)) if clears else float("nan"),
        "flown_clearance_p1": float(np.percentile(clears, 1)) if clears else float("nan"),
        "flown_clearance_p5": float(np.percentile(clears, 5)) if clears else float("nan"),
        "flown_clearance_median": float(np.median(clears)) if clears else float("nan"),
        "planned_clear_route": cfg.pillar_clear_route,
        "waypoints_reached_mean": float(np.mean([r["waypoints_reached"] for r in rows])),
        "elapsed_s": time.time() - t0,
        "config": args.config,
    }

    gates = []
    for name, (op, bound) in GATES.items():
        val = summary[name]
        ok = {"==": val == bound, "<=": val <= bound, ">=": val >= bound}[op]
        gates.append((name, ok, f"{val:.4g} (gate {op} {bound})"))

    print()
    print(f"target route integrity — {args.config}")
    print(f"  {summary['episodes']} episodes x {args.steps} steps, "
          f"{summary['elapsed_s']:.0f}s, "
          f"{summary['waypoints_reached_mean']:.1f} waypoints reached per episode")
    print()
    print("  GATES")
    for name, ok, detail in gates:
        print(f"    [{'PASS' if ok else 'FAIL'}] {name:26s} {detail}")
    print()
    print("  CONTEXT (not gated)")
    print(f"    planned route clearance    {summary['planned_clear_route']:.2f} m "
          f"(what L1 guaranteed for the POLYLINE)")
    print(f"    flown clearance            min {summary['flown_clearance_min']:.2f} m  "
          f"p1 {summary['flown_clearance_p1']:.2f} m  "
          f"p5 {summary['flown_clearance_p5']:.2f} m  "
          f"median {summary['flown_clearance_median']:.2f} m")
    eaten = summary["planned_clear_route"] - summary["flown_clearance_min"]
    print(f"    control error eats         {eaten:.2f} m of the planned corridor")
    print()
    all_pass = all(ok for _, ok, _ in gates)
    print(f"  VERDICT: {'PASS' if all_pass else 'FAIL'}")

    if args.json:
        Path(args.json).parent.mkdir(parents=True, exist_ok=True)
        with open(args.json, "w") as f:
            json.dump({"summary": summary,
                       "gates": [{"name": n, "passed": o, "detail": d} for n, o, d in gates],
                       "rows": rows}, f, indent=2)
        print(f"  wrote {args.json}")
    return 0 if all_pass else 1


if __name__ == "__main__":
    raise SystemExit(main())
