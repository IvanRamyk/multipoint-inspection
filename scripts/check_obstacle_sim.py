#!/usr/bin/env python
"""L3/L6 of the obstacle verification ladder: the field as PyBullet actually builds it.

L1 proved the field is geometrically sound; this proves the simulator agrees.
Geometry that is correct in numpy and wrong in the physics engine is a very
cheap way to burn a GPU budget, so the two are checked separately:

* every pillar's real PyBullet AABB rests on the ground plane and matches the
  footprint the generator asked for;
* no episode begins in collision — a pillar overlapping the spawn would end
  episodes at step 0 with the full collision penalty and no log line at all;
* contacts with a pillar are actually detected, and attributed to ``pillar``
  rather than ``ground``;
* and, the L6 question, whether ``yaw_mode`` points the camera where the drone
  is flying. The stock backend holds yaw at zero forever, which leaves a
  90-degree FOV aimed somewhere unrelated to the flight path.

    scripts/check_obstacle_sim.py --episodes 20

Exit code is 0 only when every check passes.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from envs.obstacles.config import ObstacleEnvConfig           # noqa: E402
from envs.tasks.drone_obstacle_chase_env import DroneObstacleChaseEnv  # noqa: E402

_FAILURES: list[str] = []


def record(name: str, ok: bool, detail: str = "") -> None:
    print(f"  [{'ok  ' if ok else 'FAIL'}] {name:46s} {detail}")
    if not ok:
        _FAILURES.append(name)


def check_spawn_and_geometry(cfg: ObstacleEnvConfig, episodes: int, seed_base: int) -> None:
    """Reset many episodes; verify grounding, footprints and a clean start."""
    print(f"spawn integrity and pillar geometry over {episodes} episodes")
    env = DroneObstacleChaseEnv(config=cfg)
    av = env.backend._aviary

    start_collisions = 0
    grounded_bad = 0
    extent_bad = 0
    count_bad = 0
    shortfalls = 0
    worst_base_z = 0.0

    for k in range(episodes):
        _, info = env.reset(seed=seed_base + k)
        av = env.backend._aviary
        field = env.pillar_field
        shortfalls += field.shortfall

        if info["crash_cause"] != "none" or env.backend.get_drone_state().collision:
            start_collisions += 1
        if len(env.backend.pillar_ids) != len(field.pillars):
            count_bad += 1

        for pid, pillar in zip(env.backend.pillar_ids, field.pillars):
            lo, hi = av.getAABB(pid)
            worst_base_z = max(worst_base_z, abs(float(lo[2])))
            if abs(float(lo[2])) > 0.05:
                grounded_bad += 1
            # PyBullet pads the AABB slightly; compare with a tolerance.
            if (abs((hi[0] - lo[0]) - 2 * pillar.hx) > 0.1
                    or abs((hi[1] - lo[1]) - 2 * pillar.hy) > 0.1
                    or abs((hi[2] - lo[2]) - pillar.height) > 0.1):
                extent_bad += 1

    env.close()
    record("no episode starts in collision", start_collisions == 0,
           f"{start_collisions}/{episodes}")
    record("every pillar rests on the ground", grounded_bad == 0,
           f"{grounded_bad} bad, worst |base z| = {worst_base_z:.3f} m")
    record("PyBullet extents match the generator", extent_bad == 0, f"{extent_bad} bad")
    record("backend spawned every generated pillar", count_bad == 0, f"{count_bad} bad")
    record("no placement shortfall", shortfalls == 0, f"{shortfalls} total")


def check_crash_attribution(cfg: ObstacleEnvConfig, seed_base: int) -> None:
    """Fly into a pillar and into the ground; verify each is named correctly."""
    print("\ncrash attribution")
    env = DroneObstacleChaseEnv(config=cfg)

    # Ground: command a hard descent from the spawn.
    env.reset(seed=seed_base)
    ground_cause = None
    for _ in range(400):
        _, _, term, trunc, info = env.step(np.array([0.0, 0.0, -1.0], dtype=np.float32))
        if term or trunc:
            ground_cause = info["crash_cause"]
            break
    record("diving into the ground reports 'ground'", ground_cause == "ground",
           f"got {ground_cause!r}")

    # Pillar: pick the pillar nearest the spawn and fly level into it.
    pillar_cause = None
    tried = 0
    for k in range(60):
        env.reset(seed=seed_base + 100 + k)
        field = env.pillar_field
        if not field.pillars:
            continue
        spawn = np.array(cfg.base_position, dtype=float)
        # Nearest pillar whose body spans the altitude we will fly at.
        target = min(field.pillars, key=lambda p: np.hypot(p.cx - spawn[0], p.cy - spawn[1]))
        tried += 1
        for _ in range(900):
            state = env.backend.get_drone_state()
            d = np.array([target.cx, target.cy]) - state.position[:2]
            n = float(np.linalg.norm(d))
            # Climb to mid-pillar height first, then drive straight at it.
            dz = np.clip((target.height * 0.4) - float(state.position[2]), -1.0, 1.0)
            cmd = np.array([d[0] / max(n, 1e-6), d[1] / max(n, 1e-6), dz], dtype=np.float32)
            _, _, term, trunc, info = env.step(cmd.astype(np.float32))
            if term or trunc:
                if info["crash_cause"] == "pillar":
                    pillar_cause = "pillar"
                elif info["is_success"]:
                    pillar_cause = pillar_cause or "caught-target-first"
                else:
                    pillar_cause = pillar_cause or info["crash_cause"]
                break
        if pillar_cause == "pillar":
            break
    env.close()
    record("flying into a pillar reports 'pillar'", pillar_cause == "pillar",
           f"got {pillar_cause!r} after {tried} attempt(s)")


def check_yaw(cfg: ObstacleEnvConfig, seed_base: int) -> None:
    """Measure |yaw - course| for each yaw_mode: the L6 question, in one number."""
    print("\ncamera pointing (L6 preview)")
    results = {}
    for mode in ("fixed", "velocity"):
        probe = ObstacleEnvConfig(**{**cfg.__dict__, "yaw_mode": mode})
        env = DroneObstacleChaseEnv(config=probe)
        env.reset(seed=seed_base)
        errs = []
        for k in range(200):
            _, _, term, trunc, _ = env.step(np.array([0.0, 1.0, 0.12], dtype=np.float32))
            st = env.backend.get_drone_state()
            q = st.orientation
            yaw = np.degrees(np.arctan2(2 * (q[3] * q[2] + q[0] * q[1]),
                                        1 - 2 * (q[1] ** 2 + q[2] ** 2)))
            v = st.velocity
            if np.hypot(v[0], v[1]) > 1.0:
                course = np.degrees(np.arctan2(v[1], v[0]))
                errs.append(abs((yaw - course + 180) % 360 - 180))
            if term or trunc:
                break
        env.close()
        results[mode] = (float(np.mean(errs)) if errs else float("nan"), len(errs))

    fixed_err, fixed_n = results["fixed"]
    vel_err, vel_n = results["velocity"]
    print(f"    flying a constant heading, mean |yaw - course|:")
    print(f"      yaw_mode=fixed     {fixed_err:6.1f} deg over {fixed_n} steps")
    print(f"      yaw_mode=velocity  {vel_err:6.1f} deg over {vel_n} steps")
    record("fixed yaw leaves the camera off-course", fixed_err > 45.0,
           f"{fixed_err:.1f} deg — reproduces the stock backend")
    record("velocity yaw points the camera on course", vel_err < 20.0,
           f"{vel_err:.1f} deg (needs < 45 for a 90 deg FOV to cover the path)")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default="configs/target/chase_pillars_l1.yaml")
    ap.add_argument("--episodes", type=int, default=20)
    ap.add_argument("--seed-base", type=int, default=90000,
                    help="disjoint from every eval and audit seed bank")
    args = ap.parse_args()

    cfg = ObstacleEnvConfig.from_yaml(args.config)
    # The camera is irrelevant to these checks and dominates the step cost.
    cfg.observe_depth = False

    print(f"simulator checks — {args.config}\n")
    check_spawn_and_geometry(cfg, args.episodes, args.seed_base)
    check_crash_attribution(cfg, args.seed_base)
    check_yaw(cfg, args.seed_base)

    print()
    if _FAILURES:
        print(f"FAILED: {len(_FAILURES)} check(s): {', '.join(_FAILURES)}")
        return 1
    print("all simulator checks passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
