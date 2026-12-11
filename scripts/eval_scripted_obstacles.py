#!/usr/bin/env python
"""L5 of the obstacle verification ladder: the scripted bracket.

A learned success rate on a new task is uninterpretable on its own. If DreamerV3
scores 40% here, is that a strong result on a brutal task or a regression on an
easy one? Two scripted, non-learned numbers answer that by bracketing the task:

* **naive lead-pursuit, obstacle-blind**, must DROP relative to the same task
  with the field switched off. If it does not drop, the pillars are decoration:
  the pursuer never meets them and the campaign would spend GPU hours learning
  nothing.
* **the same pursuit plus a deliberately crude avoidance rule**, must still
  clear the floor. If even a simple avoider cannot, the task is not winnable and
  an RL failure would say nothing about RL.

The avoider is deliberately dumb — a potential field with a tangential slide,
no planning, no memory. If a dumb script can fly the field, the field is fair.
Making the avoider clever would move the bar in the wrong direction.

It also reads pillar geometry **from an oracle**, not from the depth camera.
That is the point of the split: L5 asks whether the field can be flown at all,
L6 asks whether it can be perceived. Mixing them would leave a failure
ambiguous between "impossible to fly" and "impossible to see".

The three arms differ ONLY in the field and the controller — same config, same
seeds, same target behaviour — so the comparison is like for like.

    scripts/eval_scripted_obstacles.py --episodes 200

Exit code is 0 only when the bracket holds.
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
from envs.obstacles.depth_sense import obstacle_scan                    # noqa: E402
from envs.obstacles.geometry import point_aabb_distance                 # noqa: E402
from envs.tasks.drone_obstacle_chase_env import DroneObstacleChaseEnv   # noqa: E402

_TARGET_REL = slice(9, 12)
_TARGET_VEL = slice(12, 15)

# Precommitted bracket.
GATES = {
    # The field must cost the blind pursuer something real.
    "naive_drop_points": (">=", 10.0),
    # A crude avoider must still fly it.
    "avoid_success": (">=", 0.60),
    # And avoidance must be what recovers it, not luck.
    "avoid_beats_naive_points": (">=", 10.0),
    # L6: the camera must supply enough of what the oracle handed over for free.
    # Gated against the NAIVE arm rather than against the oracle, because a
    # hand-written extractor losing to an oracle proves little — DreamerV3 may
    # read the image better than this does. Failing to beat blind pursuit at all
    # would mean the image carries nothing usable, which is a real finding.
    "depth_beats_naive_points": (">=", 10.0),
}


def pursuit_action(obs: dict, clip: float = 0.7) -> np.ndarray:
    """The repo's established scripted lead-pursuit, unchanged.

    Matches ``scripts/analysis/compare_scripted_variants.py:a_pursuit`` so the
    bracket's lower arm is the same controller the open-air task was measured
    against.
    """
    s = obs["state"]
    rel = s[_TARGET_REL].astype(np.float64)
    vt = s[_TARGET_VEL].astype(np.float64)
    return np.clip(0.4 * (rel + vt), -clip, clip).astype(np.float32)


def avoidance_action(
    obs: dict,
    position: np.ndarray,
    pillars,
    surface: bool = False,
    clip: float = 0.7,
    sense: float = 14.0,
    push: float = 0.9,
    slide: float = 1.2,
) -> np.ndarray:
    """Lead-pursuit plus a crude potential-field slide around nearby pillars.

    For every pillar within ``sense`` metres, add a repulsion away from it and a
    tangential component that slides around it, the tangent's sign chosen so it
    agrees with where the pursuit already wants to go. The tangential term is
    what stops a pure repulsion from stalling head-on against a face.

    Args:
        obs: environment observation (for the pursuit term).
        position: (3,) pursuer position.
        pillars: this episode's pillars (ORACLE geometry — see module docstring).
        surface: push away from the nearest point ON THE PILLAR'S SURFACE rather
            than from its footprint centre. Near the edge of a wide box these
            differ sharply, and "away from the centre" is simply the wrong
            direction there. This flag exists to test whether that geometry —
            rather than anything about perception — explains why the
            depth-driven arm outscores the oracle one.
        clip: per-axis action clip, matching the pursuit baseline.
        sense: radius within which a pillar is reacted to.
        push: weight of the away-from-pillar term.
        slide: weight of the tangential term.

    Returns:
        (3,) action in [-1, 1].
    """
    base = pursuit_action(obs, clip=clip).astype(np.float64)
    heading = base[:2]
    hnorm = float(np.linalg.norm(heading))
    if hnorm < 1e-6:
        return base.astype(np.float32)
    hdir = heading / hnorm

    steer = np.zeros(2, dtype=np.float64)
    for p in pillars:
        dist = point_aabb_distance(position, p.lo, p.hi)
        if dist > sense:
            continue
        if surface:
            # Nearest point of the AABB footprint, i.e. the drone's position
            # clamped into the box.
            ref = np.array([
                float(np.clip(position[0], p.cx - p.hx, p.cx + p.hx)),
                float(np.clip(position[1], p.cy - p.hy, p.cy + p.hy)),
            ])
        else:
            ref = np.array([p.cx, p.cy])
        away = position[:2] - ref
        anorm = float(np.linalg.norm(away))
        if anorm < 1e-6:
            continue
        away = away / anorm
        # Only react to pillars that are roughly ahead; sliding around one
        # already behind us would just wobble the track.
        if float(np.dot(-away, hdir)) <= 0.0:
            continue
        weight = max(0.0, 1.0 - dist / sense) ** 2
        toward = -away
        tangent = np.array([-toward[1], toward[0]])
        if float(np.cross(toward, hdir)) < 0.0:
            tangent = -tangent
        steer += weight * (push * away + slide * tangent)

    out = base.copy()
    out[:2] = out[:2] + steer
    return np.clip(out, -clip, clip).astype(np.float32)


def depth_avoidance_action(
    obs: dict,
    backend,
    clip: float = 0.7,
    sense: float = 14.0,
    push: float = 0.9,
    slide: float = 1.2,
) -> tuple[np.ndarray, float]:
    """The same crude avoider, but driven by the DEPTH CAMERA instead of an oracle.

    This is the decisive L6 arm. L5 established that the field can be flown when
    pillar geometry is handed over for free (73.5%); the question left is whether
    the 64x64 depth image supplies enough of that geometry to fly it. Identical
    control law, identical gains — only the source of the obstacle estimate
    differs, so the gap between the two arms is attributable to perception.

    Args:
        obs: environment observation, including ``depth``.
        backend: the obstacle backend, for camera pose.
        clip: per-axis action clip.
        sense: reaction radius.
        push: weight of the away-from-obstacle term.
        slide: weight of the tangential term.

    Returns:
        ``(action, horizon)`` where horizon is the furthest obstacle range seen
        this step (``nan`` if nothing was in view).
    """
    base = pursuit_action(obs, clip=clip).astype(np.float64)
    heading = base[:2]
    hnorm = float(np.linalg.norm(heading))
    if hnorm < 1e-6:
        return base.astype(np.float32), float("nan")
    hdir = heading / hnorm

    state = backend.get_drone_state()
    rot = np.array(
        backend._aviary.getMatrixFromQuaternion(state.orientation.tolist())
    ).reshape(3, 3)
    forward = rot @ np.array([1.0, 0.0, 0.0])
    up = rot @ np.array([0.0, 0.0, 1.0])
    pos = state.position.astype(float)

    bearings, ranges = obstacle_scan(
        obs["depth"], pos, forward, up, target_rel=obs["state"][_TARGET_REL]
    )
    finite = np.isfinite(ranges)
    horizon = float(ranges[finite].max()) if finite.any() else float("nan")

    steer = np.zeros(2, dtype=np.float64)
    for bearing, rng in zip(bearings[finite], ranges[finite]):
        if rng > sense:
            continue
        toward = np.array([np.cos(bearing), np.sin(bearing)])
        if float(np.dot(toward, hdir)) <= 0.0:
            continue
        weight = max(0.0, 1.0 - rng / sense) ** 2
        tangent = np.array([-toward[1], toward[0]])
        if float(np.cross(toward, hdir)) < 0.0:
            tangent = -tangent
        steer += weight * (push * (-toward) + slide * tangent)

    out = base.copy()
    out[:2] = out[:2] + steer
    return np.clip(out, -clip, clip).astype(np.float32), horizon


def run_arm(cfg: ObstacleEnvConfig, policy: str, episodes: int, seed_base: int) -> dict:
    """Run one arm and tally outcomes."""
    env = DroneObstacleChaseEnv(config=cfg)
    caught = crashed_pillar = crashed_ground = timeout = 0
    catch_steps = []
    horizons = []

    for k in range(episodes):
        obs, info = env.reset(seed=seed_base + k)
        pillars = env.pillar_field.pillars if env.pillar_field else []
        for _ in range(cfg.max_episode_steps):
            if policy == "naive":
                action = pursuit_action(obs)
            elif policy == "depth":
                action, horizon = depth_avoidance_action(obs, env.backend)
                if np.isfinite(horizon):
                    horizons.append(horizon)
            else:
                pos = env.backend.get_drone_state().position
                action = avoidance_action(
                    obs, pos, pillars, surface=(policy == "avoid_surface")
                )
            obs, _, term, trunc, info = env.step(action)
            if term or trunc:
                break
        if info.get("is_success"):
            caught += 1
            catch_steps.append(info["step_count"])
        elif info.get("crash_cause") == "pillar":
            crashed_pillar += 1
        elif info.get("crash_cause") == "ground":
            crashed_ground += 1
        else:
            timeout += 1
    env.close()

    n = float(episodes)
    return {
        "episodes": episodes,
        "success": caught / n,
        "crash_pillar": crashed_pillar / n,
        "crash_ground": crashed_ground / n,
        "timeout": timeout / n,
        "catch_steps_mean": float(np.mean(catch_steps)) if catch_steps else float("nan"),
        "sensing_horizon_median": float(np.median(horizons)) if horizons else None,
        "sensing_horizon_p90": float(np.percentile(horizons, 90)) if horizons else None,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default="configs/target/chase_pillars_l1.yaml")
    ap.add_argument("--episodes", type=int, default=200)
    ap.add_argument("--seed-base", type=int, default=92000,
                    help="disjoint from every training and eval seed bank")
    ap.add_argument("--json", default=None)
    args = ap.parse_args()

    base = ObstacleEnvConfig.from_yaml(args.config)
    # Only the depth arm reads the camera; rendering it for the others would
    # cost ~29% of every step and change nothing they do.
    base.observe_depth = False
    with_depth = ObstacleEnvConfig(**{**base.__dict__, "observe_depth": True})
    no_field = ObstacleEnvConfig(**{**base.__dict__, "pillar_count": 0})

    t0 = time.time()
    arms = {}
    print(f"scripted bracket — {args.config}, {args.episodes} episodes per arm\n")
    for name, cfg, policy in (
        ("naive / no pillars", no_field, "naive"),
        ("naive / pillars", base, "naive"),
        ("avoider / pillars", base, "avoid"),
        ("oracle-surface avoider", base, "avoid_surface"),
        ("DEPTH avoider / pillars", with_depth, "depth"),
    ):
        arms[name] = run_arm(cfg, policy, args.episodes, args.seed_base)
        a = arms[name]
        print(f"  {name:22s} success {a['success']*100:5.1f}%  "
              f"pillar-crash {a['crash_pillar']*100:5.1f}%  "
              f"ground-crash {a['crash_ground']*100:5.1f}%  "
              f"timeout {a['timeout']*100:5.1f}%  "
              f"catch {a['catch_steps_mean']:.0f} steps   ({time.time()-t0:.0f}s)",
              flush=True)

    summary = {
        "arms": arms,
        "depth_success": arms["DEPTH avoider / pillars"]["success"],
        "surface_vs_centre_points": (arms["oracle-surface avoider"]["success"]
                                     - arms["avoider / pillars"]["success"]) * 100.0,
        "depth_vs_surface_points": (arms["DEPTH avoider / pillars"]["success"]
                                    - arms["oracle-surface avoider"]["success"]) * 100.0,
        "depth_vs_oracle_points": (arms["DEPTH avoider / pillars"]["success"]
                                   - arms["avoider / pillars"]["success"]) * 100.0,
        "depth_beats_naive_points": (arms["DEPTH avoider / pillars"]["success"]
                                     - arms["naive / pillars"]["success"]) * 100.0,
        "naive_drop_points": (arms["naive / no pillars"]["success"]
                              - arms["naive / pillars"]["success"]) * 100.0,
        "avoid_success": arms["avoider / pillars"]["success"],
        "avoid_beats_naive_points": (arms["avoider / pillars"]["success"]
                                     - arms["naive / pillars"]["success"]) * 100.0,
        "elapsed_s": time.time() - t0,
        "config": args.config,
        "episodes_per_arm": args.episodes,
    }

    gates = []
    for name, (op, bound) in GATES.items():
        val = summary[name]
        ok = {"==": val == bound, "<=": val <= bound, ">=": val >= bound}[op]
        gates.append((name, ok, f"{val:.4g} (gate {op} {bound})"))

    print("\n  GATES")
    for name, ok, detail in gates:
        print(f"    [{'PASS' if ok else 'FAIL'}] {name:28s} {detail}")
    all_pass = all(ok for _, ok, _ in gates)
    print(f"\n  VERDICT: {'PASS' if all_pass else 'FAIL'}")

    if args.json:
        Path(args.json).parent.mkdir(parents=True, exist_ok=True)
        with open(args.json, "w") as f:
            json.dump({"summary": summary,
                       "gates": [{"name": n, "passed": o, "detail": d} for n, o, d in gates]},
                      f, indent=2)
        print(f"  wrote {args.json}")
    return 0 if all_pass else 1


if __name__ == "__main__":
    raise SystemExit(main())
