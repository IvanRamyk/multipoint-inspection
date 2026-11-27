"""Does the depth camera actually see the pillars in the flight path?

The whole vision idea rests on one physical claim: when a corridor pillar is
between the pursuer and the target, it shows up in the depth image. If it does
not, the camera is useless and there is no point training on it. This script
checks that claim and leaves a picture that makes it obvious.

It flies the scripted lead-pursuit controller (which is blind to pillars -- it
only knows the target position), and at the frames where a pillar is closest to
the drone->target line it saves a side-by-side: the top-down geometry (drone,
target, pillars, line of sight) next to what the camera returns. A pillar near
the line should appear as a near-field blob in the depth frame.

    <venv>/bin/python vision_obstacles/validate_camera.py --seed 1
"""

import argparse
import os
import sys

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from envs.core.config import EnvConfig  # noqa: E402
from envs.tasks.drone_chase_env import DroneChaseEnv  # noqa: E402
from scripts.eval_target import pursuit_action  # noqa: E402

CFG = os.path.join(ROOT, "configs", "target", "chase_vision_obstacles.yaml")
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")


def _pillar_line_distance(drone, target, pillars):
    """Smallest horizontal distance from any pillar centre to the drone->target
    segment, and that pillar's centre. Pure 2-D (pillars are vertical)."""
    d, t = np.asarray(drone)[:2], np.asarray(target)[:2]
    seg = t - d
    n2 = float(seg @ seg) or 1e-9
    best, who = float("inf"), None
    for p in pillars:
        c = np.asarray(p["position"])[:2]
        s = float(np.clip((c - d) @ seg / n2, 0.0, 1.0))
        dist = float(np.linalg.norm(c - (d + s * seg))) - p["half_extents"][0]
        if dist < best:
            best, who = dist, c
    return best, who


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--frames", type=int, default=3)
    args = ap.parse_args()

    os.makedirs(OUT, exist_ok=True)
    cfg = EnvConfig.from_yaml(CFG)
    env = DroneChaseEnv(config=cfg)
    obs, _ = env.reset(seed=args.seed)
    pillars = env._generate_obstacles_cache if hasattr(env, "_generate_obstacles_cache") else None

    # Re-derive the pillars actually spawned this episode by reading them back
    # off the backend is awkward; instead regenerate with the same rng the
    # env used. Simpler: the env stored none, so just pull obstacle bodies'
    # positions from the plan-based generator is not reproducible here. We
    # instead sample the geometry straight from the live sim each step.
    records = []
    step = 0
    done = False
    while not done and step < cfg.max_episode_steps:
        drone = env.backend.get_drone_state().position
        target = env.backend.get_target_state().position
        depth = obs["depth"][..., 0] if "depth" in obs else None
        # Pillars: read their spawn positions from the backend bodies.
        pil = []
        for oid in env.backend._obstacle_ids:
            aabb_min, aabb_max = env.backend._aviary.getAABB(oid)
            c = (np.array(aabb_min) + np.array(aabb_max)) / 2.0
            hx = (aabb_max[0] - aabb_min[0]) / 2.0
            pil.append({"position": c, "half_extents": [hx, hx, 0]})
        gap, who = _pillar_line_distance(drone, target, pil)
        records.append((step, float(gap), depth.min() if depth is not None else np.nan,
                        drone.copy(), target.copy(), [p["position"].copy() for p in pil],
                        who, depth.copy() if depth is not None else None,
                        [p["half_extents"][0] for p in pil]))
        obs, r, term, trunc, info = env.step(pursuit_action(obs))
        done = term or trunc
        step += 1

    caught = bool(info["is_success"])
    # Pick the frames where a pillar is closest to the line of sight.
    ranked = sorted(records, key=lambda rr: rr[1])[:args.frames]
    ranked = sorted(ranked, key=lambda rr: rr[0])

    fig, axes = plt.subplots(2, len(ranked), figsize=(5.0 * len(ranked), 9.0),
                             layout="constrained")
    if len(ranked) == 1:
        axes = axes.reshape(2, 1)
    for j, rec in enumerate(ranked):
        s, gap, dmin, dr, tg, pil_pos, who, depth, halfs = rec
        ax = axes[0, j]
        for c, h in zip(pil_pos, halfs):
            ax.add_patch(plt.Rectangle((c[0] - h, c[1] - h), 2 * h, 2 * h,
                                       color="#555", zorder=2))
        ax.plot([dr[0], tg[0]], [dr[1], tg[1]], "-", color="#1f77b4", lw=1.5,
                label="line of sight", zorder=3)
        ax.plot(dr[0], dr[1], "o", color="#2ca02c", ms=10, label="pursuer", zorder=4)
        ax.plot(tg[0], tg[1], "*", color="#d62728", ms=16, label="target", zorder=4)
        ax.set_aspect("equal")
        ax.set_title(f"step {s}: nearest pillar {gap:+.1f} m from LoS")
        if j == 0:
            ax.legend(loc="upper left", fontsize=8)
        ax.set_xlabel("x (m)"); ax.set_ylabel("y (m)")

        axd = axes[1, j]
        if depth is not None:
            im = axd.imshow(depth, cmap="viridis_r", vmin=0, vmax=60)
            axd.set_title(f"depth (nearest return {dmin:.1f} m)")
            fig.colorbar(im, ax=axd, fraction=0.046, shrink=0.8, label="m")
        axd.set_xticks([]); axd.set_yticks([])

    title = f"seed {args.seed}  —  {'CAUGHT' if caught else 'missed'} in {step} steps"
    fig.suptitle(title, fontsize=14)
    p = os.path.join(OUT, f"camera_check_seed{args.seed}.png")
    fig.savefig(p, dpi=130, bbox_inches="tight")
    env.close()

    gaps = np.array([r[1] for r in records])
    dmins = np.array([r[2] for r in records])
    near = gaps < 2.0  # a pillar essentially on the line of sight
    print(f"seed {args.seed}: {step} steps, {'CAUGHT' if caught else 'missed'}")
    print(f"  frames with a pillar within 2 m of LoS: {int(near.sum())}/{step}")
    if near.any():
        print(f"  median nearest-depth on those frames: {np.median(dmins[near]):.1f} m "
              f"(low = camera sees something close, i.e. the pillar)")
    print(f"  wrote {p}")


if __name__ == "__main__":
    main()
