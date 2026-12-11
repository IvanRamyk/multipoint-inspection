#!/usr/bin/env python
"""L2 of the obstacle verification ladder: look at the fields.

A contact sheet of top-down views, one panel per seed, each showing the pillar
footprints, the target's waypoint route, the pursuer's spawn, the naive pursuit
lane, and the shortest obstacle-free path. Metrics miss what a glance catches —
a field whose pillars all cluster on one side, a route that hugs a wall, a
"detour" that is really the grid cutting a corner.

    scripts/plot_obstacle_field.py --seeds 16 --out /tmp/pillars.png

The panel title carries that seed's own numbers so a suspicious picture can be
traced straight back to a seed and re-audited with scripts/check_obstacles.py.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt                              # noqa: E402
from matplotlib.patches import Rectangle                     # noqa: E402
import numpy as np                                           # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from envs.core.config import EnvConfig                        # noqa: E402
from envs.obstacles.geometry import grid_shortest_path        # noqa: E402
from envs.obstacles.pillars import (                          # noqa: E402
    PillarGenConfig,
    generate_pillar_field,
)
from scripts.check_obstacles import _obstacle_rng, _route_for_seed  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default="configs/target/chase_pursuit_big_v3.yaml")
    ap.add_argument("--seeds", type=int, default=16)
    ap.add_argument("--seed-base", type=int, default=0)
    ap.add_argument("--count", type=int, default=12)
    ap.add_argument("--field-radius", type=float, default=80.0)
    ap.add_argument("--width", type=float, nargs=2, default=[2.0, 6.0])
    ap.add_argument("--height", type=float, nargs=2, default=[14.0, 22.0])
    ap.add_argument("--lane-fraction", type=float, default=0.45)
    ap.add_argument("--lane-band", type=float, default=4.0)
    ap.add_argument("--route-fraction", type=float, default=0.35)
    ap.add_argument("--route-band", type=float, default=9.0)
    ap.add_argument("--inflate", type=float, default=1.0)
    ap.add_argument("--out", default="/tmp/pillar_fields.png")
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
    )

    cols = int(np.ceil(np.sqrt(args.seeds)))
    rows = int(np.ceil(args.seeds / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(3.6 * cols, 3.6 * rows))
    axes = np.atleast_1d(axes).ravel()

    for k in range(args.seeds):
        seed = args.seed_base + k
        ax = axes[k]
        plan = _route_for_seed(cfg, seed)
        wps = plan.waypoints.astype(float)
        spawn = np.array(cfg.base_position, dtype=float)
        field = generate_pillar_field(wps, spawn, gen, _obstacle_rng(seed))

        # Pillars, shaded by height so the tall ones read as tall.
        heights = [p.height for p in field.pillars] or [1.0]
        hmin, hmax = min(heights), max(heights)
        for p in field.pillars:
            shade = 0.25 + 0.5 * (p.height - hmin) / max(hmax - hmin, 1e-6)
            ax.add_patch(Rectangle(
                (p.cx - p.hx, p.cy - p.hy), 2 * p.hx, 2 * p.hy,
                facecolor=str(1.0 - shade), edgecolor="black", linewidth=0.5, zorder=2,
            ))

        # Target route (the corridor the invariants keep clear) and its loop leg.
        loop = np.vstack([wps, wps[0]])
        ax.plot(loop[:, 0], loop[:, 1], "-", color="#1f77b4", lw=1.2, zorder=3,
                label="target route")
        ax.plot(wps[:, 0], wps[:, 1], "o", color="#1f77b4", ms=3, zorder=4)
        ax.plot(wps[0, 0], wps[0, 1], "o", color="#1f77b4", ms=8, mfc="none", zorder=4)

        # Naive pursuit lane and the shortest free path around the field.
        ax.plot([spawn[0], wps[0, 0]], [spawn[1], wps[0, 1]], "--",
                color="#d62728", lw=1.2, zorder=3, label="naive lane")
        length, free_len, path = grid_shortest_path(
            spawn[:2], wps[0][:2], field.rects2d(), inflate=args.inflate, resolution=1.0
        )
        if path is not None:
            ax.plot(path[:, 0], path[:, 1], "-", color="#2ca02c", lw=1.6, alpha=0.85,
                    zorder=5, label="free path")
        ax.plot(spawn[0], spawn[1], "*", color="black", ms=12, zorder=6, label="pursuer spawn")

        circ = plt.Circle((0, 0), gen.field_radius, fill=False, ls=":", color="gray", lw=0.8)
        ax.add_patch(circ)

        detour = (length / free_len) if (length and free_len) else float("nan")
        ax.set_title(
            f"seed {seed}  ·  {len(field.pillars)} pillars  ·  detour {detour:.3f}",
            fontsize=8,
        )
        # Frame on what was actually generated, since route-flanking pillars
        # legitimately sit outside the origin-centred field disk.
        pts = [spawn[:2], wps[0][:2]] + [[p.cx, p.cy] for p in field.pillars]
        pts = np.array(pts)
        c0 = pts.mean(axis=0)
        lim = max(float(np.abs(pts - c0).max()) * 1.15, gen.field_radius * 0.4)
        ax.set_xlim(c0[0] - lim, c0[0] + lim)
        ax.set_ylim(c0[1] - lim, c0[1] + lim)
        ax.set_aspect("equal")
        ax.tick_params(labelsize=6)
        if k == 0:
            ax.legend(fontsize=6, loc="upper left", framealpha=0.85)

    for k in range(args.seeds, len(axes)):
        axes[k].axis("off")

    fig.suptitle(
        f"pillar fields — {Path(args.config).name}  ·  count={gen.count}, "
        f"field_radius={gen.field_radius:.0f} m, lane_band={gen.lane_band:.0f} m, "
        f"lane_fraction={gen.lane_fraction:.2f}",
        fontsize=11,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=120)
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
