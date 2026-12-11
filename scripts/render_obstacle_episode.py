#!/usr/bin/env python
"""Render pillar-field chase episodes to MP4 — single runs or side-by-side.

Presentation and debugging tool for the 2026-12-chase-obstacles campaign. Shows
what the numbers in L5/L6 actually look like: a blind pursuit flying into a
pillar, and the same episode flown by the depth-driven avoider.

The depth panel is the point of the thing. It shows the 64x64 image the policy
would receive, including the two fixed near-plane blobs that are the drone's own
arms, so "what the agent sees" stops being an abstraction.

    # find seeds where naive crashes but depth succeeds
    scripts/render_obstacle_episode.py --scan 60

    # one episode, with the depth view
    scripts/render_obstacle_episode.py --seed 92007 --policy depth --out out.mp4

    # the same seed flown both ways, side by side
    scripts/render_obstacle_episode.py --seed 92007 --compare --out out.mp4
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt                              # noqa: E402
from matplotlib.animation import FuncAnimation, FFMpegWriter  # noqa: E402
from matplotlib.patches import Rectangle                      # noqa: E402
import imageio_ffmpeg                                         # noqa: E402

matplotlib.rcParams["animation.ffmpeg_path"] = imageio_ffmpeg.get_ffmpeg_exe()

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from envs.obstacles.config import ObstacleEnvConfig                     # noqa: E402
from envs.tasks.drone_obstacle_chase_env import DroneObstacleChaseEnv   # noqa: E402
from scripts.eval_scripted_obstacles import (                           # noqa: E402
    avoidance_action,
    depth_avoidance_action,
    pursuit_action,
)

_COLOURS = {
    "naive": "#d62728",
    "avoid": "#ff7f0e",
    "depth": "#2ca02c",
}
_LABELS = {
    "naive": "blind pursuit",
    "avoid": "oracle avoider",
    "depth": "depth avoider",
}


def rollout(cfg: ObstacleEnvConfig, seed: int, policy: str, keep_depth: bool = False) -> dict:
    """Fly one episode and record everything needed to draw it.

    Args:
        cfg: env config.
        seed: episode seed.
        policy: ``"naive"``, ``"avoid"`` or ``"depth"``.
        keep_depth: also store every depth frame (memory-hungry; for the panel).

    Returns:
        Dict of tracks, pillars and the outcome.
    """
    env = DroneObstacleChaseEnv(config=cfg)
    obs, info = env.reset(seed=seed)
    pillars = env.pillar_field.pillars if env.pillar_field else []

    drone, target, depths = [], [], []
    for _ in range(cfg.max_episode_steps):
        if policy == "naive":
            action = pursuit_action(obs)
        elif policy == "depth":
            action, _ = depth_avoidance_action(obs, env.backend)
        else:
            action = avoidance_action(
                obs, env.backend.get_drone_state().position, pillars
            )
        if keep_depth and "depth" in obs:
            depths.append(np.array(obs["depth"][:, :, 0], copy=True))
        obs, _, term, trunc, info = env.step(action)
        drone.append(env.backend.get_drone_state().position.copy())
        target.append(env.backend.get_target_state().position.copy())
        if term or trunc:
            break

    outcome = (
        "CAUGHT" if info.get("is_success")
        else f"CRASH ({info.get('crash_cause')})" if info.get("crash_cause") != "none"
        else "TIMEOUT"
    )
    env.close()
    return {
        "drone": np.array(drone),
        "target": np.array(target),
        "pillars": pillars,
        "outcome": outcome,
        "policy": policy,
        "seed": seed,
        "steps": len(drone),
        "depths": depths,
    }


def _draw_static(ax, run: dict, pad: float = 12.0) -> None:
    """Pillars, full target route and the frame, drawn once."""
    for p in run["pillars"]:
        shade = 0.35 + 0.35 * min(p.height / 25.0, 1.0)
        ax.add_patch(Rectangle(
            (p.cx - p.hx, p.cy - p.hy), 2 * p.hx, 2 * p.hy,
            facecolor=str(1.0 - shade), edgecolor="black", linewidth=0.6, zorder=2,
        ))
    pts = np.vstack([run["drone"][:, :2], run["target"][:, :2]])
    lo, hi = pts.min(axis=0) - pad, pts.max(axis=0) + pad
    span = max(hi[0] - lo[0], hi[1] - lo[1])
    c = (lo + hi) / 2.0
    ax.set_xlim(c[0] - span / 2, c[0] + span / 2)
    ax.set_ylim(c[1] - span / 2, c[1] + span / 2)
    ax.set_aspect("equal")
    ax.set_xlabel("x (m)", fontsize=8)
    ax.set_ylabel("y (m)", fontsize=8)
    ax.tick_params(labelsize=7)


def render(runs: list[dict], out: str, fps: int = 30, stride: int = 2,
           depth_panel: bool = False) -> None:
    """Animate one or more runs into an MP4."""
    n = len(runs)
    ncols = n + (1 if depth_panel else 0)
    fig, axes = plt.subplots(1, ncols, figsize=(5.4 * ncols, 5.6))
    axes = np.atleast_1d(axes)
    track_axes = axes[:n]

    arts = []
    for ax, run in zip(track_axes, runs):
        _draw_static(ax, run)
        colour = _COLOURS[run["policy"]]
        d_line, = ax.plot([], [], "-", color=colour, lw=2.0, zorder=5)
        d_dot, = ax.plot([], [], "o", color=colour, ms=9, zorder=6)
        t_line, = ax.plot([], [], "-", color="#1f77b4", lw=1.4, alpha=0.8, zorder=4)
        t_dot, = ax.plot([], [], "o", color="#1f77b4", ms=7, zorder=6)
        ax.plot(run["drone"][0, 0], run["drone"][0, 1], "*", color="black",
                ms=13, zorder=7)
        ax.set_title(f"{_LABELS[run['policy']]} — seed {run['seed']}", fontsize=10)
        arts.append((d_line, d_dot, t_line, t_dot))

    im = None
    if depth_panel:
        dax = axes[-1]
        frames = runs[0]["depths"]
        im = dax.imshow(np.clip(frames[0], 0, 40) if frames else np.zeros((64, 64)),
                        cmap="viridis", vmin=0, vmax=40)
        dax.set_title("what the drone sees (depth, m)", fontsize=10)
        dax.set_xticks([]); dax.set_yticks([])
        fig.colorbar(im, ax=dax, fraction=0.046)

    longest = max(r["steps"] for r in runs)
    n_frames = longest // stride + 1
    status = fig.suptitle("", fontsize=12)

    def update(fi):
        k = min(fi * stride, longest - 1)
        parts = []
        for (d_line, d_dot, t_line, t_dot), run in zip(arts, runs):
            kk = min(k, run["steps"] - 1)
            d, t = run["drone"], run["target"]
            d_line.set_data(d[:kk + 1, 0], d[:kk + 1, 1])
            d_dot.set_data([d[kk, 0]], [d[kk, 1]])
            t_line.set_data(t[:kk + 1, 0], t[:kk + 1, 1])
            t_dot.set_data([t[kk, 0]], [t[kk, 1]])
            tag = run["outcome"] if kk >= run["steps"] - 1 else ""
            parts.append(f"{_LABELS[run['policy']]}: {tag}" if tag else
                         f"{_LABELS[run['policy']]}: flying")
        if im is not None and runs[0]["depths"]:
            im.set_data(np.clip(runs[0]["depths"][min(k, len(runs[0]["depths"]) - 1)], 0, 40))
        status.set_text(f"t = {k / 30.0:5.1f} s     " + "     |     ".join(parts))
        return []

    anim = FuncAnimation(fig, update, frames=n_frames, blit=False)
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    anim.save(out, writer=FFMpegWriter(fps=fps, bitrate=2400))
    plt.close(fig)
    print(f"  wrote {out}  ({n_frames} frames)")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default="configs/target/chase_pillars_l1.yaml")
    ap.add_argument("--seed", type=int, default=92007)
    ap.add_argument("--policy", choices=["naive", "avoid", "depth"], default="depth")
    ap.add_argument("--compare", action="store_true",
                    help="fly the same seed blind AND with the depth avoider")
    ap.add_argument("--depth-panel", action="store_true",
                    help="add the depth camera view (single-policy mode)")
    ap.add_argument("--scan", type=int, default=0,
                    help="scan N seeds for ones where naive crashes and depth catches")
    ap.add_argument("--scan-base", type=int, default=94000)
    ap.add_argument("--stride", type=int, default=2)
    ap.add_argument("--out", default="results/obstacle_episode.mp4")
    args = ap.parse_args()

    cfg = ObstacleEnvConfig.from_yaml(args.config)

    if args.scan:
        cfg.observe_depth = True
        print(f"scanning {args.scan} seeds from {args.scan_base} "
              f"for naive-crash / depth-catch contrast")
        good = []
        for k in range(args.scan):
            s = args.scan_base + k
            a = rollout(cfg, s, "naive")
            if not a["outcome"].startswith("CRASH (pillar"):
                continue
            b = rollout(cfg, s, "depth")
            if b["outcome"] == "CAUGHT":
                good.append((s, a["steps"], b["steps"]))
                print(f"  seed {s:6d}  naive {a['outcome']:16s} @{a['steps']:4d}  "
                      f"depth {b['outcome']} @{b['steps']}")
        print(f"\n{len(good)} contrast seeds: {[g[0] for g in good]}")
        return 0

    cfg.observe_depth = True
    if args.compare:
        runs = [rollout(cfg, args.seed, "naive"), rollout(cfg, args.seed, "depth")]
        print(f"seed {args.seed}: " + ", ".join(
            f"{_LABELS[r['policy']]} {r['outcome']} @ {r['steps']} steps" for r in runs))
        render(runs, args.out, stride=args.stride)
    else:
        run = rollout(cfg, args.seed, args.policy, keep_depth=args.depth_panel)
        print(f"seed {args.seed}: {_LABELS[args.policy]} {run['outcome']} "
              f"@ {run['steps']} steps")
        render([run], args.out, stride=args.stride, depth_panel=args.depth_panel)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
