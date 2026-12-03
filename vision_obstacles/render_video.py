"""Render a trained PPO policy flying the obstacle course (top-down MP4).

Loads a checkpoint, rolls episodes until it finds a caught one (a video is an
illustration, not a measurement -- the rates are in analyze.py), and animates
the pursuer weaving among the pillars toward the moving target.

    <venv>/bin/python vision_obstacles/render_video.py \
        --ckpt vision_obstacles/runs_v2/blind/ppo/2/checkpoints/best.zip \
        --config configs/target/chase_obstacles_v2.yaml --out blind.mp4
"""
import argparse
import os
import sys

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from matplotlib.patches import Rectangle, Circle
import imageio_ffmpeg

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from envs.core.config import EnvConfig  # noqa: E402
from envs.tasks.drone_chase_env import DroneChaseEnv  # noqa: E402
from scripts.ppo_vs_dreamer.eval_common import load_ppo_policy  # noqa: E402

plt.rcParams["animation.ffmpeg_path"] = imageio_ffmpeg.get_ffmpeg_exe()


def _pillars(env):
    out = []
    for oid in env.backend._obstacle_ids:
        lo, hi = env.backend._aviary.getAABB(oid)
        lo, hi = np.array(lo), np.array(hi)
        out.append((lo[:2], hi[:2]))
    return out


def rollout(policy, cfg, seed):
    env = DroneChaseEnv(config=cfg)
    obs, _ = env.reset(seed=seed)
    policy.reset()
    pill = _pillars(env)
    P, T = [], []
    done = False
    while not done:
        P.append(env.backend.get_drone_state().position.copy())
        T.append(env.backend.get_target_state().position.copy())
        obs, r, term, trunc, info = env.step(np.asarray(policy.act(obs), np.float32))
        done = term or trunc
    env.close()
    return np.array(P), np.array(T), pill, bool(info["is_success"]), term and not info["is_success"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--config", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--want", choices=["caught", "any"], default="caught")
    ap.add_argument("--seeds", type=int, default=30)
    ap.add_argument("--fps", type=int, default=30)
    args = ap.parse_args()

    policy = load_ppo_policy(args.ckpt)
    cfg = EnvConfig.from_yaml(args.config)

    def pillar_interaction(P, pill):
        """How many pillars the pursuer path passes within 10 m of — a proxy for
        how much weaving the clip actually shows."""
        if not pill:
            return 0
        cen = np.array([(lo + hi) / 2 for lo, hi in pill])
        return int(sum(np.min(np.linalg.norm(P[:, :2] - c, axis=1)) < 10 for c in cen))

    # Collect candidates; prefer the caught episode with the most weaving.
    cands = []
    for s in range(2000, 2000 + args.seeds):
        P, T, pill, caught, crashed = rollout(policy, cfg, s)
        cands.append((P, T, pill, caught, crashed, s))
        if args.want == "any":
            break
    pool = [c for c in cands if c[3]] or cands  # caught if any, else all
    P, T, pill, caught, crashed, seed = max(pool, key=lambda c: pillar_interaction(c[0], c[2]))
    dt = 1.0 / cfg.agent_hz

    # View box on the CHASE region (trajectories), not the whole pillar field.
    traj = np.vstack([P[:, :2], T[:, :2]])
    lo = traj.min(0) - 8
    hi = traj.max(0) + 8

    fig, ax = plt.subplots(figsize=(7.5, 7.5), layout="constrained")
    ax.set_aspect("equal")
    ax.set_xlim(lo[0], hi[0]); ax.set_ylim(lo[1], hi[1])
    ax.set_xlabel("x (m)"); ax.set_ylabel("y (m)")
    for plo, phi in pill:
        ax.add_patch(Rectangle(plo, *(phi - plo), color="#555555", zorder=2))
    (trail,) = ax.plot([], [], "-", color="#2ca02c", lw=1.6, alpha=0.7, zorder=3)
    (ttrail,) = ax.plot([], [], "-", color="#d62728", lw=1.2, alpha=0.5, zorder=3)
    (pdot,) = ax.plot([], [], "o", color="#2ca02c", ms=11, zorder=5, label="pursuer")
    (tdot,) = ax.plot([], [], "*", color="#d62728", ms=18, zorder=5, label="target")
    catch = Circle((0, 0), cfg.target_reach_distance, fill=False, ec="#2ca02c",
                   lw=1.0, alpha=0.5, zorder=4)
    ax.add_patch(catch)
    txt = ax.text(0.02, 0.98, "", transform=ax.transAxes, va="top", fontsize=12,
                  family="monospace")
    ax.legend(loc="upper right", fontsize=10)

    n = len(P)
    STRIDE = max(1, n // (args.fps * 12))  # cap ~12 s

    def upd(fi):
        i = min(fi * STRIDE, n - 1)
        trail.set_data(P[:i + 1, 0], P[:i + 1, 1])
        ttrail.set_data(T[:i + 1, 0], T[:i + 1, 1])
        pdot.set_data([P[i, 0]], [P[i, 1]])
        tdot.set_data([T[i, 0]], [T[i, 1]])
        catch.center = (P[i, 0], P[i, 1])
        d = float(np.linalg.norm(P[i, :2] - T[i, :2]))
        end = ("  CAUGHT" if caught else ("  CRASH" if crashed else "")) if i >= n - 2 else ""
        txt.set_text(f"t = {i * dt:4.1f} s\ndist = {d:4.1f} m{end}")
        return trail, ttrail, pdot, tdot, catch, txt

    frames = n // STRIDE + 12  # a few held frames at the end
    anim = FuncAnimation(fig, upd, frames=frames, blit=False, interval=1000 / args.fps)
    out = args.out if os.path.isabs(args.out) else os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "results", args.out)
    anim.save(out, writer="ffmpeg", fps=args.fps, dpi=110)
    plt.close(fig)
    print(f"seed {seed}: {'CAUGHT' if caught else ('CRASH' if crashed else 'miss')} "
          f"in {n} steps ({n*dt:.1f}s)  ->  {out}")


if __name__ == "__main__":
    main()
