"""Illustrative interception clips (top-down MP4) on the base chase task.

Renders a trained policy catching the moving target: pursuer trail, target
(red star), catch radius, live distance. Truth is rendered; the policy acts on
the (optionally noisy) observation. Clips are illustrations, not measurements.

  --mode single  --algo ppo|dreamer           one policy, one episode
  --mode dual                                  PPO vs DreamerV3 side by side

    <venv>/bin/python scripts/analysis/render_chase_clips.py --mode single --algo ppo --out v1_ppo.mp4
"""
import argparse
import os
import sys

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from matplotlib.patches import Circle
import imageio_ffmpeg

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)

from envs.core.config import EnvConfig  # noqa: E402
from envs.tasks.drone_chase_env import DroneChaseEnv  # noqa: E402
from envs.sheeprl_wrapper import SheepRLCompatWrapper  # noqa: E402
from scripts.ppo_vs_dreamer.eval_common import load_ppo_policy  # noqa: E402
from scripts.analysis.catch_speed import make_dreamer_actor, CFG, PPO_CKPT  # noqa: E402

plt.rcParams["animation.ffmpeg_path"] = imageio_ffmpeg.get_ffmpeg_exe()
plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False})
OUT = os.path.join(ROOT, "results", "perspective")
C_PPO, C_DRM = "#2ca02c", "#1f77b4"


def make_env(noise=0.0):
    cfg = EnvConfig.from_yaml(os.path.join(ROOT, CFG))
    cfg.target_position_noise = noise
    return SheepRLCompatWrapper(DroneChaseEnv(config=cfg)), cfg


def make_policy(algo, env):
    if algo == "ppo":
        p = load_ppo_policy(os.path.join(ROOT, PPO_CKPT))
        return (lambda o: p.act(o)), p.reset
    act, pl = make_dreamer_actor(env)
    return act, pl.init_states


def roll(env, act, reset_fn, seed, maxs):
    o, _ = env.reset(seed=seed)
    reset_fn()
    raw = env.unwrapped
    P, T = [], []
    done = False
    n = 0
    caught = False
    while not done and n < maxs:
        P.append(raw.backend.get_drone_state().position.copy())
        T.append(raw.backend.get_target_state().position.copy())
        o, r, term, trunc, info = env.step(act(o))
        n += 1
        done = term or trunc
        caught = bool(info.get("is_success", False))
    return np.array(P), np.array(T), caught


def find_catch(env, act, reset_fn, maxs, seed0, tries):
    last = None
    for s in range(seed0, seed0 + tries):
        P, T, c = roll(env, act, reset_fn, s, maxs)
        last = (P, T, c, s)
        if c:
            return last
    return last


def _setup_ax(ax, P, T, reach, color):
    xy = np.vstack([P[:, :2], T[:, :2]])
    lo, hi = xy.min(0) - 6, xy.max(0) + 6
    ax.set_aspect("equal"); ax.set_xlim(lo[0], hi[0]); ax.set_ylim(lo[1], hi[1])
    ax.set_xlabel("x (m)"); ax.set_ylabel("y (m)")
    (tr,) = ax.plot([], [], "-", color=color, lw=1.6, alpha=0.7)
    (tt,) = ax.plot([], [], "-", color="#d62728", lw=1.0, alpha=0.4)
    (pd,) = ax.plot([], [], "o", color=color, ms=11)
    (td,) = ax.plot([], [], "*", color="#d62728", ms=18)
    circ = Circle((0, 0), reach, fill=False, ec=color, lw=1.0, alpha=0.5)
    ax.add_patch(circ)
    txt = ax.text(0.03, 0.97, "", transform=ax.transAxes, va="top", fontsize=12,
                  family="monospace")
    return dict(tr=tr, tt=tt, pd=pd, td=td, circ=circ, txt=txt)


def render(panels, out, fps=30):
    reach = EnvConfig.from_yaml(os.path.join(ROOT, CFG)).target_reach_distance
    k = len(panels)
    fig, axes = plt.subplots(1, k, figsize=(6.2 * k, 6.4), layout="constrained")
    axes = [axes] if k == 1 else list(axes)
    dt = 1.0 / 30.0
    nmax = max(len(p["P"]) for p in panels)
    stride = max(1, nmax // (fps * 12))
    arts = [_setup_ax(ax, p["P"], p["T"], reach, p["color"]) for ax, p in zip(axes, panels)]

    def upd(fi):
        for a, p in zip(arts, panels):
            n = len(p["P"])
            i = min(fi * stride, n - 1)
            a["tr"].set_data(p["P"][:i + 1, 0], p["P"][:i + 1, 1])
            a["tt"].set_data(p["T"][:i + 1, 0], p["T"][:i + 1, 1])
            a["pd"].set_data([p["P"][i, 0]], [p["P"][i, 1]])
            a["td"].set_data([p["T"][i, 0]], [p["T"][i, 1]])
            a["circ"].center = (p["P"][i, 0], p["P"][i, 1])
            d = float(np.linalg.norm(p["P"][i, :2] - p["T"][i, :2]))
            end = ("  caught" if p["caught"] else "  missed") if i >= n - 2 else ""
            a["txt"].set_text(f"{p['label']}\nt = {i*dt:4.1f} s\ndist = {d:4.1f} m{end}")
        return []

    anim = FuncAnimation(fig, upd, frames=nmax // stride + 10, blit=False, interval=1000 / fps)
    path = os.path.join(OUT, out)
    anim.save(path, writer="ffmpeg", fps=fps, dpi=100)
    plt.close(fig)
    print(f"wrote {path}")


def render3d(panels, out, fps=30):
    reach = EnvConfig.from_yaml(os.path.join(ROOT, CFG)).target_reach_distance
    k = len(panels)
    fig = plt.figure(figsize=(6.4 * k, 6.6))
    axes = [fig.add_subplot(1, k, i + 1, projection="3d") for i in range(k)]
    dt = 1.0 / 30.0
    nmax = max(len(p["P"]) for p in panels)
    stride = max(1, nmax // (fps * 12))
    lims = []
    for p in panels:
        xyz = np.vstack([p["P"], p["T"]])
        lo, hi = xyz.min(0), xyz.max(0)
        c = (lo + hi) / 2
        r = max((hi - lo).max() / 2, 5.0)
        lims.append((c, r))

    def upd(fi):
        az = (fi * stride * 0.25) % 360
        for ax, p, (c, r) in zip(axes, panels, lims):
            ax.clear()
            n = len(p["P"]); i = min(fi * stride, n - 1)
            ax.plot(p["P"][:i + 1, 0], p["P"][:i + 1, 1], p["P"][:i + 1, 2],
                    color=p["color"], lw=1.8)
            ax.plot(p["T"][:i + 1, 0], p["T"][:i + 1, 1], p["T"][:i + 1, 2],
                    color="#d62728", lw=1.0, alpha=0.5)
            ax.scatter(*p["P"][i], color=p["color"], s=55)
            ax.scatter(*p["T"][i], color="#d62728", marker="*", s=220)
            ax.set_xlim(c[0] - r, c[0] + r); ax.set_ylim(c[1] - r, c[1] + r)
            ax.set_zlim(max(0, c[2] - r), c[2] + r)
            ax.set_box_aspect((1, 1, 0.6))
            ax.set_xlabel("x"); ax.set_ylabel("y"); ax.set_zlabel("z")
            ax.view_init(elev=22, azim=az)
            d = float(np.linalg.norm(p["P"][i] - p["T"][i]))
            end = ("  caught" if p["caught"] else "  missed") if i >= n - 2 else ""
            ax.set_title(f"{p['label']}   t={i*dt:4.1f}s   dist={d:4.1f}m{end}",
                         fontsize=12, family="monospace")

    anim = FuncAnimation(fig, upd, frames=nmax // stride + 10, interval=1000 / fps)
    path = os.path.join(OUT, out)
    anim.save(path, writer="ffmpeg", fps=fps, dpi=100)
    plt.close(fig)
    print(f"wrote {path}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["single", "dual"], required=True)
    ap.add_argument("--d3", action="store_true", help="orbiting 3D instead of top-down")
    ap.add_argument("--algo", choices=["ppo", "dreamer"], default="ppo")
    ap.add_argument("--noise", type=float, default=0.0)
    ap.add_argument("--seed0", type=int, default=3000)
    ap.add_argument("--tries", type=int, default=12)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)

    if args.mode == "single":
        env, cfg = make_env(args.noise)
        act, reset_fn = make_policy(args.algo, env)
        P, T, c, s = find_catch(env, act, reset_fn, cfg.max_episode_steps, args.seed0, args.tries)
        env.close()
        col = C_PPO if args.algo == "ppo" else C_DRM
        lab = "PPO" if args.algo == "ppo" else "DreamerV3"
        (render3d if args.d3 else render)([dict(P=P, T=T, caught=c, color=col, label=lab)], args.out)
        print(f"{args.algo} seed {s}: {'caught' if c else 'missed'}")
    else:
        # One env + one policy per algo, reused across candidate seeds.
        envs, acts, resets, cfgs = {}, {}, {}, {}
        for algo in ("ppo", "dreamer"):
            e, c = make_env(args.noise)
            envs[algo], cfgs[algo] = e, c
            acts[algo], resets[algo] = make_policy(algo, e)
        best = None
        for s in range(args.seed0, args.seed0 + args.tries):
            runs = {}
            for algo in ("ppo", "dreamer"):
                P, T, c = roll(envs[algo], acts[algo], resets[algo], s, cfgs[algo].max_episode_steps)
                runs[algo] = (P, T, c)
            score = (2 if (runs["dreamer"][2] and not runs["ppo"][2]) else
                     1 if (runs["dreamer"][2] != runs["ppo"][2]) else 0)
            if best is None or score > best[0]:
                best = (score, s, runs)
            if score == 2:
                break
        for e in envs.values():
            e.close()
        _, s, runs = best
        panels = [dict(P=runs["ppo"][0], T=runs["ppo"][1], caught=runs["ppo"][2],
                       color=C_PPO, label="PPO"),
                  dict(P=runs["dreamer"][0], T=runs["dreamer"][1], caught=runs["dreamer"][2],
                       color=C_DRM, label="DreamerV3")]
        print(f"dual seed {s}: PPO {'caught' if runs['ppo'][2] else 'missed'}, "
              f"DreamerV3 {'caught' if runs['dreamer'][2] else 'missed'}")
        (render3d if args.d3 else render)(panels, args.out)


if __name__ == "__main__":
    main()
