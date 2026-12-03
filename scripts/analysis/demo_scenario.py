#!/usr/bin/env python3
"""One fixed far-spawn chase episode, flown by EVERY arm, rendered to video.

WHY A SINGLE SCENARIO. Every capture number in this campaign is an average
over 100 random episodes, which is the right way to measure and the wrong way
to show. A viewer cannot see an average; they can see two drones and whether
one catches the other. Holding the episode fixed -- same seed, so the same
spawn positions and the same 2-opt target route -- turns a table of rates into
a set of clips that differ ONLY in the thing under test (which policy flies,
how much noise its sensor has, whether it filters). Anything that looks
different between two clips in this folder is caused by the arm, not by luck.

The scenario is picked for a LARGE initial separation, because that is where
the arms visibly diverge: at a short spawn almost everything captures and all
the clips look the same.

WHAT EACH CLIP SHOWS. Besides the true pursuer/target tracks, a noisy clip also
draws what the policy actually SEES (the perturbed target position, as a faint
scatter) and, for the EMA arm, the filtered estimate it acts on. That is the
whole E12c mechanism argument in one frame: the same noise cloud, with and
without one scalar of filter state.

    # pick the scenario, fly all arms, render everything
    ./venv/bin/python scripts/analysis/demo_scenario.py --all

    # reuse a chosen scenario, only re-render (no physics)
    ./venv/bin/python scripts/analysis/demo_scenario.py --seed 777042 --render-only

    # side-by-side of two arms already flown
    ./venv/bin/python scripts/analysis/demo_scenario.py --seed 777042 \
        --grid drm_tp8,ppo_tp8 --grid-name dreamer_vs_ppo_noisy

Artifacts land under results/demo/<scenario>/ : traj/*.npz, video/*.mp4,
manifest.csv, README.md. Nothing here is committed (results/ is gitignored).
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FFMpegWriter, FuncAnimation
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401

import imageio_ffmpeg

matplotlib.rcParams["animation.ffmpeg_path"] = imageio_ffmpeg.get_ffmpeg_exe()

from envs.core.config import EnvConfig  # noqa: E402
from scripts.eval import build_eval_env, load_policy  # noqa: E402
from scripts.ppo_vs_dreamer.eval_common import _classify_outcome  # noqa: E402

CONFIG = "configs/target/chase_pursuit_big_v3.yaml"
CAP = "results/ppo_vs_dreamer/cap"
MEM = "results/ppo_vs_dreamer/mem"
DRM_CFG = "resume_ckpts/version_0/config.yaml"

# The noise RNG is seeded independently of the episode seed and identically for
# every arm, so two noisy clips of the same scenario see the SAME noise
# realisation. Without this, a lucky draw could explain a difference between
# two arms and the clips would prove nothing.
NOISE_SEED = 777_000

# slug | label | kind | checkpoint | sigma | ema
# The five learned/scripted arms of E12d/E12f at sigma 0 and 8 -- the two ends
# of the dose-response curve in fig `dose_response_sigma`. sigma=8 is ~6.7x the
# 1.2 m catch radius, the cell where the arms are furthest apart.
ARMS: list[tuple[str, str, str, str, float, float]] = [
    ("scripted_tp0", "scripted lead-pursuit", "scripted", "", 0.0, 0.0),
    ("ppo_tp0", "PPO-MLP (141k params)", "ppo", f"{CAP}/rep1_purev3/ppo/5/checkpoints/best.zip", 0.0, 0.0),
    ("ppomatch_tp0", "PPO-MLP matched (2.1M params)", "ppo", f"{CAP}/match_pol_lrdecay/ppo/2/checkpoints/best.zip", 0.0, 0.0),
    ("lstm_tp0", "PPO + LSTM", "ppo", f"{MEM}/lstm/ppo/2/checkpoints/best.zip", 0.0, 0.0),
    ("drm_tp0", "DreamerV3-S", "dreamer", "resume_ckpts/best_332k_994pct.ckpt", 0.0, 0.0),
    ("scripted_tp8", "scripted lead-pursuit", "scripted", "", 8.0, 0.0),
    ("ema01_tp8", "scripted + EMA(a=0.1)", "scripted", "", 8.0, 0.1),
    ("ema03_tp8", "scripted + EMA(a=0.3)", "scripted", "", 8.0, 0.3),
    ("ppo_tp8", "PPO-MLP (141k params)", "ppo", f"{CAP}/rep1_purev3/ppo/5/checkpoints/best.zip", 8.0, 0.0),
    ("lstm_tp8", "PPO + LSTM", "ppo", f"{MEM}/lstm/ppo/2/checkpoints/best.zip", 8.0, 0.0),
    ("drm_tp8", "DreamerV3-S", "dreamer", "resume_ckpts/best_332k_994pct.ckpt", 8.0, 0.0),
]

_POS = slice(0, 3)
_REL = slice(9, 12)


# ---------------------------------------------------------------- scenario ---
def pick_seed(config_path: str, lo: int, hi: int) -> tuple[int, float]:
    """The far-spawn scenario: the seed with the largest initial separation.

    Reset-only, so this costs a fraction of a rollout. The search range is
    disjoint from every eval seed base in the campaign (100000 / 777000), so a
    demo scenario can never be mistaken for a measured episode.
    """
    cfg = EnvConfig.from_yaml(config_path)
    from envs.tasks.drone_chase_env import DroneChaseEnv

    env = DroneChaseEnv(config=cfg)
    best, best_d = lo, -1.0
    for s in range(lo, hi):
        obs, _ = env.reset(seed=s)
        d = float(np.linalg.norm(obs["state"][_REL]))
        if d > best_d:
            best, best_d = s, d
    env.close()
    return best, best_d


# ----------------------------------------------------------------- rollout ---
def rollout(slug: str, label: str, kind: str, ckpt: str, sigma: float, ema: float,
            seed: int, config_path: str) -> dict:
    algo = {"scripted": "scripted", "ppo": "ppo", "dreamer": "dreamer_v3"}[kind]
    policy, _ = load_policy(ckpt, algo, "cpu",
                            DRM_CFG if kind == "dreamer" else None,
                            scripted_ema=ema)
    env = build_eval_env(config_path, "waypoints", sigma, 0,
                         seed_for_noise=NOISE_SEED, noise_dims="target_pos")
    obs, _ = env.reset(seed=seed)
    policy.reset()
    observed: list[np.ndarray] = []
    filtered: list[np.ndarray] = []
    done = terminated = False
    caught = False
    steps = 0
    while not done:
        state = np.asarray(obs["state"], dtype=float)
        # What the policy sees, in world coordinates. Own position is not
        # perturbed in these cells, so this is exactly the corrupted target.
        observed.append(state[_POS] + state[_REL])
        action = np.asarray(policy.act(obs), dtype=np.float32)
        f = getattr(policy, "_filt", None)
        filtered.append(np.asarray(f, dtype=float).copy() if f is not None
                        else np.full(3, np.nan))
        obs, _r, terminated, truncated, info = env.step(action)
        steps += 1
        caught = bool(info.get("is_success", False))
        done = terminated or truncated
    outcome = _classify_outcome(env, caught, terminated)
    drone = np.asarray(env.positions, dtype=float)
    target = np.asarray(env.target_positions, dtype=float)
    dt = 1.0 / env.config.agent_hz
    reach = float(env.config.target_reach_distance)
    env.close()
    return {
        "slug": slug, "label": label, "sigma": sigma, "ema": ema,
        "drone": drone, "target": target,
        "observed": np.asarray(observed, dtype=float),
        "filtered": np.asarray(filtered, dtype=float),
        "dt": dt, "reach_distance": reach, "caught": caught,
        "outcome": outcome, "steps": steps, "seed": seed,
        "min_distance": float(np.min(np.linalg.norm(drone - target, axis=1))),
        "time_to_capture": steps * dt if caught else float("nan"),
    }


def save_npz(rec: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **{k: v for k, v in rec.items()})


# ------------------------------------------------------------------ render ---
_BLUE, _RED, _GREY = "#1f77b4", "#d62728", "#999999"


def _bounds(*tracks: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Shared square view box holding every sample of every track.

    Used by the static contact sheet, where showing each arm's whole flight on
    one common scale is the point. The animations cannot use this -- the target
    roams ~170 m, so a box holding the full flight reduces the chase itself to a
    few pixels -- they use `_camera_track` instead.
    """
    allp = np.concatenate([t for t in tracks if t.size], 0)
    allp = allp[np.isfinite(allp).all(1)]
    lo, hi = allp.min(0) - 3, allp.max(0) + 3
    rng = (hi - lo).max()
    ctr = (hi + lo) / 2
    return ctr - rng / 2, ctr + rng / 2


def _camera_track(recs: list[dict], frames: list[int], alpha: float = 0.06,
                  span_min: float = 40.0) -> list[tuple[np.ndarray, np.ndarray]]:
    """A chase camera shared by every panel of a side-by-side clip.

    A static box cannot work here: the target itself roams ~170 m, so the whole
    flight only fits in a cube in which the actual chase is a few pixels wide.
    The camera therefore tracks the target (the one object common to all panels)
    and its span follows the MEDIAN pursuer-target separation, so it zooms in as
    the chase closes. One camera for all panels, so the panels stay comparable;
    a pursuer that is far outside is NaN-clipped by `_clip` and its overlay says
    `(pursuer off view)` -- the printed separation is always the true one.
    Centre and span are EMA-smoothed so the view glides instead of jumping.
    """
    anchor = max(recs, key=lambda r: len(r["drone"]))["target"]
    ctr = sp = None
    out: list[tuple[np.ndarray, np.ndarray]] = []
    for t in frames:
        c = anchor[min(t, len(anchor) - 1)].astype(float)
        seps = [float(np.linalg.norm(r["drone"][min(t, len(r["drone"]) - 1)]
                                     - r["target"][min(t, len(r["target"]) - 1)]))
                for r in recs]
        s = max(span_min, 2.4 * float(np.median(seps)) + 20.0)
        ctr = c if ctr is None else (1 - alpha) * ctr + alpha * c
        sp = s if sp is None else (1 - alpha) * sp + alpha * s
        half = np.full(3, sp / 2)
        out.append((ctr - half, ctr + half))
    return out


def _clip(P: np.ndarray, lo: np.ndarray, hi: np.ndarray) -> np.ndarray:
    """Blank (NaN) every sample outside the view box, so lines break at the edge."""
    out = np.array(P, dtype=float, copy=True)
    inside = ((out >= lo) & (out <= hi)).all(1)
    out[~inside] = np.nan
    return out


def render_one(rec: dict, out: Path, fps: int = 30, stride: int = 3,
               trail: int = 120, scenario: str = "") -> None:
    drone, target = rec["drone"], rec["target"]
    observed, filtered = rec["observed"], rec["filtered"]
    dt, reach = float(rec["dt"]), float(rec["reach_distance"])
    sigma, ema = float(rec["sigma"]), float(rec["ema"])
    dist = np.linalg.norm(drone - target, axis=1)
    T = len(drone)
    idx = list(range(0, T, stride))
    if idx[-1] != T - 1:
        idx.append(T - 1)
    # The observed cloud is only honest where it exists: observed[] is indexed
    # by DECISION, drone[] by env step. They coincide at action_repeat=1, which
    # every arm in this campaign uses, but clamp anyway rather than mis-align.
    n_obs = len(observed)
    # Chase camera, not a static box: the target roams far enough that a cube
    # holding the whole flight renders the chase itself as a few pixels.
    cam = _camera_track([rec], idx)

    fig = plt.figure(figsize=(13.0, 6.6), dpi=110)
    gs = fig.add_gridspec(1, 2, width_ratios=[1.75, 1.0], wspace=0.17)
    ax = fig.add_subplot(gs[0, 0], projection="3d")
    axd = fig.add_subplot(gs[0, 1])

    ax.set_xlabel("x (m)"); ax.set_ylabel("y (m)"); ax.set_zlabel("alt (m)")

    (d_line,) = ax.plot([], [], [], "-", color=_BLUE, lw=2.1, label=f"pursuer: {rec['label']}")
    (t_line,) = ax.plot([], [], [], "-", color=_RED, lw=2.0, label="target (true)")
    (d_dot,) = ax.plot([], [], [], "o", color=_BLUE, ms=8)
    (t_dot,) = ax.plot([], [], [], "o", color=_RED, ms=8)
    (link,) = ax.plot([], [], [], ":", color="gray", lw=1.0)
    (o_dots,) = ax.plot([], [], [], ".", color="#f0a3a3", ms=4.5, alpha=0.75,
                        label="target as OBSERVED" if sigma > 0 else None)
    (f_line,) = ax.plot([], [], [], "--", color="#111111", lw=1.5,
                        label="filtered estimate" if ema > 0 else None)
    ax.legend(loc="upper right", fontsize=8.5)
    txt = ax.text2D(0.02, 0.98, "", transform=ax.transAxes, fontsize=9.5,
                    va="top", family="monospace",
                    bbox=dict(facecolor="white", alpha=0.78, pad=4))

    axd.plot(np.arange(T) * dt, dist, color=_BLUE, lw=1.6)
    axd.axhline(reach, color="#2ca02c", lw=1.2, ls="--")
    axd.text(0.02, reach, f" catch radius {reach:.1f} m", color="#2ca02c",
             fontsize=8, va="bottom")
    if sigma > 0:
        axd.axhline(sigma, color=_RED, lw=1.0, ls=":")
        axd.text(0.02, sigma, f" noise sigma = {sigma:g} m", color=_RED,
                 fontsize=8, va="bottom")
    (cursor,) = axd.plot([], [], "o", color="#111111", ms=6)
    (vline,) = axd.plot([], [], "-", color="#111111", lw=0.8, alpha=0.5)
    axd.set_xlabel("time (s)"); axd.set_ylabel("pursuer-target separation (m)")
    axd.set_xlim(0, max(1e-3, (T - 1) * dt)); axd.set_ylim(0, dist.max() * 1.06)
    axd.grid(alpha=0.25, lw=0.7)

    verdict = "CAUGHT" if bool(rec["caught"]) else str(rec["outcome"]).upper()
    head = f"{rec['label']}   |   sigma = {sigma:g} m" + (f"   |   EMA a = {ema:g}" if ema else "")
    fig.suptitle(f"{head}      [{verdict}]", fontsize=12.5, fontweight="bold")
    fig.text(0.012, 0.015,
             f"{scenario}  --  identical spawn, identical target route and "
             f"identical noise realisation across every clip in this folder.",
             fontsize=8, color="#666666")

    def upd(fi: int):
        i = idx[fi]
        s = max(0, i - trail * stride)
        lo, hi = cam[fi]
        dr, tg = _clip(drone, lo, hi), _clip(target, lo, hi)
        ob, fl = _clip(observed, lo, hi), _clip(filtered, lo, hi)
        d_line.set_data(dr[s:i + 1, 0], dr[s:i + 1, 1]); d_line.set_3d_properties(dr[s:i + 1, 2])
        t_line.set_data(tg[s:i + 1, 0], tg[s:i + 1, 1]); t_line.set_3d_properties(tg[s:i + 1, 2])
        d_dot.set_data(dr[i:i + 1, 0], dr[i:i + 1, 1]); d_dot.set_3d_properties(dr[i:i + 1, 2])
        t_dot.set_data(tg[i:i + 1, 0], tg[i:i + 1, 1]); t_dot.set_3d_properties(tg[i:i + 1, 2])
        link.set_data([dr[i, 0], tg[i, 0]], [dr[i, 1], tg[i, 1]])
        link.set_3d_properties([dr[i, 2], tg[i, 2]])
        if sigma > 0 and n_obs:
            a, b = max(0, min(i, n_obs - 1) - 24), min(i, n_obs - 1) + 1
            o_dots.set_data(ob[a:b, 0], ob[a:b, 1]); o_dots.set_3d_properties(ob[a:b, 2])
        if ema > 0 and n_obs:
            a, b = max(0, min(i, n_obs - 1) - trail), min(i, n_obs - 1) + 1
            f_line.set_data(fl[a:b, 0], fl[a:b, 1]); f_line.set_3d_properties(fl[a:b, 2])
        ax.set_xlim(lo[0], hi[0]); ax.set_ylim(lo[1], hi[1])
        ax.set_zlim(max(0.0, lo[2]), max(hi[2], lo[2] + 1.0))
        ax.view_init(elev=24, azim=(fi * 0.4) % 360)
        cursor.set_data([i * dt], [dist[i]])
        vline.set_data([i * dt, i * dt], [0, dist[i]])
        txt.set_text(f"t = {i * dt:5.1f} s   step {i:4d}/{T}\n"
                     f"separation = {dist[i]:6.2f} m\n"
                     f"episode min = {dist.min():.2f} m")
        return d_line, t_line, d_dot, t_dot, link, o_dots, f_line, txt, cursor, vline

    anim = FuncAnimation(fig, upd, frames=len(idx), interval=1000 / fps, blit=False)
    out.parent.mkdir(parents=True, exist_ok=True)
    anim.save(str(out), writer=FFMpegWriter(fps=fps, bitrate=2800))
    plt.close(fig)
    print(f"  wrote {out}")


# Slide labels: the arm names carry their parameter counts because the report
# needs to tell `ppo` from `ppomatch`, which is noise on a slide where only two
# arms are shown side by side.
SHORT = {
    "scripted": "Hand-coded", "ema01": "Hand-coded + filter",
    "ema03": "Hand-coded + filter", "ppo": "PPO", "ppomatch": "PPO",
    "lstm": "PPO + LSTM", "drm": "DreamerV3",
}


def _short(rec: dict) -> str:
    return SHORT.get(str(rec["slug"]).rsplit("_", 1)[0], str(rec["label"]))


def render_grid(recs: list[dict], out: Path, fps: int = 25, scenario: str = "",
                minimal: bool = False, title: str = "") -> None:
    """Several arms of the SAME scenario side by side, on a shared clock.

    `minimal` is the slide variant: the method's name, the clock, the current
    separation, and nothing else. Everything it drops (sigma, EMA alpha, the
    scenario line, the off-view warning) is diagnostic -- useful when deciding
    whether a clip is trustworthy, pure clutter once that is settled.
    """
    n = len(recs)
    stride = max(1, max(len(r["drone"]) for r in recs) // 320)
    Tmax = max(len(r["drone"]) for r in recs)
    frames = list(range(0, Tmax, stride)) + [Tmax - 1]
    cam = _camera_track(recs, frames)

    fig = plt.figure(figsize=(6.6 * n, 6.4), dpi=110)
    panels = []
    for j, r in enumerate(recs):
        axj = fig.add_subplot(1, n, j + 1, projection="3d")
        axj.set_xlabel("x (m)"); axj.set_ylabel("y (m)"); axj.set_zlabel("alt (m)")
        sig = float(r["sigma"])
        v = "CAUGHT " + f"{float(r['time_to_capture']):.1f}s" if bool(r["caught"]) else str(r["outcome"]).upper()
        if minimal:
            axj.set_title(_short(r), fontsize=17, fontweight="bold")
        else:
            axj.set_title(f"{r['label']}\nsigma={sig:g}" + (f", EMA a={float(r['ema']):g}" if float(r["ema"]) else "")
                          + f"   [{v}]", fontsize=11, fontweight="bold")
        (dl,) = axj.plot([], [], [], "-", color=_BLUE, lw=2.1, label="pursuer")
        (tl,) = axj.plot([], [], [], "-", color=_RED, lw=2.0, label="target")
        (dd,) = axj.plot([], [], [], "o", color=_BLUE, ms=8)
        (td,) = axj.plot([], [], [], "o", color=_RED, ms=8)
        tx = axj.text2D(0.02, 0.97, "", transform=axj.transAxes,
                        fontsize=14 if minimal else 10,
                        va="top", family="monospace",
                        bbox=dict(facecolor="white", alpha=0.75, pad=3))
        axj.legend(loc="upper right", fontsize=11 if minimal else 8.5)
        panels.append((axj, dl, tl, dd, td, tx, r))

    if minimal:
        if title:
            fig.suptitle(title, fontsize=19, fontweight="bold")
    else:
        fig.suptitle(f"Same episode, same noise -- {scenario}", fontsize=13)

    def upd(fi: int):
        t = frames[fi]
        az = (fi * 0.4) % 360
        gl, gh = cam[fi]
        for axj, dl, tl, dd, td, tx, r in panels:
            Dtrue, Ttrue = r["drone"], r["target"]
            dt = float(r["dt"])
            i = min(t, len(Dtrue) - 1)
            over = t >= len(Dtrue) - 1
            # A finished panel holds its own last moment, framed on its own
            # endgame -- following the shared camera (which keeps chasing the
            # still-flying target of the longer episode) would push a caught
            # pursuer off view and read as a failure.
            if over:
                c = Ttrue[-1].astype(float)
                half = np.full(3, max(40.0, 2.4 * float(np.linalg.norm(Dtrue[-1] - Ttrue[-1])) + 20.0) / 2)
                lo, hi = c - half, c + half
            else:
                lo, hi = gl, gh
            D, Tg = _clip(Dtrue, lo, hi), _clip(Ttrue, lo, hi)
            s = max(0, i - 140)
            dl.set_data(D[s:i + 1, 0], D[s:i + 1, 1]); dl.set_3d_properties(D[s:i + 1, 2])
            tl.set_data(Tg[s:i + 1, 0], Tg[s:i + 1, 1]); tl.set_3d_properties(Tg[s:i + 1, 2])
            dd.set_data(D[i:i + 1, 0], D[i:i + 1, 1]); dd.set_3d_properties(D[i:i + 1, 2])
            td.set_data(Tg[i:i + 1, 0], Tg[i:i + 1, 1]); td.set_3d_properties(Tg[i:i + 1, 2])
            sep = float(np.linalg.norm(Dtrue[i] - Ttrue[i]))
            if minimal:
                end = "caught" if bool(r["caught"]) else "missed"
                tx.set_text(f"t = {t * dt:4.1f} s\ndistance = {sep:5.1f} m"
                            + (f"\n{end}" if over else ""))
                axj.set_xlim(lo[0], hi[0]); axj.set_ylim(lo[1], hi[1])
                axj.set_zlim(max(0.0, lo[2]), max(hi[2], lo[2] + 1.0))
                axj.view_init(elev=24, azim=az)
                continue
            tag =("*** CAUGHT ***" if bool(r["caught"]) else str(r["outcome"]).upper()) if over else "chasing..."
            # The clock is GLOBAL (the longest episode drives it) and a panel
            # that has already ended says so, rather than silently freezing at
            # its own last timestamp and reading like a different clock.
            held = "   [ended]" if (over and i < t) else ""
            # The separation is always the TRUE one; the marker may be missing
            # because the pursuer has wandered out of the shared view box.
            if not np.isfinite(D[i]).all():
                tag += "   (pursuer off view)"
            tx.set_text(f"t = {t * dt:4.1f} s{held}\nsep = {sep:5.1f} m\n{tag}")
            axj.set_xlim(lo[0], hi[0]); axj.set_ylim(lo[1], hi[1])
            axj.set_zlim(max(0.0, lo[2]), max(hi[2], lo[2] + 1.0))
            axj.view_init(elev=24, azim=az)
        return []

    anim = FuncAnimation(fig, upd, frames=len(frames), interval=1000 / fps, blit=False)
    out.parent.mkdir(parents=True, exist_ok=True)
    anim.save(str(out), writer=FFMpegWriter(fps=fps, bitrate=3200))
    plt.close(fig)
    print(f"  wrote {out}")


def render_sheet(recs: list[dict], out: Path, scenario: str = "") -> None:
    """One static top-down panel per arm -- the whole folder on a single slide.

    A video shows one arm at a time and a reviewer cannot hold eleven clips in
    their head. The contact sheet is the index: same axes everywhere, so the
    shape of each chase is directly comparable, and the clips are the detail
    view for whichever two panels prompt a question.
    """
    rows = sorted(recs, key=lambda r: (float(r["sigma"]), float(r["ema"]), r["slug"]))
    n = len(rows)
    ncol = min(6, n)
    nrow = int(np.ceil(n / ncol))
    lo, hi = _bounds(*[r[k] for r in rows for k in ("drone", "target")])
    # Three-line titles need real vertical room: at the default spacing row 2's
    # title lands on top of row 1's x-axis.
    fig, axes = plt.subplots(nrow, ncol, figsize=(3.05 * ncol, 4.15 * nrow), dpi=150)
    axes = np.atleast_1d(axes).ravel()
    for ax, r in zip(axes, rows):
        D, Tg = r["drone"], r["target"]
        caught = bool(r["caught"])
        ax.plot(Tg[:, 0], Tg[:, 1], "-", color=_RED, lw=1.3, label="target")
        ax.plot(D[:, 0], D[:, 1], "-", color=_BLUE, lw=1.5, label="pursuer")
        ax.plot(D[0, 0], D[0, 1], "o", color=_BLUE, ms=5)
        ax.plot(Tg[0, 0], Tg[0, 1], "o", color=_RED, ms=5)
        ax.plot(D[-1, 0], D[-1, 1], "*" if caught else "x",
                color="#2ca02c" if caught else "#111111", ms=13 if caught else 9,
                markeredgewidth=2)
        sig, ema = float(r["sigma"]), float(r["ema"])
        head = f"{r['label']}\nsigma={sig:g}" + (f", EMA a={ema:g}" if ema else "")
        tail = (f"CAUGHT {float(r['time_to_capture']):.1f} s" if caught
                else f"{str(r['outcome']).upper()}, min {float(r['min_distance']):.1f} m")
        ax.set_title(f"{head}\n{tail}", fontsize=8.4,
                     color="#1a7a1a" if caught else "#a11")
        ax.set_xlim(lo[0], hi[0]); ax.set_ylim(lo[1], hi[1])
        ax.set_aspect("equal"); ax.grid(alpha=0.22, lw=0.6)
        ax.tick_params(labelsize=6.5)
    for ax in axes[n:]:
        ax.axis("off")
    axes[0].legend(fontsize=7, loc="lower left")
    fig.suptitle(f"One episode, eleven policies -- {scenario}  (top-down; * = capture, x = miss)",
                 fontsize=12.5, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.945), h_pad=3.0, w_pad=1.1)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out)
    plt.close(fig)
    print(f"  wrote {out}")


# ------------------------------------------------------------------- driver ---
def load_rec(path: Path) -> dict:
    z = np.load(path, allow_pickle=False)
    rec = {k: z[k] for k in z.files}
    for k in ("slug", "label", "outcome"):
        rec[k] = str(rec[k])
    rec["caught"] = bool(rec["caught"])
    return rec


def write_manifest(recs: list[dict], root: Path, seed: int, start_d: float) -> None:
    rows = sorted(recs, key=lambda r: (float(r["sigma"]), r["slug"]))
    with open(root / "manifest.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["slug", "label", "sigma", "ema", "outcome", "caught",
                    "time_to_capture_s", "min_distance_m", "steps"])
        for r in rows:
            w.writerow([r["slug"], r["label"], f"{float(r['sigma']):g}", f"{float(r['ema']):g}",
                        r["outcome"], int(bool(r["caught"])),
                        f"{float(r['time_to_capture']):.2f}" if bool(r["caught"]) else "",
                        f"{float(r['min_distance']):.2f}", int(r["steps"])])
    lines = [
        f"# Demo scenario `seed {seed}`",
        "",
        f"One episode of the chase task (`{CONFIG}`), initial separation "
        f"**{start_d:.1f} m**, flown by every arm of the comparison. Same seed "
        "everywhere, so the spawn positions, the target's 2-opt route and the "
        f"noise realisation (noise RNG seed {NOISE_SEED}) are identical in every "
        "clip; only the policy and its observation conditions change.",
        "",
        "Single-episode outcomes are an illustration, NOT a measurement -- the "
        "campaign's numbers are means over 100 episodes per cell and live in "
        "`docs/reports/EXPERIMENTS.md`. A clip can catch where its arm's rate is "
        "low, and vice versa.",
        "",
        "| clip | policy | sigma (m) | EMA | outcome | catch time | min sep |",
        "|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        ct = f"{float(r['time_to_capture']):.1f} s" if bool(r["caught"]) else "--"
        lines.append(f"| `video/{r['slug']}.mp4` | {r['label']} | {float(r['sigma']):g} | "
                     f"{float(r['ema']):g} | {r['outcome']} | {ct} | "
                     f"{float(r['min_distance']):.2f} m |")
    slugs = {r["slug"] for r in rows}
    extra = sorted(p for p in (root / "video").glob("*.mp4") if p.stem not in slugs)
    if extra or (root / "overview.png").exists():
        lines += ["", "**Comparisons.**", ""]
        if (root / "overview.png").exists():
            lines.append("- `overview.png` — all arms as one static top-down contact sheet; "
                         "the index for the clips.")
        for p in extra:
            lines.append(f"- `video/{p.name}` — side-by-side on a shared clock and a shared "
                         "chase camera; a panel that has ended holds its endgame.")
    lines += [
        "",
        "`traj/*.npz` holds the raw tracks (`drone`, `target`, `observed`, "
        "`filtered`) so a clip can be re-rendered without re-running physics:",
        "",
        "```",
        f"./venv/bin/python scripts/analysis/demo_scenario.py --seed {seed} --render-only",
        "```",
    ]
    (root / "README.md").write_text("\n".join(lines) + "\n")
    print(f"  wrote {root/'manifest.csv'} and {root/'README.md'}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seed", type=int, default=None,
                    help="scenario seed; omit to search for the far-spawn one")
    ap.add_argument("--scan", default="900000:900060",
                    help="lo:hi seed range searched for the largest initial separation")
    ap.add_argument("--config-path", default=CONFIG)
    ap.add_argument("--arms", default="",
                    help="comma-separated slugs to fly (default: all)")
    ap.add_argument("--all", action="store_true", help="fly every arm (default)")
    ap.add_argument("--render-only", action="store_true",
                    help="re-render from traj/*.npz, no physics")
    ap.add_argument("--no-video", action="store_true", help="roll out and save npz only")
    ap.add_argument("--sheet", action="store_true",
                    help="static top-down contact sheet of every flown arm (no video)")
    ap.add_argument("--grid", default="", help="comma-separated slugs for a side-by-side clip")
    ap.add_argument("--grid-name", default="grid")
    ap.add_argument("--minimal", action="store_true",
                    help="slide variant of --grid: method name, clock, distance, nothing else")
    ap.add_argument("--title", default="", help="suptitle for --minimal")
    ap.add_argument("--grid-out", default="",
                    help="write the --grid clip here instead of <scenario>/video/")
    ap.add_argument("--out-root", default="results/demo")
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--stride", type=int, default=3)
    args = ap.parse_args()

    if args.seed is None:
        lo, hi = (int(x) for x in args.scan.split(":"))
        print(f"[demo] scanning seeds {lo}..{hi} for the largest initial separation ...")
        seed, start_d = pick_seed(args.config_path, lo, hi)
        print(f"[demo] scenario seed {seed}: initial separation {start_d:.1f} m")
    else:
        seed, start_d = args.seed, float("nan")

    root = Path(args.out_root) / f"seed{seed}"
    (root / "traj").mkdir(parents=True, exist_ok=True)

    want = [s for s in args.arms.split(",") if s] or [a[0] for a in ARMS]
    recs: list[dict] = []
    for slug, label, kind, ckpt, sigma, ema in ARMS:
        if slug not in want and not (args.grid or args.sheet):
            continue
        npz = root / "traj" / f"{slug}.npz"
        if args.render_only or args.sheet or (args.grid and npz.exists()):
            if not npz.exists():
                print(f"[demo] {slug}: no npz, skipping")
                continue
            rec = load_rec(npz)
        else:
            if kind != "scripted" and not Path(ckpt).exists():
                print(f"[demo] {slug}: MISSING checkpoint {ckpt}, skipping")
                continue
            print(f"[demo] flying {slug} ({label}, sigma={sigma:g}, ema={ema:g}) ...")
            rec = rollout(slug, label, kind, ckpt, sigma, ema, seed, args.config_path)
            save_npz(rec, npz)
            print(f"  {rec['outcome']}  steps={rec['steps']}  min_sep={rec['min_distance']:.2f} m")
        recs.append(rec)

    if not recs:
        print("[demo] nothing to do")
        return 1
    if np.isnan(start_d):
        start_d = float(np.linalg.norm(recs[0]["drone"][0] - recs[0]["target"][0]))

    scen = f"seed {seed}, initial separation {start_d:.1f} m"
    if args.sheet:
        render_sheet(recs, root / "overview.png", scenario=scen)
        # Refresh the index too: --sheet is the natural last step after the
        # per-arm and side-by-side clips exist, so this is where the README
        # can finally list all of them.
        write_manifest(recs, root, seed, start_d)
        return 0
    if args.grid:
        want_grid = [s for s in args.grid.split(",") if s]
        by = {r["slug"]: r for r in recs}
        sel = [by[s] for s in want_grid if s in by]
        if len(sel) < 2:
            print(f"[demo] grid needs >=2 flown arms, have {[r['slug'] for r in sel]}")
            return 1
        dest = (Path(args.grid_out) if args.grid_out
                else root / "video" / f"{args.grid_name}.mp4")
        render_grid(sel, dest, scenario=scen, minimal=args.minimal,
                    title=args.title)
        return 0

    if not args.no_video:
        for rec in recs:
            print(f"[demo] rendering {rec['slug']} ...")
            render_one(rec, root / "video" / f"{rec['slug']}.mp4",
                       fps=args.fps, stride=args.stride, scenario=scen)

    write_manifest(recs, root, seed, start_d)
    (root / "scenario.json").write_text(json.dumps(
        {"seed": seed, "initial_separation_m": start_d, "config": args.config_path,
         "noise_seed": NOISE_SEED, "arms": [r["slug"] for r in recs]}, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
