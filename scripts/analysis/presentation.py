#!/usr/bin/env python3
"""The minimal presentation set: five figures, nothing else.

Everything here is a deliberate SUBSET of what the campaign measured. The full
evidence (every arm, every ablation, every caveat) is `docs/reports/
EXPERIMENTS.md` and `scripts/analysis/plot_best_vs_best.py`; this script answers
one question instead -- what do you put on a slide. So: no multi-line
annotations, no footnotes inside the axes, one or two lines per panel, axis
labels of two or three words.

    01_base_task.png      both methods solve the task
    02_training_speed.png capture vs samples, and vs hours
    03_loss.png           the training losses
    04_same_start.png     one episode, same spawn, different flight
    05_noise.png          capture falls as the sensor gets noisier

Data sources are the same files `plot_best_vs_best.py` reads, and its loaders
are imported rather than copied, so the two figures can never disagree.

    ./venv/bin/python scripts/analysis/presentation.py
"""

from __future__ import annotations

import csv
import glob
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)

from scripts.analysis.plot_best_vs_best import (  # noqa: E402
    DREAMER_CHAIN,
    PPO_ARM,
    RUNS,
    SIGMAS,
    _dreamer_hours,
    _monotone,
    dreamer_curve,
    ppo_curves,
)

OUT = os.path.join(ROOT, "results", "presentation")
DEMO = os.path.join(ROOT, "results", "demo", "seed900045", "traj")
CELLS = os.path.join(ROOT, "results", "ppo_vs_dreamer", "robust2")

C_PPO, C_DRM, C_SCR = "#2ca02c", "#1f77b4", "#999999"

# The headline capture rates, as reported in EXPERIMENTS.md E8 / E6.
# PPO is the mean over the four seeds that reached the 1.5M budget (99/95/97/
# 100); the fifth stopped at 1.21M while still climbing and is excluded there,
# but it IS included in the learning curves, where a partial curve is valid.
PPO_FINALS = [0.99, 0.95, 0.97, 1.00]
DRM_FINAL = 0.993
SCRIPTED_FINAL = 1.00

# The EMA ladder of E12c, all at sigma = 8 m. alpha = 1 is the unfiltered
# controller (a one-pole filter with alpha = 1 passes its input through).
ALPHAS = [0.1, 0.2, 0.3, 0.5, 1.0]
ALPHA_CELLS = {0.1: "scripted-ema0.1_tp8.0", 0.2: "scripted-ema0.2_tp8.0",
               0.3: "scripted-ema0.3_tp8.0", 0.5: "scripted-ema0.5_tp8.0",
               1.0: "scripted_tp8.0"}


def _style() -> None:
    plt.rcParams.update({
        "font.size": 13,
        "axes.titlesize": 15,
        "axes.titleweight": "bold",
        "axes.labelsize": 13,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "legend.frameon": False,
        "legend.fontsize": 12,
        "figure.facecolor": "white",
        "savefig.facecolor": "white",
    })


def _save(fig, name: str) -> None:
    os.makedirs(OUT, exist_ok=True)
    p = os.path.join(OUT, name)
    fig.savefig(p, dpi=170, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {p}")


def _cell(tag: str) -> float:
    """Capture rate (%) of one eval cell, or NaN if the cell was never run."""
    p = os.path.join(CELLS, tag, "eval.csv")
    if not os.path.exists(p):
        return float("nan")
    rows = list(csv.DictReader(open(p)))
    return 100 * float(rows[-1]["capture_rate"]) if rows else float("nan")


def _complete(curves, budget=1_450_000):
    """Only the seeds that spent the full budget.

    The fifth seed stopped at 1.21M while still climbing. Averaging a short
    curve with four long ones bends the mean down at the right edge for a
    reason that has nothing to do with the method, and truncating every curve
    at 1.21M throws away the part where PPO actually arrives. EXPERIMENTS.md
    reports this arm at n=4 for the same reason, so the figure matches it.
    """
    full = [c for c in curves if c["steps"][-1] >= budget]
    return full or curves


def _mean_band(ax, curves, xkey, ykey, colour, label, xscale=1.0):
    """Mean over seeds on a common grid, with a min-max band. Never a best run."""
    grid = np.linspace(0, min(c["steps"][-1] for c in curves), 160)
    ys = np.vstack([np.interp(grid, c["steps"], c[ykey]) for c in curves])
    xs = (grid if xkey == "steps"
          else np.vstack([np.interp(grid, c["steps"], c[xkey]) for c in curves]).mean(0))
    ax.plot(xs * xscale, ys.mean(0), color=colour, lw=2.6, label=label, zorder=3)
    ax.fill_between(xs * xscale, ys.min(0), ys.max(0), color=colour, alpha=0.15,
                    lw=0, zorder=1)


# ------------------------------------------------------- 01 the base task ---
def fig_base_task() -> None:
    names = ["Hand-coded\ncontroller", "PPO", "DreamerV3"]
    vals = [100 * SCRIPTED_FINAL, 100 * float(np.mean(PPO_FINALS)), 100 * DRM_FINAL]
    errs = [0.0, 100 * float(np.std(PPO_FINALS)), 0.0]
    cols = [C_SCR, C_PPO, C_DRM]

    fig, ax = plt.subplots(figsize=(6.4, 5.0))
    ax.bar(names, vals, yerr=errs, color=cols, width=0.62, capsize=7,
           error_kw=dict(lw=1.6, ecolor="#444444"))
    for x, v in enumerate(vals):
        ax.text(x, v + 2.2, f"{v:.0f}%", ha="center", fontsize=14,
                fontweight="bold", color=cols[x])
    ax.set_ylim(0, 112)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.set_ylabel("capture rate (%)")
    ax.set_title("Both methods solve the task")
    ax.grid(axis="y", alpha=0.2, lw=0.8)
    ax.set_axisbelow(True)
    _save(fig, "01_base_task.png")


# --------------------------------------------------- 02 speed of training ---
def fig_training_speed(ppo, drm) -> None:
    ppo = _complete(ppo)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(13.0, 5.2))

    _mean_band(a1, ppo, "steps", "cap", C_PPO, "PPO", xscale=1e-6)
    a1.plot(drm["steps"] / 1e6, drm["cap"], color=C_DRM, lw=2.6, label="DreamerV3",
            zorder=3)
    a1.set_xlabel("environment steps (millions)")
    a1.set_ylabel("capture rate (%)")
    a1.set_title("Fewer samples")

    _mean_band(a2, ppo, "hours", "cap", C_PPO, "PPO")
    if np.isfinite(drm["hours"]).any():
        a2.plot(drm["hours"], drm["cap"], color=C_DRM, lw=2.6, label="DreamerV3",
                zorder=3)
    a2.set_xlabel("training time (hours)")
    a2.set_ylabel("capture rate (%)")
    a2.set_title("More hours")

    for ax in (a1, a2):
        ax.set_ylim(-2, 104)
        ax.grid(alpha=0.2, lw=0.8)
        ax.set_axisbelow(True)
        ax.legend(loc="lower right")
    fig.tight_layout()
    _save(fig, "02_training_speed.png")


# ------------------------------------------------------------- 03 the loss ---
def _ppo_loss(col: str):
    """Mean over the full-budget seeds of one `train.csv` column."""
    curves = []
    for f in sorted(glob.glob(os.path.join(
            ROOT, f"results/ppo_vs_dreamer/cap/{PPO_ARM}/ppo/*/metrics/train.csv"))):
        rows = _monotone(list(csv.DictReader(open(f))))
        if not rows:
            continue
        curves.append(dict(steps=np.array([int(r["env_steps"]) for r in rows], float),
                           v=np.array([float(r[col]) for r in rows], float)))
    if not curves:
        return None, None
    curves = _complete(curves)
    grid = np.linspace(0, min(c["steps"][-1] for c in curves), 300)
    ys = np.vstack([np.interp(grid, c["steps"], c["v"]) for c in curves])
    return grid, ys.mean(0)


def _drm_loss(tag: str):
    """One TB scalar, stitched across the resume chain.

    Resumed segments overlap in env_steps (a resume rewinds to the last
    checkpoint), so duplicate steps are averaged rather than drawn twice.
    """
    from tensorboard.backend.event_processing.event_accumulator import (
        EventAccumulator,
    )

    pts: dict[int, list[float]] = {}
    for name in DREAMER_CHAIN:
        d = os.path.join(RUNS, name, "version_0")
        if not os.path.isdir(d):
            continue
        ea = EventAccumulator(d, size_guidance={"scalars": 0})
        ea.Reload()
        if tag not in ea.Tags()["scalars"]:
            continue
        for e in ea.Scalars(tag):
            pts.setdefault(int(e.step), []).append(float(e.value))
    if not pts:
        return None, None
    steps = np.array(sorted(pts), float)
    vals = np.array([np.mean(pts[int(s)]) for s in steps], float)
    return steps, vals


def fig_loss() -> None:
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(13.0, 5.2))

    # One panel per method, never one shared axis. Both numbers are called a
    # "value loss" but they are losses of different quantities under different
    # normalisations (PPO: clipped MSE on GAE returns; DreamerV3: a two-hot
    # cross-entropy in symlog space), so their levels are not comparable and
    # putting them on one axis would invite exactly that comparison.
    ps, pv = _ppo_loss("algo_value_loss")
    if ps is not None:
        a1.plot(ps / 1e6, pv, color=C_PPO, lw=2.2)
    a1.set_yscale("log")
    a1.set_xlabel("environment steps (millions)")
    a1.set_ylabel("value loss")
    a1.set_title("PPO")

    ws, wv = _drm_loss("Loss/world_model_loss")
    if ws is not None:
        a2.plot(ws / 1e6, wv, color=C_DRM, lw=2.2)
    a2.set_yscale("log")
    a2.set_xlabel("environment steps (millions)")
    a2.set_ylabel("world model loss")
    a2.set_title("DreamerV3")

    for ax in (a1, a2):
        ax.grid(alpha=0.2, lw=0.8, which="both")
        ax.set_axisbelow(True)
    fig.tight_layout()
    _save(fig, "03_loss.png")


# ------------------------------------------------------- 04 the same spawn ---
# Each column is one policy, each row one sensor condition. Same seed in every
# panel, so the spawn, the target's route and the noise realisation are
# identical and the only thing that differs is who is flying.
PANELS = [
    [("drm_tp0", "DreamerV3"), ("ppo_tp0", "PPO"), ("scripted_tp0", "Hand-coded")],
    [("drm_tp8", "DreamerV3"), ("ppo_tp8", "PPO"), ("scripted_tp8", "Hand-coded")],
]
ROW_LABEL = ["clean sensor", "noisy sensor"]


def fig_same_start() -> None:
    recs = {}
    for row in PANELS:
        for slug, _ in row:
            p = os.path.join(DEMO, f"{slug}.npz")
            if os.path.exists(p):
                z = np.load(p, allow_pickle=False)
                recs[slug] = {k: z[k] for k in z.files}
    if not recs:
        print("skip 04: no demo trajectories")
        return

    # Framed per ROW, not globally: a clean episode ends in ~16 s and a noisy
    # one runs the full 83 s, so one shared box would shrink the clean row to a
    # corner. Within a row the box IS shared, which is where the comparison is.
    def _box(slugs):
        pts = np.concatenate([recs[s][k] for s in slugs if s in recs
                              for k in ("drone", "target")], 0)
        lo, hi = pts.min(0) - 8, pts.max(0) + 8
        r = float((hi - lo)[:2].max())
        return (hi + lo)[0] / 2, (hi + lo)[1] / 2, r

    boxes = [_box([s for s, _ in row]) for row in PANELS]

    # constrained, not tight: `aspect="equal"` axes shrink after layout, which
    # tight_layout does not account for, and row 2's titles land on row 1's
    # tick labels.
    fig, axes = plt.subplots(2, 3, figsize=(13.2, 9.6), layout="constrained")
    for i, row in enumerate(PANELS):
        cx, cy, rng = boxes[i]
        for j, (slug, name) in enumerate(row):
            ax = axes[i, j]
            if slug not in recs:
                ax.axis("off")
                continue
            r = recs[slug]
            D, T = r["drone"], r["target"]
            caught = bool(r["caught"])
            ax.plot(T[:, 0], T[:, 1], color="#d62728", lw=1.6, label="target")
            ax.plot(D[:, 0], D[:, 1], color=C_DRM if "drm" in slug
                    else C_PPO if "ppo" in slug else "#555555", lw=2.0,
                    label="pursuer")
            ax.plot(D[0, 0], D[0, 1], "o", color="#111111", ms=7)
            ax.plot(D[-1, 0], D[-1, 1], "*" if caught else "x",
                    color="#1a7a1a" if caught else "#111111",
                    ms=18 if caught else 11, markeredgewidth=2.5)
            ax.set_xlim(cx - rng / 2, cx + rng / 2)
            ax.set_ylim(cy - rng / 2, cy + rng / 2)
            ax.set_aspect("equal")
            ax.tick_params(labelsize=10)
            ax.grid(alpha=0.18, lw=0.7)
            ax.set_axisbelow(True)
            if j:
                ax.set_yticklabels([])
            tail = "caught" if caught else "missed"
            ax.set_title(f"{name} — {tail}", fontsize=14,
                         color="#1a7a1a" if caught else "#a11111")
            if i == 1:
                ax.set_xlabel("x (m)")
            if j == 0:
                ax.set_ylabel(f"{ROW_LABEL[i]}\ny (m)", fontsize=13)
    axes[0, 0].legend(loc="lower left")
    fig.suptitle("Same start, same target — different flight", fontsize=17,
                 fontweight="bold")
    _save(fig, "04_same_start.png")


# ---------------------------------------------------------------- 05 noise ---
def fig_noise() -> None:
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(13.0, 5.2))

    # sigma = 0 was measured by the headline eval, not by the noise sweep, so
    # it is taken from there rather than left as a gap at the left edge.
    clean = {"DreamerV3": 100 * DRM_FINAL,
             "PPO": 100 * float(np.mean(PPO_FINALS)),
             "Hand-coded": 100 * SCRIPTED_FINAL}
    series = [(["drm", "drm-316k"], C_DRM, "DreamerV3"),
              (["ppo", "ppo-s4", "ppo-lrd-s2", "ppo-lrd-s4"], C_PPO, "PPO"),
              (["scripted"], C_SCR, "Hand-coded")]
    for tags, colour, label in series:
        xs, ys = [0.0], [clean[label]]
        for s in SIGMAS:
            if s == 0.0:
                continue
            vals = [v for v in (_cell(f"{t}_tp{s}") for t in tags) if np.isfinite(v)]
            if vals:
                xs.append(s); ys.append(float(np.mean(vals)))
        a1.plot(xs, ys, "-o", color=colour, lw=2.6, ms=6, label=label)
    a1.set_xlabel("sensor noise (m)")
    a1.set_ylabel("capture rate (%)")
    a1.set_title("Noisier sensor, fewer catches")
    a1.set_xticks([0, 2, 4, 6, 8, 10])
    a1.legend(loc="lower left")

    av = [_cell(ALPHA_CELLS[a]) for a in ALPHAS]
    a2.plot(ALPHAS, av, "-o", color="#111111", lw=2.6, ms=7)
    for a, v in zip(ALPHAS, av):
        if np.isfinite(v):
            a2.annotate(f"{v:.0f}%", (a, v), textcoords="offset points",
                        xytext=(0, 11), ha="center", fontsize=12)
    a2.set_xlabel("filter alpha")
    a2.set_ylabel("capture rate (%)")
    a2.set_title("Less smoothing, fewer catches")
    a2.set_xticks(ALPHAS)

    for ax in (a1, a2):
        ax.set_ylim(-4, 110)
        ax.grid(alpha=0.2, lw=0.8)
        ax.set_axisbelow(True)
    fig.tight_layout()
    _save(fig, "05_noise.png")


def main() -> None:
    _style()
    ppo, drm = ppo_curves(), dreamer_curve()
    fig_base_task()
    fig_training_speed(ppo, drm)
    fig_loss()
    fig_same_start()
    fig_noise()


if __name__ == "__main__":
    main()
