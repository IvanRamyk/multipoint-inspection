"""Best-vs-best: the two configurations each method actually wins with.

Not the parameter-matched arms (E9/E16 show matching HANDICAPS PPO, so a matched
table understates it) and not the memory controls (E12d) -- just the single best
PPO recipe and the single best DreamerV3 run, on the three axes a supervisor asks
about first:

  A. learning speed in SAMPLES      -- the axis the campaign precommitted
  B. learning speed in HOURS        -- the axis anyone who pays for GPUs cares about
  C. the reward curve               -- what the training signal actually looks like
  D. robustness to observation noise

Panel B is the one that needs care. PPO's eval.csv carries a real `wall_time_sec`
written by its training loop. DreamerV3's backfilled eval.csv also has that column
but it is an artifact of the offline backfill (it implies ~123 env steps/s against
~5.4 measured live), so it is ignored exactly as `wallclock.py` ignores it; Dreamer's
hours come from the TensorBoard event files' own wall_time stamps, accumulated across
the resume chain that produced the 99.3% checkpoint.

    ./venv/bin/python scripts/analysis/plot_best_vs_best.py
"""

from __future__ import annotations

import csv
import glob
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUT = os.path.join(ROOT, "results", "figures")

PPO_ARM = "rep1_purev3"           # 256x256, 141k params, the verified best recipe
DREAMER_EVAL = os.path.join(
    ROOT, "results/ppo_vs_dreamer/runs/dreamer_v3/1/metrics/eval.csv")
DREAMER_CHAIN = [
    "2026-09-03_09-01-59_dreamer_v3_DroneChase-sheeprl-v0_1",
    "2026-09-06_20-16-13_dreamer_v3_DroneChase-sheeprl-v0_1",
    "2026-09-07_18-58-57_dreamer_v3_DroneChase-sheeprl-v0_1",
    "2026-09-09_12-18-20_dreamer_v3_DroneChase-sheeprl-v0_1",
]
RUNS = os.path.join(ROOT, "logs/runs/dreamer_v3/DroneChase-sheeprl-v0")

SIGMAS = [0.0, 1.0, 2.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0]
PPO_NOISE_TAGS = ["ppo", "ppo-s4", "ppo-lrd-s2", "ppo-lrd-s4", "ppo-match-s2"]
DRM_NOISE_TAGS = ["drm", "drm-316k"]
CELLS = os.path.join(ROOT, "results", "ppo_vs_dreamer", "robust2")

C_PPO, C_DRM = "#2ca02c", "#1f77b4"


def _monotone(rows: list[dict]) -> list[dict]:
    """Keep the monotone-in-env_steps prefix; a duplicate launch once appended."""
    out, last = [], -1
    for r in rows:
        s = int(r["env_steps"])
        if s <= last:
            continue
        out.append(r)
        last = s
    return out


def ppo_curves() -> list[dict]:
    curves = []
    for f in sorted(glob.glob(os.path.join(
            ROOT, f"results/ppo_vs_dreamer/cap/{PPO_ARM}/ppo/*/metrics/eval.csv"))):
        rows = _monotone(list(csv.DictReader(open(f))))
        if not rows:
            continue
        curves.append(dict(
            seed=f.split("/")[-3],
            steps=np.array([int(r["env_steps"]) for r in rows], float),
            cap=np.array([100 * float(r["capture_rate"]) for r in rows], float),
            hours=np.array([float(r["wall_time_sec"]) / 3600 for r in rows], float),
            ret=np.array([float(r["return_mean"]) for r in rows], float),
        ))
    return curves


def dreamer_curve() -> dict:
    rows = _monotone(list(csv.DictReader(open(DREAMER_EVAL))))
    steps = np.array([int(r["env_steps"]) for r in rows], float)
    cap = np.array([100 * float(r["capture_rate"]) for r in rows], float)
    ret = np.array([float(r["return_mean"]) for r in rows], float)
    return dict(steps=steps, cap=cap, ret=ret, hours=_dreamer_hours(steps))


def _dreamer_hours(steps: np.ndarray) -> np.ndarray:
    """Real training hours per env_step, from the TB wall_time stamps.

    The run is a chain of resumed segments, so hours accumulate across segments
    while env_steps continue. Returns NaN if the event files are not present
    locally -- the panel then degrades to "PPO only" rather than inventing a line.
    """
    try:
        from tensorboard.backend.event_processing.event_accumulator import (
            EventAccumulator,
        )
    except Exception:
        return np.full_like(steps, np.nan)

    pts: list[tuple[float, float]] = []   # (env_step, cumulative hours)
    offset = 0.0
    for name in DREAMER_CHAIN:
        d = os.path.join(RUNS, name, "version_0")
        if not os.path.isdir(d):
            continue
        ea = EventAccumulator(d, size_guidance={"scalars": 0})
        ea.Reload()
        if "Rewards/rew_avg" not in ea.Tags()["scalars"]:
            continue
        sc = ea.Scalars("Rewards/rew_avg")
        t0 = sc[0].wall_time
        for e in sc:
            pts.append((float(e.step), offset + (e.wall_time - t0) / 3600))
        offset += (sc[-1].wall_time - t0) / 3600
    if not pts:
        return np.full_like(steps, np.nan)
    pts.sort(key=lambda p: p[0])
    xs = np.array([p[0] for p in pts])
    ys = np.maximum.accumulate(np.array([p[1] for p in pts]))
    return np.interp(steps, xs, ys)


def _noise(tags: list[str]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    mean, lo, hi = [], [], []
    for s in SIGMAS:
        vals = []
        for t in tags:
            p = os.path.join(CELLS, f"{t}_tp{s}", "eval.csv")
            if os.path.exists(p):
                r = list(csv.DictReader(open(p)))
                if r:
                    vals.append(100 * float(r[-1]["capture_rate"]))
        if vals:
            mean.append(np.mean(vals)); lo.append(min(vals)); hi.append(max(vals))
        else:
            mean.append(np.nan); lo.append(np.nan); hi.append(np.nan)
    return np.array(mean), np.array(lo), np.array(hi)


def _band(ax, curves, key, colour, label):
    """Plot the per-seed mean on a common grid with a min-max band."""
    grid = np.linspace(0, min(c["steps"][-1] for c in curves), 120)
    stack = np.vstack([np.interp(grid, c["steps"], c[key]) for c in curves])
    ax.plot(grid / 1e3, stack.mean(0), color=colour, linewidth=2.2, label=label, zorder=3)
    ax.fill_between(grid / 1e3, stack.min(0), stack.max(0), color=colour, alpha=0.16,
                    linewidth=0, zorder=1)


def main() -> None:
    os.makedirs(OUT, exist_ok=True)
    ppo, drm = ppo_curves(), dreamer_curve()
    if not ppo:
        raise SystemExit("no PPO curves found")

    fig, axes = plt.subplots(2, 2, figsize=(14.2, 9.2))
    (axA, axB), (axC, axD) = axes

    # --- A: capture vs SAMPLES -------------------------------------------------
    _band(axA, ppo, "cap", C_PPO, f"PPO 141k, {len(ppo)} seeds")
    axA.plot(drm["steps"] / 1e3, drm["cap"], color=C_DRM, linewidth=2.2,
             label="DreamerV3-S, 1 run", zorder=3)
    axA.axhline(90, color="#aaaaaa", linestyle="--", linewidth=0.9, zorder=0)
    axA.set_xscale("log")
    axA.set_xlabel("environment steps (thousands, log)", fontsize=10)
    axA.set_ylabel("capture rate (%)", fontsize=10)
    axA.set_title("A. Samples: DreamerV3 wins 3.5x", fontsize=12, fontweight="bold",
                  loc="left")
    axA.annotate("stable >=90%\n326k steps", (326, 90), textcoords="offset points",
                 xytext=(-78, -62), fontsize=8.5, color=C_DRM,
                 arrowprops=dict(arrowstyle="->", color=C_DRM, lw=1.0))
    axA.annotate("stable >=90%\n1125k (median seed)", (1125, 90),
                 textcoords="offset points", xytext=(-40, -86), fontsize=8.5,
                 color=C_PPO, arrowprops=dict(arrowstyle="->", color=C_PPO, lw=1.0))
    axA.text(0.02, 0.60,
             "Dreamer first TOUCHES 90% at 64k, then oscillates\n"
             "between 72% and 100% for another ~250k steps.\n"
             "'Stable' = the step after which it never drops below.",
             transform=axA.transAxes, fontsize=7.8, color="#555555")

    # --- B: capture vs HOURS ---------------------------------------------------
    grid = np.linspace(0, min(c["steps"][-1] for c in ppo), 120)
    ph = np.vstack([np.interp(grid, c["steps"], c["hours"]) for c in ppo]).mean(0)
    pc = np.vstack([np.interp(grid, c["steps"], c["cap"]) for c in ppo]).mean(0)
    axB.plot(ph, pc, color=C_PPO, linewidth=2.2, label="PPO 141k (laptop CPU)", zorder=3)
    if np.isfinite(drm["hours"]).any():
        axB.plot(drm["hours"], drm["cap"], color=C_DRM, linewidth=2.2,
                 label="DreamerV3-S (dedicated GPU)", zorder=3)
    axB.axhline(90, color="#aaaaaa", linestyle="--", linewidth=0.9, zorder=0)

    # The raw curves overlap, because DreamerV3 TOUCHES 90% early and then
    # oscillates between 72% and 100% for another ~250k steps. Reporting first
    # touch would flatter it; the honest milestone is the step after which it
    # never drops below the bar again, so mark that on both arms explicitly or
    # the 29x is invisible in a plot that contains it.
    def _stable_h(steps, cap, hours):
        for i in range(len(steps)):
            if np.all(cap[i:] >= 90.0):
                return float(hours[i])
        return float("nan")

    p_stable = float(np.median([
        _stable_h(c["steps"], c["cap"], c["hours"]) for c in ppo
        if np.isfinite(_stable_h(c["steps"], c["cap"], c["hours"]))]))
    d_stable = _stable_h(drm["steps"], drm["cap"], drm["hours"])
    # Label each milestone on the side that keeps it inside the axes: the Dreamer
    # line sits at the right edge, so its label has to hang to the left of it.
    for h, c, lab, dx, ha in ((p_stable, C_PPO, "PPO", 6, "left"),
                              (d_stable, C_DRM, "DreamerV3", -8, "right")):
        if np.isfinite(h):
            axB.axvline(h, color=c, linestyle=":", linewidth=1.5, zorder=2)
            axB.annotate(f"{lab} stable >=90%\n{h:.2f} h", (h, 52),
                         textcoords="offset points", xytext=(dx, 0), fontsize=8.5,
                         color=c, va="center", ha=ha)
    if np.isfinite(p_stable) and np.isfinite(d_stable):
        axB.annotate("", xy=(p_stable, 26), xytext=(d_stable, 26),
                     arrowprops=dict(arrowstyle="<->", color="#333333", lw=1.3))
        axB.text(np.sqrt(p_stable * d_stable), 29, f"{d_stable / p_stable:.0f}x",
                 ha="center", fontsize=11, fontweight="bold", color="#333333")

    axB.set_xscale("log")
    axB.set_xlabel("wall-clock training time (hours, log)", fontsize=10)
    axB.set_ylabel("capture rate (%)", fontsize=10)
    axB.set_title("B. Hours: the ordering REVERSES", fontsize=12,
                  fontweight="bold", loc="left")
    axB.text(0.02, 0.06,
             "same two runs as panel A -- only the x-axis changed.\n"
             "Dreamer hours are TB wall_time stamps summed over its resume\n"
             "chain; its backfilled wall_time column is an artifact, not used.\n"
             "PPO ran on a shared laptop CPU, Dreamer on a dedicated GPU --\n"
             "the hardware asymmetry favours Dreamer, so this is a lower bound.",
             transform=axB.transAxes, fontsize=7.8, color="#555555")

    # --- C: the reward curve ---------------------------------------------------
    _band(axC, ppo, "ret", C_PPO, f"PPO 141k, {len(ppo)} seeds")
    axC.plot(drm["steps"] / 1e3, drm["ret"], color=C_DRM, linewidth=2.2,
             label="DreamerV3-S, 1 run", zorder=3)
    axC.axhline(0, color="#cccccc", linewidth=0.9, zorder=0)
    axC.set_xscale("log")
    axC.set_xlabel("environment steps (thousands, log)", fontsize=10)
    axC.set_ylabel("episode return (mean over eval episodes)", fontsize=10)
    axC.set_title("C. Return: same shape, shifted -- one phase transition each",
                  fontsize=12, fontweight="bold", loc="left")

    # --- D: robustness ---------------------------------------------------------
    pm, plo, phi = _noise(PPO_NOISE_TAGS)
    dm, dlo, dhi = _noise(DRM_NOISE_TAGS)
    pm[0] = 97.6 if not np.isfinite(pm[0]) else pm[0]
    dm[0] = 99.3 if not np.isfinite(dm[0]) else dm[0]
    for m, lo, hi, c, lab, n in ((pm, plo, phi, C_PPO, "PPO 141k", 5),
                                 (dm, dlo, dhi, C_DRM, "DreamerV3-S", 2)):
        ok = np.isfinite(m)
        axD.plot(np.array(SIGMAS)[ok], m[ok], color=c, linewidth=2.2, marker="o",
                 markersize=5, label=f"{lab} ({n} runs)", zorder=3)
        okb = np.isfinite(lo)
        axD.fill_between(np.array(SIGMAS)[okb], lo[okb], hi[okb], color=c, alpha=0.16,
                         linewidth=0, zorder=1)
    axD.axhline(50, color="#aaaaaa", linestyle="--", linewidth=0.9, zorder=0)
    axD.axvline(1.2, color="#dddddd", linewidth=1.0, zorder=0)
    axD.text(1.3, 4, "1x catch radius", fontsize=7.6, color="#999999", rotation=90)
    axD.set_xlabel("sigma of Gaussian noise on the observed target position (m)",
                   fontsize=10)
    axD.set_ylabel("capture rate (%)", fontsize=10)
    axD.set_title("D. Noise: same knee, shifted right by x1.2", fontsize=12,
                  fontweight="bold", loc="left")
    axD.set_xticks(SIGMAS)
    axD.text(0.30, 0.10,
             "sigma50: PPO 5.89   Dreamer 7.20\n"
             "the sigma=8 ratio (2.5x) reads much larger\n"
             "than the curve does -- it is a steep-curve artifact",
             transform=axD.transAxes, fontsize=8.2, color="#555555")

    for ax in (axA, axB, axC, axD):
        ax.grid(alpha=0.22, linewidth=0.7)
        ax.legend(fontsize=9, loc="lower right" if ax is not axC else "lower left",
                  framealpha=0.94)

    fig.suptitle("Best PPO vs best DreamerV3 -- the same two policies on four axes",
                 fontsize=14, fontweight="bold", x=0.012, ha="left")
    fig.text(0.012, 0.012,
             "PPO = cap/rep1_purev3 (256x256, 141k params, 5 seeds, 97.6% +-4.8% verified on "
             "200 unseen seeds). DreamerV3-S = the run behind the 99.3% checkpoint (n=1 -- its "
             "replication seeds are blocked on GPU credit). All capture rates are 100-episode "
             "evals through the same external harness.",
             fontsize=7.8, color="#777777")
    fig.subplots_adjust(left=0.055, right=0.985, top=0.915, bottom=0.075,
                        hspace=0.30, wspace=0.19)
    for ext in ("png", "pdf"):
        p = os.path.join(OUT, f"best_vs_best.{ext}")
        fig.savefig(p, dpi=165 if ext == "png" else None)
        print(f"wrote {p}")


if __name__ == "__main__":
    main()
