#!/usr/bin/env python3
"""Every figure for the realistic-noise campaign, from the cell artifacts.

No number in these plots is typed by hand: each panel reads
results/ppo_vs_dreamer/realnoise/*/eval.csv through realnoise_summary.py's
grouping, so a figure cannot drift from the table it illustrates.

    scripts/analysis/realnoise_figures.py --out results/ppo_vs_dreamer/realnoise/_figs

Panels:
  fig1  WHY the old noise model was wrong: sigma(R) for every model, against the
        1.2 m catch radius and the ~38 m mean spawn. One picture explains the
        whole campaign -- a constant sigma=8 m corrupts the observation by 6.7
        catch radii at the moment of the catch, where a physical sensor is
        accurate to centimetres.
  fig2  Dose-response in the PHYSICAL coefficient sigma_d/(f*B): a wide-baseline
        rig, a D435-class rig, and 8x worse. Raw vs Kalman-filtered.
  fig3  Model family x arm, raw vs filtered: the summary table as a chart.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from realnoise_summary import read_cells  # noqa: E402
from noise_models import MODELS  # noqa: E402

ARM_STYLE = {
    "dreamer": ("#c0392b", "o", "DreamerV3-S (n=1)"),
    "ppo": ("#2980b9", "s", "PPO-MLP 141k"),
    "lstm": ("#8e44ad", "^", "PPO + LSTM"),
    "scripted": ("#7f8c8d", "D", "scripted pursuit"),
}
# The physical knob the dose-response sweeps: the quadratic depth coefficient
# sigma_disparity / (f * B), in 1/m. vision_good = B 0.30 m, vision = D435-class.
VISION_LADDER = [("vision_good", 0.0005), ("vision", 0.004), ("vision_x8", 0.032)]
CATCH_RADIUS = 1.2
MEAN_SPAWN = 38.0


def fig1(out: Path) -> None:
    r = np.linspace(0.5, 60, 400)
    fig, ax = plt.subplots(figsize=(7.5, 4.6))
    for name, color, ls in [("vision_good", "#27ae60", "-"), ("vision", "#2980b9", "-"),
                            ("vision_x8", "#c0392b", "-"), ("radar", "#f39c12", "--"),
                            ("iso", "#16a085", ":"), ("const8", "#000000", "-.")]:
        m = MODELS[name]
        ax.plot(r, [m.sigma(x)[0] for x in r], ls, color=color, lw=2,
                label=f"{name} (along-range)")
    ax.axhline(CATCH_RADIUS, color="k", lw=1, alpha=0.4)
    ax.text(0.6, CATCH_RADIUS * 1.1, "catch radius 1.2 m", fontsize=8, alpha=0.7)
    ax.axvline(MEAN_SPAWN, color="k", lw=1, alpha=0.3)
    ax.text(MEAN_SPAWN * 1.02, 0.02, "mean spawn 38 m", fontsize=8, rotation=90, alpha=0.7)
    ax.set_yscale("log")
    ax.set_xlabel("true range to target R  [m]")
    ax.set_ylabel(r"measurement $\sigma$ along the line of sight  [m]")
    ax.set_title("Why constant-$\\sigma$ noise measures the wrong regime\n"
                 "a physical sensor is accurate exactly where the catch is decided")
    ax.legend(fontsize=8, ncol=2)
    ax.grid(alpha=0.25, which="both")
    fig.tight_layout()
    fig.savefig(out / "fig1_sigma_vs_range.png", dpi=160)
    plt.close(fig)


def _grouped(cells: list[dict]) -> dict:
    g: dict[tuple, list[float]] = {}
    for c in cells:
        key = (c["arm"], c["model"] + ("_v" if c["velocity"] else ""), c["filt"])
        g.setdefault(key, []).append(c["capture_rate"])
    return {k: (float(np.mean(v)), len(v), min(v)) for k, v in g.items()}


def fig2(cells: list[dict], out: Path) -> None:
    g = _grouped(cells)
    fig, ax = plt.subplots(figsize=(7.5, 4.8))
    xs = [c for _, c in VISION_LADDER]
    for arm, (color, marker, label) in ARM_STYLE.items():
        for filt, ls, alpha in (("raw", "-", 1.0), ("kf", "--", 0.6)):
            ys, xx = [], []
            for name, coef in VISION_LADDER:
                v = g.get((arm, name, filt))
                if v:
                    xx.append(coef)
                    ys.append(v[0] * 100)
            if ys:
                ax.plot(xx, ys, ls, color=color, marker=marker, lw=2, alpha=alpha,
                        label=f"{label} {'+ Kalman' if filt == 'kf' else ''}".strip())
        base = g.get((arm, "clean", "raw"))
        if base:
            ax.axhline(base[0] * 100, color=color, lw=0.7, alpha=0.25)
    ax.set_xscale("log")
    ax.set_xticks(xs)
    ax.set_xticklabels([f"{c:g}\n({n})" for n, c in VISION_LADDER], fontsize=8)
    ax.set_xlabel(r"stereo depth coefficient $\sigma_d/(fB)$  [1/m]   —   a knob you can buy")
    ax.set_ylabel("capture rate  [%]")
    ax.set_ylim(-3, 103)
    ax.set_title("Dose-response in the sensor, not in an abstract $\\sigma$\n"
                 "thin lines = each arm's own clean baseline")
    ax.legend(fontsize=7, ncol=2, loc="lower left")
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(out / "fig2_dose_response.png", dpi=160)
    plt.close(fig)


def fig3(cells: list[dict], out: Path) -> None:
    g = _grouped(cells)
    models = [m for m in ["clean", "vision", "vision_good", "vision_x8", "radar", "iso",
                          "const8", "vision_v"] if any(k[1] == m for k in g)]
    arms = [a for a in ARM_STYLE if any(k[0] == a for k in g)]
    fig, ax = plt.subplots(figsize=(10, 4.8))
    width = 0.8 / (len(arms) * 2)
    for i, arm in enumerate(arms):
        for j, filt in enumerate(("raw", "kf")):
            vals = [g.get((arm, m, filt), (np.nan, 0, 0))[0] * 100 for m in models]
            pos = np.arange(len(models)) + (i * 2 + j) * width - 0.4 + width / 2
            ax.bar(pos, vals, width, color=ARM_STYLE[arm][0],
                   alpha=1.0 if filt == "raw" else 0.45,
                   hatch="" if filt == "raw" else "//",
                   label=f"{ARM_STYLE[arm][2]}{'' if filt == 'raw' else ' + KF'}")
    ax.set_xticks(np.arange(len(models)))
    ax.set_xticklabels(models, fontsize=9)
    ax.set_ylabel("capture rate [%]")
    ax.set_title("Capture by noise model, arm and filter (hatched = Kalman-filtered)")
    ax.legend(fontsize=7, ncol=4, loc="lower left")
    ax.grid(alpha=0.25, axis="y")
    fig.tight_layout()
    fig.savefig(out / "fig3_models_by_arm.png", dpi=160)
    plt.close(fig)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="results/ppo_vs_dreamer/realnoise")
    ap.add_argument("--episodes", type=int, default=100)
    ap.add_argument("--out", default="results/ppo_vs_dreamer/realnoise/_figs")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    cells = read_cells(Path(args.root), args.episodes)
    fig1(out)
    if cells:
        fig2(cells, out)
        fig3(cells, out)
    print(f"{len(cells)} cells -> {out}")
    for p in sorted(out.glob('*.png')):
        print(" ", p)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
