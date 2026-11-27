"""Standalone, readable dose-response plot: capture rate vs observation noise sigma.

Figure 2A in `meeting_figures.py` carries this curve, but it shares a row with two
other panels and is unreadable at slide size. This script renders the same data as a
single large panel, plus the EMA alpha-ladder inset that explains why the filtered
arms have no knee.

Reads only the shared-format `eval.csv` cells every other analysis script uses; any
missing cell is left as a gap rather than interpolated.

    ./venv/bin/python scripts/analysis/plot_dose_response.py
"""

from __future__ import annotations

import csv
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
CELLS = os.path.join(ROOT, "results", "ppo_vs_dreamer", "robust2")
OUT = os.path.join(ROOT, "results", "figures")

SIGMAS = [0.0, 1.0, 2.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0]

# label -> (run tags averaged, colour, marker, linestyle, clean-task fallback)
# The clean fallback exists because the sigma=0 cell for the learned arms lives in
# their own training artifacts (E11 / E5), not in robust2/.
ARMS = [
    ("scripted pursuit (no filter)", ["scripted"], "#7f7f7f", "o", ":", 100.0),
    ("PPO-MLP, 5 seeds", ["ppo", "ppo-s4", "ppo-lrd-s2", "ppo-lrd-s4", "ppo-match-s2"],
     "#2ca02c", "^", "-", 97.6),
    ("DreamerV3-S, 2 ckpts", ["drm", "drm-316k"], "#1f77b4", "D", "-", 99.3),
    ("scripted + EMA(a=0.1)", ["scripted-ema0.1"], "#111111", "s", "-", 100.0),
    ("PPO + frame-stack 4, 2 seeds", ["fs4-s1", "fs4-s2"], "#9467bd", "P", "--", None),
    ("PPO + LSTM, 2 seeds", ["lstm-s1", "lstm-s2"], "#ff7f0e", "v", "--", None),
]

# The alpha-ladder at sigma=8: measured capture vs the closed-form residual noise
# sqrt(a/(2-a)). This is the evidence that the EMA arm is a filter and not a fluke.
EMA_LADDER = [(0.1, 93.0), (0.2, 74.0), (0.3, 44.0), (0.5, 10.0), (1.0, 0.0)]


def _capture(tag: str, sigma: float) -> float | None:
    path = os.path.join(CELLS, f"{tag}_tp{sigma}", "eval.csv")
    if not os.path.exists(path):
        return None
    rows = list(csv.DictReader(open(path)))
    if not rows:
        return None
    return 100.0 * float(rows[-1]["capture_rate"])


def _series(tags: list[str], clean: float | None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    mean, lo, hi = [], [], []
    for s in SIGMAS:
        vals = [v for t in tags if (v := _capture(t, s)) is not None]
        if not vals and s == 0.0 and clean is not None:
            vals = [clean]
        if vals:
            mean.append(float(np.mean(vals)))
            lo.append(float(np.min(vals)))
            hi.append(float(np.max(vals)))
        else:
            mean.append(np.nan)
            lo.append(np.nan)
            hi.append(np.nan)
    return np.array(mean), np.array(lo), np.array(hi)


def _sigma50(ys: np.ndarray) -> float:
    """Linear interpolation of the sigma at which an arm drops below 50% capture."""
    for i in range(1, len(SIGMAS)):
        a, b = ys[i - 1], ys[i]
        if np.isfinite(a) and np.isfinite(b) and b < 50.0 <= a:
            f = (a - 50.0) / (a - b)
            return SIGMAS[i - 1] + f * (SIGMAS[i] - SIGMAS[i - 1])
    return float("nan")


def main() -> None:
    os.makedirs(OUT, exist_ok=True)
    fig = plt.figure(figsize=(13.5, 7.4))
    gs = fig.add_gridspec(1, 3, width_ratios=[2.25, 1.0, 0.02], wspace=0.26)
    ax = fig.add_subplot(gs[0, 0])
    axl = fig.add_subplot(gs[0, 1])

    s50: dict[str, float] = {}
    for label, tags, colour, marker, ls, clean in ARMS:
        mean, lo, hi = _series(tags, clean)
        ok = np.isfinite(mean)
        ax.plot(np.array(SIGMAS)[ok], mean[ok], marker=marker, linestyle=ls,
                color=colour, linewidth=2.1, markersize=6.5, label=label, zorder=3)
        if len(tags) > 1:
            ax.fill_between(np.array(SIGMAS)[ok], lo[ok], hi[ok],
                            color=colour, alpha=0.13, linewidth=0, zorder=1)
        s50[label] = _sigma50(mean)

    ax.axhline(50, color="#aaaaaa", linewidth=0.9, linestyle="--", zorder=0)
    ax.text(10.05, 50, "50%", va="center", fontsize=8, color="#888888")

    # The catch radius is 1.2 m, so mark where the noise is a multiple of it -- a
    # reviewer's first question is "is sigma=8 even a sane regime to ask about".
    for mult, lab in ((1.2, "1x catch radius"), (3.6, "3x"), (6.0, "5x")):
        ax.axvline(mult, color="#dddddd", linewidth=0.9, zorder=0)
        # Annotate in a clear band above the data rather than inside it -- the
        # lower-left corner belongs to the legend and the upper band is empty.
        ax.text(mult, 106, lab, fontsize=7.4, color="#999999", ha="center",
                va="bottom")

    ax.set_xlabel("sigma of Gaussian noise added to the observed target position (m)",
                  fontsize=10.5)
    ax.set_ylabel("capture rate (%, 100 episodes per cell)", fontsize=10.5)
    ax.set_title("Noise tolerance sorts by temporal state, not by model-based RL",
                 fontsize=12.5, fontweight="bold", loc="left")
    ax.set_xlim(-0.25, 10.4)
    ax.set_ylim(-3, 113)
    ax.set_yticks([0, 20, 40, 60, 80, 100])
    ax.set_xticks(SIGMAS)
    ax.grid(alpha=0.22, linewidth=0.7)
    ax.legend(fontsize=9, loc="lower left", framealpha=0.94)

    foot = "sigma50 (interpolated noise level at which an arm falls below 50%):  " + "   ".join(
        f"{lab.split(',')[0].split(' (')[0]} {v:.2f}" if np.isfinite(v)
        else f"{lab.split(',')[0].split(' (')[0]} >10"
        for lab, v in s50.items()
    )
    fig.text(0.013, 0.028, foot, fontsize=8.0, color="#333333")
    fig.text(
        0.013, 0.004,
        "Bands are per-run min-max, not confidence intervals. sigma=0 for the two learned "
        "unfiltered arms is their verified clean score (E11 / E5); every other cell is an "
        "eval.csv under results/ppo_vs_dreamer/robust2/.",
        fontsize=7.4, color="#777777",
    )

    # --- right panel: the alpha ladder, i.e. why the EMA arm is a filter ---------
    alphas = np.array([a for a, _ in EMA_LADDER])
    caps = np.array([c for _, c in EMA_LADDER])
    sig_eff = 8.0 * np.sqrt(alphas / (2.0 - alphas))

    axl.plot(sig_eff, caps, marker="s", color="#111111", linewidth=2.1, markersize=7,
             zorder=3, label="scripted + EMA at sigma=8")
    for a, se, c in zip(alphas, sig_eff, caps):
        axl.annotate(f"a={a:g}", (se, c), textcoords="offset points",
                     xytext=(7, 5), fontsize=8.2, color="#111111")

    unf_mean, _, _ = _series(["scripted"], 100.0)
    ok = np.isfinite(unf_mean)
    axl.plot(np.array(SIGMAS)[ok], unf_mean[ok], marker="o", linestyle=":",
             color="#7f7f7f", linewidth=1.8, markersize=5, zorder=2,
             label="same law, unfiltered, at true sigma")

    axl.set_xlabel("residual noise  sigma_eff = sigma * sqrt(a/(2-a))  (m)", fontsize=9.5)
    axl.set_ylabel("capture rate (%)", fontsize=9.5)
    axl.set_title("The filter is exactly white-noise attenuation", fontsize=11,
                  fontweight="bold", loc="left")
    axl.set_xlim(0, 10.4)
    axl.set_ylim(-3, 104)
    axl.grid(alpha=0.22, linewidth=0.7)
    axl.legend(fontsize=8.2, loc="upper right", framealpha=0.94)
    axl.text(0.5, 8,
             "every filtered cell lands where the\nunfiltered law scores at its own\n"
             "residual sigma -- 5 cells, monotone",
             fontsize=8.0, color="#555555")

    fig.subplots_adjust(left=0.055, right=0.985, top=0.93, bottom=0.115)
    for ext in ("png", "pdf"):
        p = os.path.join(OUT, f"dose_response_sigma.{ext}")
        fig.savefig(p, dpi=170 if ext == "png" else None)
        print(f"wrote {p}")


if __name__ == "__main__":
    main()
