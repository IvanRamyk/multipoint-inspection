#!/usr/bin/env python3
"""The two figures the PPO-vs-DreamerV3 comparison actually needs, built only
from artifacts already on disk under `results/ppo_vs_dreamer/`.

Why these two and not more: the campaign has four claims (see
`docs/reports/ROADMAP.md` §1) and exactly two of them are *curves* rather than
single numbers. Everything else (deployment footprint, wall-clock) is a table
of two numbers and a plot would add nothing.

  Figure 1 — "reward specification", the one axis the world model wins.
      capture rate vs env steps for three arms on the *same* env:
        * DreamerV3-S on the unmodified reward
        * PPO on the unmodified reward        (purereward, 3 seeds, 2M steps)
        * PPO + 2 hand-written shaping terms  (purev3, 4 seeds, 1.5M steps)
      The shaded band is the per-step min..max across seeds, the line is the
      cross-seed mean — never a single seed, per the campaign precommitment
      ("mean over seeds, never the single best run").

  Figure 2 — "observation robustness", the claim that turned out to be a null.
      Panel A: dose-response, capture vs σ on the observed target position, for
      four arms including the zero-machinery controls (scripted pursuit, and
      scripted pursuit + a 1-scalar EMA). The EMA line above both learned
      methods is the whole point of the panel.
      Panel B: the α-ladder at σ=8 plotted against the closed-form attenuation
      of a first-order EMA, `σ_eff = σ·√(α/(2−α))`, mapped through the
      *unfiltered* law's own dose-response. Agreement between the measured
      points and that prediction is what makes E12c self-validating rather
      than just another number.

Usage:
    ./venv/bin/python scripts/analysis/meeting_figures.py
    ./venv/bin/python scripts/analysis/meeting_figures.py --out-dir results/figures

Outputs PNG (300 dpi) + PDF for each figure. Missing inputs are reported and
the corresponding arm is dropped — the script never invents a point.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
ROOT = PROJECT_ROOT / "results" / "ppo_vs_dreamer"

# ---------------------------------------------------------------------------
# Arm definitions. Each entry names a directory glob; nothing is hardcoded as
# a number except the two clean-baseline cells noted in FIG2_CLEAN below.
# ---------------------------------------------------------------------------

FIG1_ARMS = [
    (
        "DreamerV3-S — unmodified reward",
        "runs/dreamer_v3/*",
        "#1f77b4",
        "-",
    ),
    (
        "PPO — unmodified reward",
        "cap/purereward/ppo/*",
        "#d62728",
        "-",
    ),
    (
        "PPO + 2 hand-written shaping terms",
        "cap/rep1_purev3/ppo/*",
        "#2ca02c",
        "--",
    ),
]

# Dose-response: label -> (dir prefix in robust2/, colour, marker, linestyle).
# `seed_glob` arms pool several per-seed checkpoint directories into one mean.
FIG2_DOSE = [
    ("scripted pursuit (no filter)", ["scripted"], "#7f7f7f", "o", ":"),
    ("scripted pursuit + EMA(α=0.1)", ["scripted-ema0.1"], "#111111", "s", "-"),
    ("PPO (5 verified seeds)", ["ppo", "ppo-s4", "ppo-lrd-s2", "ppo-lrd-s4", "ppo-match-s2"], "#2ca02c", "^", "-"),
    ("DreamerV3-S (2 checkpoints)", ["drm", "drm-316k"], "#1f77b4", "D", "-"),
    # E12d's memory controls. They belong on this axis and not in a figure of
    # their own: the whole point is that they sit ABOVE DreamerV3, which is
    # only legible against the same four reference curves. PPO+LSTM is
    # Dreamer's memory without Dreamer's world model, so if it tracks or beats
    # the blue line then claim 4 is a result about recurrence, not about
    # model-based RL. Dashed because their σ=0 capture (88% / 35%) is well
    # below the other arms' 98-100%, so their ABSOLUTE height is not
    # comparable; the fair read is each arm's RETENTION against its own clean
    # cell, which panel A's footnote prints (see `_retention` below).
    ("PPO + LSTM (2 seeds)", ["lstm-s1", "lstm-s2"], "#ff7f0e", "v", "--"),
    ("PPO + frame-stack 4 (2 seeds)", ["fs4-s1", "fs4-s2"], "#9467bd", "P", "--"),
]

SIGMAS = [0.0, 1.0, 2.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0]

# The σ=0 cells for the two *learned* arms were measured in E12's clean
# baseline (`robust/{ppo,dreamer}_clean`), before robust2's seed base was
# fixed at 777000. They are read from disk, not typed in, but they come from a
# different seed set than the σ>0 cells — hence the footnote on the figure.
FIG2_CLEAN = {"PPO (5 verified seeds)": "robust/ppo_clean", "DreamerV3-S (2 checkpoints)": "robust/dreamer_clean"}

# α-ladder at σ=8 (E12c). Directory per α; α=1.0 is the unfiltered law.
FIG2_ALPHA = [(0.1, "scripted-ema0.1_tp8.0"), (0.2, "scripted-ema0.2_tp8.0"), (0.3, "scripted-ema0.3_tp8.0"), (0.5, "scripted-ema0.5_tp8.0"), (1.0, "scripted_tp8.0")]

MISSING: list[str] = []


# ---------------------------------------------------------------------------
# IO helpers
# ---------------------------------------------------------------------------


def _read_eval_csv(path: Path) -> list[dict]:
    if not path.is_file():
        MISSING.append(str(path.relative_to(PROJECT_ROOT)))
        return []
    with path.open() as fh:
        return list(csv.DictReader(fh))


def _curve(run_dir: Path) -> tuple[np.ndarray, np.ndarray]:
    """(env_steps, capture_rate) for one run's in-loop eval trace."""
    rows = _read_eval_csv(run_dir / "metrics" / "eval.csv")
    pts = []
    for r in rows:
        try:
            s, c = float(r["env_steps"]), float(r["capture_rate"])
        except (KeyError, TypeError, ValueError):
            continue
        if s < 0 or not np.isfinite(c):  # -1 marks a standalone eval, not a trace point
            continue
        pts.append((s, c))
    pts.sort()
    if not pts:
        return np.array([]), np.array([])
    # A checkpoint can be evaluated more than once at the same step; average.
    steps, caps = zip(*pts)
    uniq = sorted(set(steps))
    merged = [float(np.mean([c for s, c in pts if s == u])) for u in uniq]
    return np.asarray(uniq, dtype=float), np.asarray(merged, dtype=float)


def _cell_metric(cell_dir: Path, field: str = "capture_rate") -> float:
    """One field from a standalone single-row eval.csv (scripts/eval.py)."""
    rows = _read_eval_csv(cell_dir / "eval.csv")
    if not rows:
        return float("nan")
    try:
        return float(rows[-1][field])
    except (KeyError, TypeError, ValueError):
        return float("nan")


def _cell_capture(cell_dir: Path) -> float:
    return _cell_metric(cell_dir, "capture_rate")


# ---------------------------------------------------------------------------
# Figure 1 — sample efficiency / reward specification
# ---------------------------------------------------------------------------


def _num_params(run_dir: Path) -> int | None:
    """Trainable parameter count as the trainer itself recorded it."""
    import json

    try:
        return int(json.loads((run_dir / "run_info.json").read_text())["num_params"])
    except Exception:
        return None


def _plot_arm(ax, label: str, pattern: str, colour: str, ls: str, grid: np.ndarray, min_pts: int = 3, show_params: bool = False) -> None:
    """Cross-seed mean curve + min..max band for one arm, onto `grid`."""
    run_dirs = sorted(p for p in ROOT.glob(pattern) if p.is_dir())
    curves, params = [], set()
    for d in run_dirs:
        xs, ys = _curve(d)
        if xs.size >= min_pts:
            curves.append((xs, ys))
            if (n := _num_params(d)) is not None:
                params.add(n)
    if not curves:
        MISSING.append(f"arm '{label}' ({pattern}) — no usable runs")
        return
    # Step-hold interpolation onto the shared grid: a seed contributes only
    # inside the budget it actually ran, so a short seed cannot drag the
    # mean down at steps it never reached.
    stack = np.full((len(curves), grid.size), np.nan)
    for i, (xs, ys) in enumerate(curves):
        inside = (grid >= xs[0]) & (grid <= xs[-1])
        stack[i, inside] = np.interp(grid[inside], xs, ys)
    with np.errstate(invalid="ignore"):
        mean = np.nanmean(stack, axis=0)
        lo, hi = np.nanmin(stack, axis=0), np.nanmax(stack, axis=0)
    ok = np.isfinite(mean)
    tag = f"{label}  (n={len(curves)})"
    if show_params and len(params) == 1:
        tag = f"{label} — {next(iter(params)) / 1e6:.2f}M params  (n={len(curves)})"
    ax.plot(grid[ok], 100 * mean[ok], ls, color=colour, lw=2.0, label=tag)
    ax.fill_between(grid[ok], 100 * lo[ok], 100 * hi[ok], color=colour, alpha=0.15, lw=0)


def figure1(out_dir: Path) -> None:
    fig, ax = plt.subplots(figsize=(7.4, 4.4))
    grid = np.logspace(np.log10(2e4), np.log10(2.05e6), 400)

    for label, pattern, colour, ls in FIG1_ARMS:
        _plot_arm(ax, label, pattern, colour, ls, grid)

    ax.set_xscale("log")
    ax.set_xlabel("environment steps (env.step() calls × envs × action repeat)")
    ax.set_ylabel("capture rate  (%, 100-episode held-out set)")
    ax.set_ylim(-3, 104)
    ax.set_xlim(2e4, 2.1e6)
    ax.grid(alpha=0.25, which="both", lw=0.5)
    ax.axhline(99.3, color="#1f77b4", lw=0.8, ls=":", alpha=0.7)
    ax.annotate(
        "DreamerV3 99.3% @ 330k steps",
        xy=(3.3e5, 99.3),
        xytext=(4.2e5, 78),
        fontsize=8,
        color="#1f77b4",
        arrowprops=dict(arrowstyle="->", color="#1f77b4", lw=0.8),
    )
    ax.set_title("Same env, same reward, same eval protocol:\nthe gap is reward specification, not control", fontsize=11)
    ax.legend(loc="center left", fontsize=8.5, framealpha=0.95)
    fig.text(
        0.01,
        0.015,
        "Shaded band = min..max across seeds; line = cross-seed mean. The two shaping terms are a closing-speed\n"
        "bonus and a proximity potential, both hand-written; removing them is the only change between the red\n"
        "and green arms. PPO's red arm was given 6× DreamerV3's step budget.",
        fontsize=6.6,
        va="bottom",
        color="#444444",
    )
    fig.tight_layout(rect=(0, 0.085, 1, 1))
    for ext in ("png", "pdf"):
        fig.savefig(out_dir / f"fig1_reward_specification.{ext}", dpi=300)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Figure 2 — observation robustness (the null)
# ---------------------------------------------------------------------------


def _dose_row(prefixes: list[str], label: str, field: str) -> list[float]:
    """One arm's value of `field` at every σ, averaged over its runs."""
    ys = []
    for sigma in SIGMAS:
        if sigma == 0.0 and label in FIG2_CLEAN:
            ys.append(_cell_metric(ROOT / FIG2_CLEAN[label], field))
            continue
        vals = [
            v
            for p in prefixes
            if np.isfinite(v := _cell_metric(ROOT / "robust2" / f"{p}_tp{sigma}", field))
        ]
        ys.append(float(np.mean(vals)) if vals else float("nan"))
    return ys


def _dose_spread(prefixes: list[str], field: str) -> tuple[list[float], list[float]]:
    """Per-σ min and max of `field` across an arm's runs.

    The crossover claim lives or dies on whether the two arms' *ranges*
    overlap, not on whether their means differ, so the band is the figure's
    actual evidence. σ=0 is left NaN: its cells come from a different seed
    set (E12's clean baseline) and banding them together would imply a
    comparability that is not there.
    """
    lo, hi = [], []
    for sigma in SIGMAS:
        vals = [
            v
            for p in prefixes
            if np.isfinite(v := _cell_metric(ROOT / "robust2" / f"{p}_tp{sigma}", field))
        ]
        lo.append(min(vals) if len(vals) > 1 else float("nan"))
        hi.append(max(vals) if len(vals) > 1 else float("nan"))
    return lo, hi


def _sigma_at(ys: list[float], level: float = 0.5) -> float:
    """σ at which an arm's capture rate first crosses `level`, by linear
    interpolation between the two bracketing measured cells.

    This is the honest summary statistic for this figure. Reporting a capture
    *ratio* at one σ (40% vs 16%) overstates the effect whenever the curve is
    steep there -- and it is: PPO falls 93%→16% between σ=4 and σ=8. The
    horizontal shift between two curves is invariant to that steepness.
    """
    pts = [(s, y) for s, y in zip(SIGMAS, ys) if s > 0 and np.isfinite(y)]
    for (s0, y0), (s1, y1) in zip(pts, pts[1:]):
        if y0 >= level > y1:
            return s0 + (s1 - s0) * (y0 - level) / (y0 - y1)
    return float("nan")


def _retention(ys: list[float], sigma: float = 8.0) -> float:
    """An arm's capture at `sigma` as a fraction of its OWN clean capture.

    The only fair cross-arm comparison once E12d's memory arms are on the
    axis. PPO+LSTM captures 88% clean and PPO+frame-stack 35%, against
    97-100% for every other arm, so their absolute height at σ=8 understates
    their noise tolerance while their *ratio* states it exactly. It is also
    the comparison launch_memory.sh precommitted to ("judge on each arm's drop
    against its OWN σ=0 cell, never on absolutes").

    Values above 100% are not a bug: an arm whose residual clean failures are
    near-miss orbits just outside the catch radius can be helped by dither.
    """
    clean = ys[SIGMAS.index(0.0)]
    at = ys[SIGMAS.index(sigma)] if sigma in SIGMAS else float("nan")
    if not np.isfinite(clean) or not np.isfinite(at) or clean <= 0:
        return float("nan")
    return at / clean


def figure2(out_dir: Path) -> None:
    fig, (axa, axb, axc) = plt.subplots(1, 3, figsize=(17.0, 4.6))

    # ---- Panel A: dose-response -------------------------------------------
    dose: dict[str, dict[float, float]] = {}
    s50: dict[str, float] = {}
    for label, prefixes, colour, marker, ls in FIG2_DOSE:
        ys = _dose_row(prefixes, label, "capture_rate")
        arr = np.asarray(ys)
        dose[label] = {s: v for s, v in zip(SIGMAS, ys)}
        s50[label] = _sigma_at(ys)
        ok = np.isfinite(arr)
        axa.plot(
            np.asarray(SIGMAS)[ok],
            100 * arr[ok],
            ls,
            marker=marker,
            color=colour,
            lw=2.0,
            ms=5,
            label=label,
        )
        # min..max across this arm's runs. Where these bands separate is the
        # whole content of the crossover claim.
        lo, hi = _dose_spread(prefixes, "capture_rate")
        bok = np.isfinite(np.asarray(lo)) & np.isfinite(np.asarray(hi))
        if bok.any():
            axa.fill_between(
                np.asarray(SIGMAS)[bok],
                100 * np.asarray(lo)[bok],
                100 * np.asarray(hi)[bok],
                color=colour,
                alpha=0.16,
                lw=0,
            )

    axa.axhline(50, color="#bbbbbb", lw=0.8, ls=":")
    for label, _p, colour, _m, _ls in FIG2_DOSE:
        if np.isfinite(s50.get(label, float("nan"))):
            axa.plot([s50[label]], [50], marker="|", ms=11, mew=2.0, color=colour)

    axa.axvline(1.2, color="#bbbbbb", lw=0.9, ls="--")
    axa.annotate("σ = catch radius (1.2 m)", xy=(1.35, 8), fontsize=7.5, color="#888888", rotation=90)
    axa.set_xlabel("σ of Gaussian noise on observed target position  (m)")
    axa.set_ylabel("capture rate  (%, 100 episodes/cell)")
    axa.set_ylim(-3, 104)
    axa.set_xlim(-0.3, 10.5)
    axa.set_xticks([s for s in SIGMAS if s != 7.0])
    axa.grid(alpha=0.25, lw=0.5)
    # Lower-left is the only region no arm passes through: the unfiltered law
    # is still at 10% when σ reaches 4, so a legend bounded by x<4 is clear.
    axa.legend(loc="lower left", fontsize=7.0, framealpha=0.95)
    # The old title ("a 1-scalar filter beats both learned policies") was true
    # of the four arms this panel had before E12d. PPO+LSTM now beats the
    # filter at σ=10 (84.5% vs 79%), so the claim the panel actually supports
    # is about what KIND of policy tolerates noise, not about which one wins.
    axa.set_title("A. Noise tolerance tracks memory, not model-based RL", fontsize=10.5)

    # ---- Panel B: the α-ladder against the EMA attenuation law ------------
    unfiltered = dose.get("scripted pursuit (no filter)", {})
    alphas, measured, predicted, sigma_eff = [], [], [], []
    for alpha, cell in FIG2_ALPHA:
        cap = _cell_capture(ROOT / "robust2" / cell)
        if not np.isfinite(cap):
            continue
        s_eff = 8.0 * np.sqrt(alpha / (2.0 - alpha))
        alphas.append(alpha)
        measured.append(cap)
        sigma_eff.append(s_eff)
        # Where does the *unfiltered* law score at that effective σ? Linear
        # interpolation over its own measured dose-response.
        xs = np.asarray([s for s, v in sorted(unfiltered.items()) if np.isfinite(v)])
        vs = np.asarray([v for s, v in sorted(unfiltered.items()) if np.isfinite(v)])
        predicted.append(float(np.interp(s_eff, xs, vs)) if xs.size >= 2 else float("nan"))

    if alphas:
        idx = np.arange(len(alphas))
        axb.bar(idx - 0.19, 100 * np.asarray(measured), width=0.38, color="#111111", label="measured capture @ σ=8 m")
        axb.bar(
            idx + 0.19,
            100 * np.asarray(predicted),
            width=0.38,
            color="#bbbbbb",
            label=r"predicted from $\sigma_{\rm eff}=\sigma\sqrt{\alpha/(2-\alpha)}$",
        )
        axb.set_xticks(idx)
        axb.set_xticklabels([f"α={a:g}\nσ_eff={se:.1f} m" for a, se in zip(alphas, sigma_eff)], fontsize=8)
        for i, (m, p) in enumerate(zip(measured, predicted)):
            axb.text(i - 0.19, 100 * m + 1.5, f"{100*m:.0f}", ha="center", fontsize=7.5)
            if np.isfinite(p):
                axb.text(i + 0.19, 100 * p + 1.5, f"{100*p:.0f}", ha="center", fontsize=7.5, color="#666666")
        axb.set_ylabel("capture rate  (%)")
        axb.set_ylim(0, 108)
        axb.grid(alpha=0.25, axis="y", lw=0.5)
        axb.legend(loc="upper right", fontsize=8)
    axb.set_title("B. The filter's gain is exactly white-noise attenuation", fontsize=10.5)

    # ---- Panel C: where the noise ends up — the control signal ------------
    # The capture numbers say DreamerV3 degrades more gracefully at σ=8 but do
    # not say why. `mean_action_change` does: it is the mean L2 step-to-step
    # change of the deterministic action, i.e. how much observation noise is
    # being passed through to the actuators. A policy that filters internally
    # should be INVARIANT to σ; a memoryless function of the observation should
    # be proportional to it. That is exactly what separates the two arms, and
    # every individual seed/checkpoint falls on its own side of the gap.
    effort: dict[str, np.ndarray] = {}
    for label, prefixes, colour, marker, ls in FIG2_DOSE:
        ys = np.asarray(_dose_row(prefixes, label, "mean_action_change_mean"))
        effort[label] = ys
        ok = np.isfinite(ys)
        if not ok.any():
            continue
        axc.plot(np.asarray(SIGMAS)[ok], ys[ok], ls, marker=marker, color=colour, lw=2.0, ms=5, label=label)
    axc.set_xlabel("σ of Gaussian noise on observed target position  (m)")
    axc.set_ylabel("mean |Δaction| between consecutive steps")
    axc.set_xlim(-0.3, 10.5)
    # Headroom above the top curve so the ×N annotations are not clipped.
    axc.set_ylim(0.0, 2.45)
    axc.set_xticks([s for s in SIGMAS if s != 7.0])
    axc.grid(alpha=0.25, lw=0.5)
    axc.legend(loc="upper left", fontsize=7.0, framealpha=0.95)
    # Also demoted by E12d. DreamerV3's effort really is flat across the sweep
    # and PPO-MLP's really does inflate ×17 — but flatness turned out not to
    # be what buys capture: PPO+LSTM's effort inflates ×11 (0.06 → 0.70) and
    # it is the most noise-tolerant learned arm. What separates the arms is
    # the ABSOLUTE level of effort under noise, not its slope.
    axc.set_title("C. What survives noise is low control effort, not flat effort", fontsize=10.5)

    def _span(label: str) -> str:
        """×N growth of an arm's control effort over the measured σ range."""
        ys = effort.get(label)
        if ys is None:
            return "?"
        fin = [(s, y) for s, y in zip(SIGMAS, ys) if np.isfinite(y)]
        if len(fin) < 2:
            return "?"
        (s0, y0), (s1, y1) = fin[0], fin[-1]
        return f"{y0:.2f} (σ={s0:g}) → {y1:.2f} (σ={s1:g}) = ×{y1 / y0:.1f}"

    for label, colour, xy, xytext in (
        ("DreamerV3-S (2 checkpoints)", "#1f77b4", (8.0, 0.99), (3.0, 0.30)),
        ("PPO (5 verified seeds)", "#2ca02c", (8.0, 1.68), (3.0, 2.12)),
    ):
        if label not in effort:
            continue
        axc.annotate(
            f"{label.split(' (')[0]}: {_span(label)}",
            xy=xy,
            xytext=xytext,
            fontsize=7.2,
            color=colour,
            arrowprops=dict(arrowstyle="->", color=colour, lw=0.8),
        )

    s50_txt = "  ".join(
        f"{lab.split(' (')[0]} {s50[lab]:.1f} m" for lab, *_ in FIG2_DOSE if np.isfinite(s50.get(lab, float("nan")))
    )
    ret_txt = "  ".join(
        f"{lab.split(' (')[0]} {100 * r:.0f}%"
        for lab, *_ in FIG2_DOSE
        if np.isfinite(r := _retention([dose[lab][s] for s in SIGMAS]))
    )
    fig.text(
        0.01,
        0.015,
        "Panel A: shaded band = min..max across an arm's runs (5 PPO seeds, 2 DreamerV3 checkpoints); tick on the 50% line = σ₅₀, the noise level at which\n"
        f"that arm first falls below half. σ₅₀:  {s50_txt}.  Read the HORIZONTAL shift, not the vertical gap: the curve is steep between σ=4 and σ=8, so a\n"
        "small shift there shows up as a large capture-rate ratio. σ=0 cells for the two unshaded learned arms come from E12's clean baseline (different seed set; all σ>0 share seed base 777000).\n"
        f"Retention at σ=8, each arm against its OWN clean cell — the fair cross-arm read, since the memory arms start lower:  {ret_txt}.\n"
        "Panel B: α is the EMA coefficient, α=1 is no filtering. Predicted bars read the unfiltered law's own dose-response at σ_eff — no fitted parameter.\n"
        "Panel C: at σ≥4 every PPO-MLP seed sits above every DreamerV3 checkpoint and DreamerV3's effort is flat across the sweep — but flatness is NOT what buys capture: PPO+LSTM's\n"
        "effort inflates ×11 and it is the most noise-tolerant learned arm. Effort is a signature of filtering, not a predictor of it (the scripted law sits at 0.83 and captures 0%).\n"
        "Caveat on record: α was chosen knowing σ, and neither learned policy was trained under noise, so this prices headroom, not a deployed system.",
        fontsize=6.4,
        va="bottom",
        color="#444444",
    )
    fig.tight_layout(rect=(0, 0.155, 1, 1))
    for ext in ("png", "pdf"):
        fig.savefig(out_dir / f"fig2_observation_robustness.{ext}", dpi=300)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Figure 3 — equal parameter count
# ---------------------------------------------------------------------------

# (label, dir glob, colour, linestyle, min eval points, append measured params)
# DreamerV3's own run_info.json predates the parameter audit, so its count is
# written into the label from E9b's direct measurement (9,703,xxx trainable,
# of which 4,479,494 are on the acting path) rather than read off disk. Every
# PPO count IS read off disk, from the trainer's own run_info.json.
FIG3_ARMS = [
    ("DreamerV3-S, unmodified reward — 9.70M params (4.48M acting)", "runs/dreamer_v3/*", "#1f77b4", "-", 3, False),
    ("PPO + shaping", "cap/match_tot/ppo/*", "#ff7f0e", "-", 3, True),
    ("PPO + shaping", "cap/match_pol/ppo/*", "#9467bd", "-", 3, True),
    ("PPO + shaping", "cap/rep1_purev3/ppo/*", "#2ca02c", "--", 3, True),
    ("PPO, unmodified reward [RUNNING]", "cap/purereward_big/ppo/*", "#d62728", ":", 2, True),
]


def figure3(out_dir: Path) -> None:
    fig, ax = plt.subplots(figsize=(7.8, 4.6))
    grid = np.logspace(np.log10(2e4), np.log10(2.05e6), 400)

    for label, pattern, colour, ls, min_pts, show_params in FIG3_ARMS:
        _plot_arm(ax, label, pattern, colour, ls, grid, min_pts=min_pts, show_params=show_params)

    ax.set_xscale("log")
    ax.set_xlabel("environment steps (env.step() calls × envs × action repeat)")
    ax.set_ylabel("capture rate  (%, 100-episode held-out set)")
    ax.set_ylim(-3, 104)
    ax.set_xlim(2e4, 2.1e6)
    ax.grid(alpha=0.25, which="both", lw=0.5)
    ax.set_title(
        "Equal parameter count does not close the gap:\nPPO at DreamerV3's size is worse than PPO at 1/70th of it",
        fontsize=11,
    )
    ax.legend(loc="center left", fontsize=7.8, framealpha=0.95)
    fig.text(
        0.01,
        0.015,
        "Parameter counts are the trainer's own `num_params` (PPO) and E9b's direct audit (DreamerV3). Line = cross-seed mean,\n"
        "band = min..max. READ THE REWARD COLUMN: only the blue and red arms run on the unmodified reward — every arm marked\n"
        "'+ shaping' is handed two hand-written terms DreamerV3 never receives. So the orange/purple/green curves are an upper\n"
        "bound on PPO at that size, not a like-for-like comparison against blue; red is the like-for-like one and is still training.",
        fontsize=6.6,
        va="bottom",
        color="#444444",
    )
    fig.tight_layout(rect=(0, 0.115, 1, 1))
    for ext in ("png", "pdf"):
        fig.savefig(out_dir / f"fig3_equal_parameter_count.{ext}", dpi=300)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out-dir", default="results/figures")
    args = ap.parse_args()

    out_dir = (PROJECT_ROOT / args.out_dir) if not Path(args.out_dir).is_absolute() else Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    figure1(out_dir)
    figure2(out_dir)
    figure3(out_dir)

    print(f"wrote figures to {out_dir}")
    for p in sorted(out_dir.glob("fig*")):
        print(f"  {p.relative_to(PROJECT_ROOT)}  ({p.stat().st_size // 1024} KB)")
    if MISSING:
        print("\nmissing / skipped inputs (arms dropped, nothing invented):")
        for m in dict.fromkeys(MISSING):
            print(f"  - {m}")


if __name__ == "__main__":
    main()
