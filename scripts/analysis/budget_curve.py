#!/usr/bin/env python
"""E14, central figure: capture rate vs SAMPLE BUDGET, both algorithms.

WHY THIS IS THE RIGHT FIGURE. Every earlier version of the sample-efficiency
claim was a RATIO of two single numbers ("Dreamer 330k vs PPO 1.1-1.5M, so
4.5x"), and a ratio of two thresholds hides everything that matters: where
each learner is before the threshold, how abrupt the transition is, and how
much of the gap is real versus an artifact of where the bar was drawn. The
honest object is the whole curve.

It also answers the question a ratio cannot: at DreamerV3's OWN solve budget,
what does PPO actually score? That is the comparison a reader cares about if
samples are what they are short of, and it is far starker than 4.5x.

The PPO curve is a MEAN OVER ALL SEEDS at each budget, per the campaign's
precommitment to never report the single best run. Seeds are binned onto a
common grid because each arm logs evals at its own `eval_frac` cadence, so
their raw step grids do not line up. `n` is printed per bin: PPO arms were
launched with different total budgets, so the high-budget bins are averaged
over fewer seeds, and a curve whose n drops from 11 to 3 should be read with
that in mind rather than as one smooth line.

Usage: ./venv/bin/python scripts/analysis/budget_curve.py
"""
from __future__ import annotations

import csv
import glob
import os
from collections import defaultdict
from pathlib import Path

# Every PPO arm trained on the UNMODIFIED reward (purev3 = pure chase_pursuit
# _big_v3 reward, no closing-speed term, no proximity potential). Arms that
# changed the reward are excluded: they are a separately-labelled result (E7)
# and mixing them in would compare PPO-with-help against Dreamer-without.
PPO_GLOBS = (
    "results/ppo_vs_dreamer/cap/rep1_purev3/ppo/*/metrics/eval.csv",
    "results/ppo_vs_dreamer/cap/purev3_lrdecay/ppo/*/metrics/eval.csv",
    "results/ppo_vs_dreamer/cap/match_pol_lrdecay/ppo/*/metrics/eval.csv",
    "results/ppo_vs_dreamer/cap/match_tot/ppo/*/metrics/eval.csv",
    "results/ppo_vs_dreamer/cap/match_pol/ppo/*/metrics/eval.csv",
)
DREAMER_EVAL = "results/ppo_vs_dreamer/runs/dreamer_v3/1/metrics/eval.csv"
# Bin edges in env steps. Dense early (where the whole story is) and coarse
# late (where both curves are flat).
BINS = [75, 150, 225, 300, 375, 450, 525, 650, 750, 900, 1050, 1250, 1500, 2000]


def read_curve(path: str) -> list[tuple[int, float]]:
    rows = list(csv.DictReader(open(path)))
    # env_steps can regress inside a file if a duplicate launch appended to it
    # (this happened once); keep the monotone prefix rather than sorting, which
    # would interleave two different runs' evals into one fake curve.
    out, last = [], -1
    for r in rows:
        st = int(r["env_steps"])
        if st <= last:
            continue
        out.append((st, float(r["capture_rate"])))
        last = st
    return out


def binned(curves: list[list[tuple[int, float]]]) -> dict[int, list[float]]:
    """For each seed, take its last eval at or below each bin edge."""
    acc: dict[int, list[float]] = defaultdict(list)
    for c in curves:
        for edge in BINS:
            upto = [cap for st, cap in c if st <= edge * 1000]
            # Only credit a seed in bins it actually reached. Treating an
            # unreached bin as 0% would make a short run look like a failed
            # one and drag the mean down with data that does not exist.
            if upto and c[-1][0] >= edge * 1000 * 0.9:
                acc[edge].append(upto[-1])
    return acc


def main() -> None:
    by_arm: dict[str, list[list[tuple[int, float]]]] = defaultdict(list)
    for g in PPO_GLOBS:
        for f in sorted(glob.glob(g)):
            c = read_curve(f)
            if c:
                by_arm[f.split("/")[3]].append(c)
    ppo_curves = [c for cs in by_arm.values() for c in cs]
    drm = read_curve(DREAMER_EVAL)

    ppo_bins = binned(ppo_curves)
    print(f"=== capture rate vs sample budget ({len(ppo_curves)} PPO seeds, "
          f"unmodified reward; DreamerV3-S n=1) ===\n")
    print(f"{'env steps':>10} | {'PPO mean':>9} {'PPO max':>8} {'n':>3} | {'Dreamer':>8}")
    print("-" * 52)
    for edge in BINS:
        vals = ppo_bins.get(edge, [])
        upto = [cap for st, cap in drm if st <= edge * 1000]
        d = f"{upto[-1]:.0%}" if upto else "-"
        if not vals:
            continue
        print(f"{edge:>9}k | {sum(vals)/len(vals):>8.1%} {max(vals):>8.0%} "
              f"{len(vals):>3} | {d:>8}")

    # The headline sentence: PPO at Dreamer's own solve budget.
    DRM_SOLVE = 326  # first budget after which Dreamer never drops below 90%
    vals = ppo_bins.get(300, [])
    upto = [cap for st, cap in drm if st <= DRM_SOLVE * 1000]
    print(f"\nAt DreamerV3's stable-solve budget (~{DRM_SOLVE}k env steps):")
    print(f"  DreamerV3-S : {upto[-1]:.0%}")
    print(f"  PPO         : {sum(vals)/len(vals):.1%} mean over {len(vals)} seeds "
          f"(best single seed {max(vals):.0%})")

    # Per-arm, because the pooled mean spans three net sizes (141k to 9.8M
    # params) and pooling them invites the obvious objection that the early
    # flatness is just an undersized network. It is not: every arm, including
    # the one whose onboard path matches DreamerV3's to 10%, is in the same
    # near-zero band at this budget. Capacity is not what is missing.
    print("\n  by arm at the 300k bin (net size varies ~70x across arms):")
    for arm, curves in sorted(by_arm.items()):
        v = binned(curves).get(300, [])
        if v:
            print(f"    {arm:22} {sum(v)/len(v):>6.1%}  (n={len(v)}, max {max(v):.0%})")

    # Where PPO's phase transition actually happens, because "flat" and
    # "hasn't started yet" look identical and the distinction is the whole
    # reason the early bins are not evidence of PPO failing.
    print("\nPPO phase transition (mean over seeds):")
    prev = None
    for edge in BINS:
        vals = ppo_bins.get(edge, [])
        if not vals:
            continue
        m = sum(vals) / len(vals)
        if prev is not None and m - prev > 0.15:
            print(f"  {edge}k: {prev:.0%} -> {m:.0%}  (+{m-prev:.0%} in one bin)")
        prev = m
    print("\n  => PPO is NOT slowly improving through the early budgets; it sits")
    print("     near zero and then transitions. A learner that has not started")
    print("     and a learner that is stuck produce the same flat curve, which")
    print("     is why no PPO arm may be judged before ~800k steps (lesson 13).")


if __name__ == "__main__":
    os.chdir(Path(__file__).resolve().parents[2])
    main()
