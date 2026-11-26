#!/usr/bin/env python
"""E14: sample efficiency vs WALL-CLOCK efficiency.

WHY THIS EXISTS. The campaign precommitted `env_steps` as the fairness axis,
and on that axis DreamerV3 wins. But env_steps is only the right axis if a
sample is the scarce resource. DreamerV3 does far more gradient work per
collected sample than PPO, so "fewer samples" can still mean "more hours" --
and for anyone who has to actually train this thing, hours are what they pay.
Reporting only the axis that favours the hypothesis would be the same error
this campaign has already made five times.

TWO THINGS THIS SCRIPT IS CAREFUL ABOUT:

1. Where wall-clock comes from. PPO's metrics/eval.csv has a real
   `wall_time_sec` written by the training loop. DreamerV3's backfilled
   eval.csv ALSO has a wall_time_sec column, but it is an artifact of the
   offline backfill (it implies ~123 env steps/s, against ~5.4 measured from
   the live run), so it is NOT training time and is ignored here. Dreamer's
   true wall-clock is taken from the TensorBoard event files' own wall_time
   stamps, which are written during training.

2. What "solved" means. Reporting "first eval >= 90%" flatters an unstable
   learner: DreamerV3 touches 91% at 64k env steps and then oscillates back
   down to 72-88% for the next 250k, while PPO arrives late and stays. So
   both criteria are printed side by side -- first touch, and the first step
   after which the arm never drops below the bar again. They tell different
   stories and both are true.

Usage: ./venv/bin/python scripts/analysis/wallclock.py
"""
from __future__ import annotations

import csv
import glob
import os
from pathlib import Path

BAR = 0.90
PPO_ARMS = ("rep1_purev3", "purev3_lrdecay", "match_pol_lrdecay")
DREAMER_EVAL = "results/ppo_vs_dreamer/runs/dreamer_v3/1/metrics/eval.csv"
# The resume chain that produced resume_ckpts/best_332k_994pct.ckpt. Dreamer was
# trained as a sequence of resumed runs across three config revisions, so no
# single event file covers 0 -> 332k; the chain is summed, and the longest
# single segment is also reported as a lower bound that involves no stitching.
DREAMER_CHAIN = [
    "2026-09-03_09-01-59_dreamer_v3_DroneChase-sheeprl-v0_1",
    "2026-09-06_20-16-13_dreamer_v3_DroneChase-sheeprl-v0_1",
    "2026-09-07_18-58-57_dreamer_v3_DroneChase-sheeprl-v0_1",
    "2026-09-09_12-18-20_dreamer_v3_DroneChase-sheeprl-v0_1",
]
RUNS = "logs/runs/dreamer_v3/DroneChase-sheeprl-v0"


def milestones(rows: list[tuple[int, float]]) -> tuple[int | None, int | None]:
    """(first step at/above BAR, first step after which it never drops below)."""
    first = next((s for s, c in rows if c >= BAR), None)
    stable = None
    for i, (s, _) in enumerate(rows):
        if all(c >= BAR for _, c in rows[i:]):
            stable = s
            break
    return first, stable


def ppo_table() -> list[dict]:
    out = []
    for f in sorted(glob.glob("results/ppo_vs_dreamer/cap/*/ppo/*/metrics/eval.csv")):
        parts = f.split("/")
        arm, seed = parts[3], parts[5]
        if arm not in PPO_ARMS:
            continue
        rows = list(csv.DictReader(open(f)))
        if not rows:
            continue
        # env_steps can regress in a file if a duplicate launch appended to it
        # (this happened once -- see launch_match.sh); keep the monotone prefix.
        clean, last_step = [], -1
        for r in rows:
            st = int(r["env_steps"])
            if st <= last_step:
                continue
            clean.append(r)
            last_step = st
        curve = [(int(r["env_steps"]), float(r["capture_rate"])) for r in clean]
        wall = {int(r["env_steps"]): float(r["wall_time_sec"]) for r in clean}
        first, stable = milestones(curve)
        out.append(dict(arm=arm, seed=seed, steps=curve[-1][0],
                        hours=wall[curve[-1][0]] / 3600,
                        first=first, first_h=wall[first] / 3600 if first else None,
                        stable=stable, stable_h=wall[stable] / 3600 if stable else None))
    return out


def dreamer_wall() -> tuple[float, float, float]:
    """(summed chain hours, longest single segment hours, env steps/s in it)."""
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
    total, best_h, best_sps = 0.0, 0.0, 0.0
    for name in DREAMER_CHAIN:
        d = os.path.join(RUNS, name, "version_0")
        if not os.path.isdir(d):
            print(f"  (missing segment {name})")
            continue
        ea = EventAccumulator(d, size_guidance={"scalars": 0})
        ea.Reload()
        if "Rewards/rew_avg" not in ea.Tags()["scalars"]:
            continue
        sc = ea.Scalars("Rewards/rew_avg")
        h = (sc[-1].wall_time - sc[0].wall_time) / 3600
        sps = (sc[-1].step - sc[0].step) / max(1.0, h * 3600)
        total += h
        if h > best_h:
            best_h, best_sps = h, sps
    return total, best_h, best_sps


def main() -> None:
    print(f"=== PPO: env_steps and HOURS to capture >= {BAR:.0%} ===")
    print(f"{'arm':20} {'seed':5} {'first>=bar':>22} {'stable>=bar':>22} {'total':>14}")
    ppo = ppo_table()
    for r in ppo:
        f = f"{r['first']/1000:.0f}k @ {r['first_h']:.2f}h" if r["first"] else "never"
        s = f"{r['stable']/1000:.0f}k @ {r['stable_h']:.2f}h" if r["stable"] else "never"
        print(f"{r['arm']:20} {r['seed']:5} {f:>22} {s:>22} "
              f"{r['steps']/1e6:.2f}M/{r['hours']:.1f}h")
    solved = [r for r in ppo if r["stable"]]
    if solved:
        ms = sorted(x["stable"] for x in solved)[len(solved) // 2]
        mh = sorted(x["stable_h"] for x in solved)[len(solved) // 2]
        thr = sum(r["steps"] / (r["hours"] * 3600) for r in ppo) / len(ppo)
        print(f"\nPPO median to STABLE {BAR:.0%}: {ms/1000:.0f}k steps, {mh:.2f} h "
              f"({len(solved)}/{len(ppo)} seeds) | mean throughput {thr:.0f} env steps/s")
    else:
        thr = sum(r["steps"] / (r["hours"] * 3600) for r in ppo) / len(ppo)
        ms = mh = None
        print(f"\nPPO: no seed holds {BAR:.0%} to the end | mean throughput {thr:.0f} env steps/s")

    print(f"\n=== DreamerV3-S: env_steps to capture >= {BAR:.0%} ===")
    rows = [(int(r["env_steps"]), float(r["capture_rate"]))
            for r in csv.DictReader(open(DREAMER_EVAL))]
    df, ds = milestones(rows)
    print(f"  first >= bar : {df/1000:.0f}k env steps" if df else "  first: never")
    print(f"  stable >= bar: {ds/1000:.0f}k env steps" if ds else
          "  stable       : NEVER -- the curve keeps dropping back below the bar")
    lo, hi = min(c for _, c in rows[len(rows)//2:]), max(c for _, c in rows)
    print(f"  (after the first touch it oscillates between {lo:.0%} and {hi:.0%})")

    total_h, seg_h, seg_sps = dreamer_wall()
    print(f"\n  wall-clock, summed resume chain : {total_h:.1f} h  (GPU, vast.ai)")
    print(f"  longest single segment          : {seg_h:.1f} h at {seg_sps:.1f} env steps/s")

    print("\n=== the two axes ===")
    # Sample efficiency depends entirely on the criterion, so give the range.
    # MATCHED criteria (both stable) is the primary number; first-touch-vs-stable
    # is the most Dreamer-flattering reading that is still defensible.
    if df:
        print(f"  samples : matched (both STABLE)  Dreamer {ds/1000:.0f}k vs PPO "
              f"{ms/1000:.0f}k -> Dreamer {ms/ds:.1f}x")
        print(f"            Dreamer-flattering (its first touch vs PPO stable) "
              f"-> {ms/df:.1f}x")
    print(f"  hours   : PPO {mh:.2f} h vs Dreamer {total_h:.1f} h "
          f"-> PPO {total_h/mh:.0f}x faster to a solved policy")
    print(f"  per step: PPO {thr:.0f}/s on a SHARED LAPTOP CPU vs "
          f"Dreamer {seg_sps:.1f}/s on a DEDICATED GPU -> {thr/seg_sps:.0f}x")
    print("            (the hardware asymmetry favours Dreamer, so this is a"
          " conservative bound)")

    # Break-even: how expensive must one env step be before Dreamer's fewer
    # samples actually buy fewer hours? Solve
    #   N_ppo * c  =  N_drm * c + N_drm * g
    # for c, where g is Dreamer's gradient seconds per collected step.
    # MATCHED criteria only -- mixing "Dreamer's first touch" with "PPO stable"
    # drops the break-even from 75 ms to 11 ms, which is exactly the band that
    # decides whether a real 30 Hz drone (33 ms/step) favours Dreamer or not.
    # Using the flattering criterion there would manufacture the conclusion.
    g = 1.0 / seg_sps
    for label, n_drm in (("matched (both stable)", ds), ("Dreamer first touch", df)):
        if not n_drm or ms <= n_drm:
            continue
        c = n_drm * g / (ms - n_drm)
        verdict = "Dreamer" if 0.033 > c else "PPO"
        print(f"\n  break-even [{label}]: Dreamer wins wall-clock only once one "
              f"env step costs > {c*1000:.0f} ms.")
        print(f"      this sim ~2.4 ms/step -> {c/0.0024:.0f}x below break-even "
              f"(PPO wins comfortably)")
        print(f"      real drone at 30 Hz = 33 ms/step -> {verdict} wins")
    print("\n  => sample efficiency only converts into fewer HOURS when a sample"
          " is expensive in real time.")
    print("     Its real value here is that a sample also carries a NON-TIME"
          " cost -- batteries, airframes,")
    print("     crashes, a human supervising the flight. That is the honest"
          " scope of the claim, and it is")
    print("     a claim about deployment on hardware, not about this simulator.")


if __name__ == "__main__":
    os.chdir(Path(__file__).resolve().parents[2])
    main()
