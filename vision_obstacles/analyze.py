"""Blind PPO vs vision PPO on the obstacle task: does the camera earn its keep?

Reads every run's metrics/eval.csv, takes the FINAL eval per seed (never the
best — same rule as the campaign), means over seeds, and puts the two arms next
to the scripted baseline. The question is narrow: the depth camera is the only
way to perceive the pillars, so if the vision arm recovers the crashes the blind
arm (and scripted) suffer, vision is worth presenting; if blind ~ vision, it is
not.

    <venv>/bin/python vision_obstacles/analyze.py
"""

import argparse
import csv
import glob
import os

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
_AP = argparse.ArgumentParser()
_AP.add_argument("--runs", default="runs", help="runs dir under vision_obstacles/")
_AP.add_argument("--tag", default="", help="suffix for the output png")
_ARGS, _ = _AP.parse_known_args()
RUNS = os.path.join(HERE, _ARGS.runs)
OUT = os.path.join(HERE, "results")

# Blind scripted pursuit on this exact task (14 pillars), measured in
# calibrate_density.py. The ceiling a learned policy is trying to beat.
SCRIPTED = {"capture": 70.0, "crash": 30.0}


def _final_eval(seed_dir: str) -> dict | None:
    """Final-row capture/crash (%) from one seed's eval.csv."""
    p = os.path.join(seed_dir, "metrics", "eval.csv")
    if not os.path.exists(p):
        return None
    rows = [r for r in csv.DictReader(open(p)) if r.get("capture_rate") not in (None, "", "nan")]
    if not rows:
        return None
    last = rows[-1]
    return {
        "steps": int(float(last.get("env_steps", 0) or 0)),
        "capture": 100 * float(last["capture_rate"]),
        "crash": 100 * float(last.get("crash_rate", "nan") or "nan"),
    }


def _arm(name: str) -> dict:
    seeds = []
    for seed_dir in sorted(glob.glob(os.path.join(RUNS, name, "ppo", "*"))):
        e = _final_eval(seed_dir)
        if e is not None:
            e["seed"] = os.path.basename(seed_dir)
            seeds.append(e)
    return {
        "name": name,
        "seeds": seeds,
        "capture_mean": float(np.mean([s["capture"] for s in seeds])) if seeds else float("nan"),
        "capture_std": float(np.std([s["capture"] for s in seeds])) if seeds else float("nan"),
        "crash_mean": float(np.mean([s["crash"] for s in seeds])) if seeds else float("nan"),
    }


def main() -> None:
    os.makedirs(OUT, exist_ok=True)
    blind, vision = _arm("blind"), _arm("vision")

    print("Obstacle task (14 pillars), FINAL eval, mean over seeds\n")
    print(f"{'arm':>16} {'capture':>9} {'crash':>7}   per-seed")
    print(f"{'scripted (blind)':>16} {SCRIPTED['capture']:>8.0f}% {SCRIPTED['crash']:>6.0f}%   (hand-coded)")
    for arm in (blind, vision):
        ps = "  ".join(f"{s['seed']}={s['capture']:.0f}%@{s['steps']//1000}k" for s in arm["seeds"])
        print(f"{arm['name']+' PPO':>16} {arm['capture_mean']:>8.0f}% {arm['crash_mean']:>6.0f}%   {ps or '(no evals yet)'}")

    # Verdict.
    print()
    if blind["seeds"] and vision["seeds"]:
        gap = vision["capture_mean"] - blind["capture_mean"]
        recov = gap / max(1e-6, (95.0 - blind["capture_mean"]))  # 95% = obstacle-free ceiling
        print(f"vision - blind = {gap:+.0f} points "
              f"({100*recov:.0f}% of the way back to the obstacle-free 95%)")
        if gap >= 10:
            print("VERDICT: vision helps — the camera lets PPO avoid pillars the blind arm cannot. "
                  "Worth presenting.")
        elif gap <= 4:
            print("VERDICT: vision does not help on this budget — blind ~ vision. "
                  "Either the CNN did not learn to use depth, or obstacle avoidance "
                  "from this camera is too hard in the steps given. Not worth presenting as-is.")
        else:
            print("VERDICT: marginal — a few points, inside seed noise. Needs more seeds/steps.")

    # Figure: capture (bars) with crash hatched on top, three arms.
    names = ["Hand-coded", "PPO\n(blind)", "PPO\n(vision)"]
    cap = [SCRIPTED["capture"], blind["capture_mean"], vision["capture_mean"]]
    crash = [SCRIPTED["crash"], blind["crash_mean"], vision["crash_mean"]]
    cols = ["#999999", "#d62728", "#2ca02c"]

    fig, ax = plt.subplots(figsize=(6.4, 5.0))
    x = np.arange(3)
    ax.bar(x, cap, color=cols, width=0.62)
    for xi, c, cr in zip(x, cap, crash):
        if np.isfinite(c):
            ax.text(xi, c + 2, f"{c:.0f}%", ha="center", fontsize=13, fontweight="bold")
        if np.isfinite(cr):
            ax.text(xi, 4, f"{cr:.0f}% crash", ha="center", fontsize=9, color="white")
    ax.set_ylim(0, 105)
    ax.set_xticks(x); ax.set_xticklabels(names)
    ax.set_ylabel("capture rate (%)")
    ax.set_title("Obstacle task: does the camera help?")
    ax.grid(axis="y", alpha=0.2)
    ax.set_axisbelow(True)
    fig.tight_layout()
    name = f"vision_vs_blind{('_' + _ARGS.tag) if _ARGS.tag else ''}.png"
    fig.savefig(os.path.join(OUT, name), dpi=150)
    print(f"\nwrote {os.path.join(OUT, name)}")


if __name__ == "__main__":
    main()
