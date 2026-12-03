"""Capture vs training steps, blind vs vision, all seeds. The real story:
blind (state only) climbs to the scripted ceiling; vision (state+depth CNN)
never leaves the floor on a CPU budget.

    <venv>/bin/python vision_obstacles/plot_curves.py --runs runs_v2 --tag v2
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


def _curve(seed_dir):
    p = os.path.join(seed_dir, "metrics", "eval.csv")
    xs, ys = [], []
    for r in csv.DictReader(open(p)):
        try:
            xs.append(int(float(r["env_steps"])) / 1e6)
            ys.append(100 * float(r["capture_rate"]))
        except (ValueError, KeyError):
            pass
    return xs, ys


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="runs_v2")
    ap.add_argument("--tag", default="v2")
    a = ap.parse_args()
    runs = os.path.join(HERE, a.runs)

    fig, ax = plt.subplots(figsize=(7.2, 5.0))
    for arm, colour in (("blind", "#d62728"), ("vision", "#2ca02c")):
        first = True
        for seed_dir in sorted(glob.glob(os.path.join(runs, arm, "ppo", "*"))):
            xs, ys = _curve(seed_dir)
            if xs:
                ax.plot(xs, ys, "-o", color=colour, lw=2, ms=4, alpha=0.85,
                        label=(f"PPO {arm}" if first else None))
                first = False
    ax.axhline(70, ls="--", color="#999", lw=1.5, label="hand-coded (70%)")
    ax.set_xlabel("training steps (millions)")
    ax.set_ylabel("capture rate (%)")
    ax.set_title("Obstacle task: blind learns, vision does not")
    ax.set_ylim(-3, 100)
    ax.grid(alpha=0.2)
    ax.legend(loc="center right")
    fig.tight_layout()
    out = os.path.join(HERE, "results", f"curves_{a.tag}.png")
    fig.savefig(out, dpi=150)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
