#!/usr/bin/env python3
"""Cross-seed summary of the `results/ppo_vs_dreamer/cap/` capacity+optimization
sweep — one row per arm, aggregated over seeds.

Why a dedicated script: during the sweep I kept eyeballing `tail eval.csv` per
run, which makes it far too easy to quote the best seed at its best eval point
(the `cap/rep1` arm looks like 85% that way, and like something more modest once
you average). The campaign spec precommits to "mean over seeds, never the single
best run", so the aggregation is done here, in code, the same way every time.

Two numbers per arm, both reported, because they answer different questions:
  * FINAL  - mean over seeds of each seed's LAST eval point. This is the honest
             "what does this recipe give you" number: no peak-picking.
  * BEST   - mean over seeds of each seed's BEST eval point, plus the single
             best seed in brackets. Useful for spotting an arm that reached a
             high value and then degraded (PPO does this), but it is an
             optimistically-biased estimator and is labelled as such.

An arm whose seeds are still training is marked with `~` and its step count
shown, so a partial arm is never silently compared against a finished one.

    ./venv/bin/python scripts/analysis/cap_summary.py
    ./venv/bin/python scripts/analysis/cap_summary.py --root results/ppo_vs_dreamer/cap
"""

from __future__ import annotations

import argparse
import csv
import statistics as stats
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent


def _f(row: dict, key: str) -> float:
    try:
        return float(row[key])
    except (KeyError, TypeError, ValueError):
        return float("nan")


def read_seed(run_dir: Path) -> dict | None:
    """Collapse one seed's eval.csv into final/best capture rates."""
    path = run_dir / "metrics" / "eval.csv"
    if not path.exists():
        return None
    with path.open() as fh:
        rows = [r for r in csv.DictReader(fh) if r.get("capture_rate") not in (None, "")]
    if not rows:
        return None
    best = max(rows, key=lambda r: _f(r, "capture_rate"))
    last = rows[-1]
    return {
        "seed": run_dir.name,
        "final": _f(last, "capture_rate"),
        "final_steps": int(_f(last, "env_steps")),
        "best": _f(best, "capture_rate"),
        "best_steps": int(_f(best, "env_steps")),
        "crash": _f(last, "crash_rate"),
        "timeout": _f(last, "timeout_rate"),
        "min_dist": _f(last, "min_distance_mean"),
        "n_evals": len(rows),
    }


def collect(root: Path) -> dict[str, list[dict]]:
    arms: dict[str, list[dict]] = {}
    for cfg in sorted(root.rglob("metrics/eval.csv")):
        run_dir = cfg.parent.parent
        # layout: <root>/<arm>/<algo>/<seed>/metrics/eval.csv
        rel = run_dir.relative_to(root).parts
        if len(rel) < 3:
            continue
        arm = f"{rel[0]}/{rel[1]}" if rel[1] != "ppo" else rel[0]
        rec = read_seed(run_dir)
        if rec:
            arms.setdefault(arm, []).append(rec)
    return arms


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default="results/ppo_vs_dreamer/cap")
    ap.add_argument("--live-steps", type=int, default=0,
                    help="arms whose max final_steps is below this are flagged as partial")
    args = ap.parse_args()

    root = PROJECT_ROOT / args.root
    arms = collect(root)
    if not arms:
        print(f"no eval.csv found under {root}")
        return

    ceiling = args.live_steps or max(
        s["final_steps"] for recs in arms.values() for s in recs)

    hdr = (f"{'arm':<18} {'n':>2}  {'FINAL mean':>11}  {'BEST mean':>10} "
           f"{'(max)':>7}  {'steps':>9}  {'crash':>6} {'t/out':>6} {'mindist':>7}")
    print(hdr)
    print("-" * len(hdr))

    rows = []
    for arm, recs in arms.items():
        recs.sort(key=lambda r: r["seed"])
        max_steps = max(r["final_steps"] for r in recs)
        # Averaging a finished seed together with one that just started does not
        # produce a conservative number, it produces a MEANINGLESS one: when
        # match_pol had a finished 80% seed and a fresh seed at 300k steps, the
        # naive mean read "40% +/- 57%", which is not a weaker claim about the
        # recipe -- it is not a claim about the recipe at all. On a learning
        # curve that is a phase transition (nothing moves before ~800k), an
        # early seed contributes its pre-transition value, i.e. ~0. So the mean
        # is taken only over seeds that reached >=MATCH_FRAC of the arm's own
        # longest run; the rest are listed by name and excluded.
        MATCH_FRAC = 0.9
        thresh = MATCH_FRAC * max_steps
        mature = [r for r in recs if r["final_steps"] >= thresh]
        young = [r for r in recs if r["final_steps"] < thresh]
        fin = [r["final"] for r in mature]
        bst = [r["best"] for r in mature]
        partial = "~" if max_steps < ceiling else " "
        rows.append((stats.mean(fin), arm, recs, mature, young, fin, bst,
                     max_steps, partial))

    for mean_fin, arm, recs, mature, young, fin, bst, max_steps, partial in sorted(
            rows, key=lambda t: t[0], reverse=True):
        sd = stats.stdev(fin) if len(fin) > 1 else 0.0
        n = f"{len(mature)}" if not young else f"{len(mature)}/{len(recs)}"
        print(f"{arm:<18} {n:>2}  {mean_fin:>7.1%}±{sd:>3.0%}  "
              f"{stats.mean(bst):>9.1%} {max(bst):>7.0%}  "
              f"{partial}{max_steps:>8,}  "
              f"{stats.mean([r['crash'] for r in mature]):>5.0%} "
              f"{stats.mean([r['timeout'] for r in mature]):>5.0%} "
              f"{stats.mean([r['min_dist'] for r in mature]):>6.1f}m")
        if len(recs) > 1:
            per = "  ".join(f"s{r['seed']}={r['final']:.0%}@{r['final_steps']//1000}k"
                            for r in mature)
            print(f"{'':<18}     {per}")
        if young:
            per = "  ".join(f"s{r['seed']}={r['final']:.0%}@{r['final_steps']//1000}k"
                            for r in young)
            print(f"{'':<18}     excluded from mean, still early: {per}")

    print(f"\n~ = arm still training (fewer steps than the longest arm). "
          f"FINAL is the honest number, BEST is optimistically biased.\n"
          f"n = seeds in the mean / seeds that exist; seeds below {MATCH_FRAC:.0%} of "
          f"the arm's longest run are excluded (listed separately) because a\n"
          f"pre-phase-transition seed averages in as ~0 and destroys the estimate "
          f"rather than widening it.")


if __name__ == "__main__":
    main()
