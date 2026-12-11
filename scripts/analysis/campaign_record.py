#!/usr/bin/env python3
"""Durable, script-generated record of every measured cell in a results tree.

Why this exists. `/results` is gitignored (`.gitignore:4`), so none of the
~500 `eval.csv` files backing E1-E17 is in version control. The entries in
`docs/reports/EXPERIMENTS.md` cite paths that exist on exactly one laptop: the
write-ups are durable, the evidence is not. The realistic-noise campaign hit
this first and solved it locally with `realnoise_summary.py --markdown` feeding
`experiments/campaigns/2026-12-realistic-noise/evals/summary_tables.md`. This
script generalises that fix to every other tree under `results/ppo_vs_dreamer/`.

It is deliberately a READER: it recomputes nothing, re-runs nothing, and writes
only the markdown record. Aggregation reuses `cap_summary.read_seed` rather than
reimplementing "collapse a seed's eval.csv", so the committed record and the
sweep tables that decisions were made from cannot drift apart.

Two directory layouts appear in this campaign and both are handled:
  <tree>/<arm>/<algo>/<seed>/metrics/eval.csv   training sweeps (cap, sparsity, sac, ...)
  <tree>/<cell>/eval.csv                        eval-only grids (robust2, generalization, ...)
An eval-only cell has env_steps = -1 and a single row; it is reported as n=1 with
no step count rather than silently averaged against a training curve.

    scripts/analysis/campaign_record.py
    scripts/analysis/campaign_record.py --out experiments/campaigns/2026-11-ppo-vs-dreamer/evals/summary_tables.md
"""

from __future__ import annotations

import argparse
import statistics as stats
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from cap_summary import read_seed  # noqa: E402  (same directory, intentional reuse)

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent

# Trees with their own dedicated, already-committed record. Skipped so the two
# records cannot disagree about the same cells.
SKIP_TREES = {"realnoise", "analysis"}


def _pct(x: float) -> str:
    return "n/a" if x != x else f"{x:.1%}"


def _num(x: float, suffix: str = "") -> str:
    return "n/a" if x != x else f"{x:.2f}{suffix}"


def collect(root: Path) -> dict[str, dict[str, list[dict]]]:
    """Group every eval.csv under `root` into {tree: {arm: [per-seed records]}}."""
    trees: dict[str, dict[str, list[dict]]] = {}
    for path in sorted(root.rglob("eval.csv")):
        rel = path.relative_to(root).parts
        tree = rel[0]
        if tree in SKIP_TREES or any(p.startswith("_") for p in rel):
            continue
        if path.parent.name == "metrics":
            run_dir = path.parent.parent
            arm = "/".join(run_dir.relative_to(root / tree).parts[:-1]) or tree
            seed = run_dir.name
        else:
            run_dir = path.parent
            arm = "/".join(run_dir.relative_to(root / tree).parts) or tree
            seed = "-"
        try:
            rec = read_seed(run_dir if path.parent.name == "metrics" else run_dir)
        except Exception as exc:  # a malformed or truncated cell must be named, not dropped
            trees.setdefault(tree, {}).setdefault(arm, []).append(
                {"seed": seed, "error": str(exc)})
            continue
        if rec is None:
            # read_seed looks under metrics/; eval-only cells need the flat path.
            rec = _read_flat(path)
        if rec is not None:
            rec["seed"] = seed
            trees.setdefault(tree, {}).setdefault(arm, []).append(rec)
    return trees


def _read_flat(path: Path) -> dict | None:
    """read_seed for an eval-only cell whose eval.csv is not under metrics/."""
    import csv
    with path.open() as fh:
        rows = [r for r in csv.DictReader(fh) if r.get("capture_rate") not in (None, "")]
    if not rows:
        return None

    def f(row, key):
        try:
            return float(row[key])
        except (KeyError, TypeError, ValueError):
            return float("nan")

    best = max(rows, key=lambda r: f(r, "capture_rate"))
    last = rows[-1]
    steps = f(last, "env_steps")
    return {
        "final": f(last, "capture_rate"),
        "final_steps": int(steps) if steps == steps else -1,
        "best": f(best, "capture_rate"),
        "best_steps": -1,
        "crash": f(last, "crash_rate"),
        "timeout": f(last, "timeout_rate"),
        "min_dist": f(last, "min_distance_mean"),
        "n_evals": len(rows),
    }


def render(trees: dict[str, dict[str, list[dict]]], root: Path) -> str:
    out: list[str] = []
    out.append("# Measured cells, 2026-11-ppo-vs-dreamer")
    out.append("")
    out.append(f"Generated {datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')} "
               f"by `scripts/analysis/campaign_record.py` over `{root.name}/`.")
    out.append("`results/` is gitignored, so this file is the committed record of the numbers.")
    out.append("")
    out.append("`FINAL` is the mean over seeds of each seed's LAST eval point — the honest "
               "number, no peak-picking. `BEST` is the mean of each seed's best point and is "
               "optimistically biased; it is here only to expose arms that peaked and degraded. "
               "Cells with `steps = -`  are eval-only (a trained checkpoint scored under a "
               "perturbation), not training curves.")
    out.append("")
    for tree in sorted(trees):
        arms = trees[tree]
        n_cells = sum(len(v) for v in arms.values())
        out.append(f"## `{tree}/` — {len(arms)} arms, {n_cells} cells")
        out.append("")
        out.append("| arm | n | FINAL | per-seed | BEST | steps | crash | timeout | min_dist |")
        out.append("|---|---|---|---|---|---|---|---|---|")
        for arm in sorted(arms):
            recs = [r for r in arms[arm] if "error" not in r]
            bad = [r for r in arms[arm] if "error" in r]
            for r in bad:
                out.append(f"| `{arm}` | — | **unreadable** | seed {r['seed']}: "
                           f"{r['error']} | — | — | — | — | — |")
            if not recs:
                continue
            recs.sort(key=lambda r: str(r["seed"]))
            fin = [r["final"] for r in recs]
            sd = stats.stdev(fin) if len(fin) > 1 else 0.0
            steps = max(r["final_steps"] for r in recs)
            per = "/".join(f"{r['final']:.0%}" for r in recs)
            out.append(
                f"| `{arm}` | {len(recs)} | **{stats.mean(fin):.1%}**"
                + (f" ±{sd:.0%}" if len(fin) > 1 else "")
                + f" | {per} | {stats.mean([r['best'] for r in recs]):.1%} "
                + f"| {f'{steps:,}' if steps > 0 else '-'} "
                + f"| {_pct(stats.mean([r['crash'] for r in recs]))} "
                + f"| {_pct(stats.mean([r['timeout'] for r in recs]))} "
                + f"| {_num(stats.mean([r['min_dist'] for r in recs]), ' m')} |")
        out.append("")
    return "\n".join(out) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default="results/ppo_vs_dreamer")
    ap.add_argument("--out", default=None,
                    help="write the markdown here instead of stdout")
    args = ap.parse_args()

    root = PROJECT_ROOT / args.root
    if not root.exists():
        raise SystemExit(f"no such tree: {root}")
    trees = collect(root)
    if not trees:
        raise SystemExit(f"no eval.csv found under {root}")
    text = render(trees, root)
    if args.out:
        dest = PROJECT_ROOT / args.out
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(text)
        n = sum(len(v) for arms in trees.values() for v in arms.values())
        print(f"wrote {dest.relative_to(PROJECT_ROOT)}  "
              f"({len(trees)} trees, {n} cells)")
    else:
        print(text, end="")


if __name__ == "__main__":
    main()
