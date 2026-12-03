#!/usr/bin/env python3
"""Cross-cell table for the realistic-noise campaign (2026-12-realistic-noise).

One row per (arm, noise model, filter), aggregated over the arm's seeds. Exists
for the same reason cap_summary.py exists: eyeballing `tail eval.csv` per cell is
how a mean gets quoted as a best, and this campaign has ~60 cells.

Reports, per cell group:
  capture  mean over seeds of the cell's capture_rate, with per-seed values and
           the worst seed -- never the best cell.
  retention  capture / the SAME arm's clean capture. The arms have different
           clean baselines, so absolute columns would smuggle that difference
           into every comparison (the same normalisation E12d used).
  min_dist / action_change  the diagnostic pair: "arrives and misses" vs
           "never arrives", and closed-loop steering vs open-loop drift.

    scripts/analysis/realnoise_summary.py
    scripts/analysis/realnoise_summary.py --episodes 300 --markdown
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import statistics as stats
from pathlib import Path

ROOT = Path("results/ppo_vs_dreamer/realnoise")
CELL_RE = re.compile(r"^(?P<arm>[a-z0-9]+)-s(?P<seed>[^_]+)_(?P<model>[a-z0-9_]+?)_(?P<filt>raw|kf)"
                     r"(?P<vel>_v)?@(?P<dims>[a-z_]+)_ep(?P<ep>\d+)$")
ARM_ORDER = ["dreamer", "ppo", "lstm", "fs4", "scripted"]
MODEL_ORDER = ["clean", "vision", "vision_good", "radar", "iso", "const4", "const8"]


def read_cells(root: Path, episodes: int | None) -> list[dict]:
    out = []
    for d in sorted(root.glob("*")):
        m = CELL_RE.match(d.name)
        if not m or not (d / "eval.csv").exists():
            continue
        if episodes is not None and int(m.group("ep")) != episodes:
            continue
        with (d / "eval.csv").open() as fh:
            rows = list(csv.DictReader(fh))
        if not rows:
            continue
        r = rows[-1]
        rec = {k: m.group(k) for k in ("arm", "seed", "model", "filt", "dims")}
        rec["velocity"] = bool(m.group("vel"))
        rec["episodes"] = int(m.group("ep"))
        for k in ("capture_rate", "crash_rate", "timeout_rate", "target_problem_rate",
                  "min_distance_mean", "mean_action_change_mean", "time_to_capture_mean"):
            try:
                rec[k] = float(r[k])
            except (KeyError, ValueError):
                rec[k] = float("nan")
        rec["cell"] = d.name
        out.append(rec)
    return out


def group_key(c: dict) -> tuple:
    return (c["arm"], c["model"], c["filt"], c["velocity"])


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=str(ROOT))
    ap.add_argument("--episodes", type=int, default=None,
                    help="Only cells with this episode count (never mix 100- and 300-ep cells).")
    ap.add_argument("--markdown", action="store_true")
    ap.add_argument("--json-out", default=None)
    args = ap.parse_args()

    cells = read_cells(Path(args.root), args.episodes)
    if not cells:
        print("no cells found")
        return 1

    groups: dict[tuple, list[dict]] = {}
    for c in cells:
        groups.setdefault(group_key(c), []).append(c)

    # Clean raw baseline per arm, for the retention column.
    clean = {k[0]: g for k, g in groups.items() if k[1] == "clean" and k[2] == "raw" and not k[3]}
    clean_cap = {a: stats.mean(x["capture_rate"] for x in g) for a, g in clean.items()}

    rows = []
    for (arm, model, filt, vel), g in groups.items():
        caps = [x["capture_rate"] for x in g]
        base = clean_cap.get(arm)
        rows.append({
            "arm": arm, "model": model + ("_v" if vel else ""), "filter": filt,
            "n": len(g), "capture": stats.mean(caps),
            "per_seed": "/".join(f"{c:.0%}" for c in sorted(caps, reverse=True)),
            "worst": min(caps),
            "retention": (stats.mean(caps) / base) if base else float("nan"),
            "min_dist": stats.mean(x["min_distance_mean"] for x in g),
            "timeout": stats.mean(x["timeout_rate"] for x in g),
            "crash": stats.mean(x["crash_rate"] for x in g),
            "action_change": stats.mean(x["mean_action_change_mean"] for x in g),
            "episodes": g[0]["episodes"],
        })

    rows.sort(key=lambda r: (MODEL_ORDER.index(r["model"].replace("_v", ""))
                             if r["model"].replace("_v", "") in MODEL_ORDER else 99,
                             r["model"].endswith("_v"), r["filter"],
                             ARM_ORDER.index(r["arm"]) if r["arm"] in ARM_ORDER else 99))

    # timeout vs min_distance is the acquisition/terminal split: a policy that
    # never found the target times out at a large min_distance, one that found
    # it and missed times out just outside the 1.2 m catch radius.
    hdr = f"{'model':<12} {'flt':<4} {'arm':<9} {'n':>2} {'capture':>8} {'per-seed':>12} " \
          f"{'retain':>7} {'t/out':>6} {'crash':>6} {'min_d':>7} {'dact':>6}"
    if args.markdown:
        print("| model | filter | arm | n | capture | per-seed | retention | timeout | crash | "
              "min_dist (misses) | action_change |")
        print("|---|---|---|---|---|---|---|---|---|---|---|")
        for r in rows:
            print(f"| `{r['model']}` | {r['filter']} | {r['arm']} | {r['n']} | "
                  f"**{r['capture']:.1%}** | {r['per_seed']} | {r['retention']:.2f} | "
                  f"{r['timeout']:.0%} | {r['crash']:.0%} | "
                  f"{r['min_dist']:.2f} m | {r['action_change']:.3f} |")
    else:
        print(hdr)
        print("-" * len(hdr))
        last = None
        for r in rows:
            if last is not None and (r["model"], r["filter"]) != last:
                print()
            last = (r["model"], r["filter"])
            print(f"{r['model']:<12} {r['filter']:<4} {r['arm']:<9} {r['n']:>2} "
                  f"{r['capture']:>7.1%} {r['per_seed']:>12} {r['retention']:>7.2f} "
                  f"{r['timeout']:>5.0%} {r['crash']:>5.0%} "
                  f"{r['min_dist']:>6.2f}m {r['action_change']:>6.3f}")
    print(f"\n{len(cells)} cells, {len(rows)} groups"
          + (f", episodes={args.episodes}" if args.episodes else " (MIXED episode counts!)"))
    if args.json_out:
        Path(args.json_out).write_text(json.dumps(rows, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
