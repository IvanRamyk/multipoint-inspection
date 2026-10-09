#!/usr/bin/env python3
"""ONE analysis script for both algorithms — reads ONLY the shared CSV/JSONL
artifacts under results/ppo_vs_dreamer/runs/{algo}/{seed}/ (never a
checkpoint, never TensorBoard directly) and produces:

  - capture_rate vs env_steps (and vs wall_time_sec)
  - time_to_capture_mean vs env_steps
  - crash_rate vs env_steps
  - a final/best comparison table
  - a head-to-head on IDENTICAL eval starts (both algos' final checkpoint
    were evaluated on the SAME fixed 100-episode seed set by construction —
    see scripts/ppo_vs_dreamer/eval_common.py — so this is a join, not a
    re-run, generalizing scripts/analysis/head2head_1000.py's approach)
  - example trajectory plots (top-down) per algo

See docs/reports/EXPERIMENTS.md entry E6 for the write-up this feeds.

Usage:
    ./venv/bin/python scripts/analysis/ppo_vs_dreamer_analysis.py
    ./venv/bin/python scripts/analysis/ppo_vs_dreamer_analysis.py --runs-root results/ppo_vs_dreamer/runs
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ALGO_COLORS = {"ppo": "tab:orange", "dreamer_v3": "tab:blue"}
ALGO_LABELS = {"ppo": "PPO (stable-baselines3)", "dreamer_v3": "DreamerV3 (sheeprl)"}


def find_runs(runs_root: Path) -> dict[str, list[Path]]:
    out: dict[str, list[Path]] = {}
    for algo_dir in sorted(runs_root.glob("*")):
        if not algo_dir.is_dir():
            continue
        seeds = sorted([d for d in algo_dir.glob("*") if d.is_dir()], key=lambda d: d.name)
        if seeds:
            out[algo_dir.name] = seeds
    return out


def load_csv(path: Path) -> pd.DataFrame | None:
    if not path.exists():
        return None
    df = pd.read_csv(path)
    return df if len(df) else None


def plot_metric_vs_x(runs: dict[str, list[Path]], metric: str, xcol: str,
                      csv_name: str, out_path: Path, ylabel: str, title: str) -> None:
    fig, ax = plt.subplots(figsize=(8, 5))
    for algo, seed_dirs in runs.items():
        color = ALGO_COLORS.get(algo, None)
        all_df = []
        for seed_dir in seed_dirs:
            df = load_csv(seed_dir / "metrics" / csv_name)
            if df is None or metric not in df.columns or xcol not in df.columns:
                continue
            df = df.dropna(subset=[xcol, metric])
            if not len(df):
                continue
            all_df.append(df[[xcol, metric]].assign(seed=seed_dir.name))
            ax.plot(df[xcol], df[metric], color=color, alpha=0.25, linewidth=1)
        if not all_df:
            continue
        merged = pd.concat(all_df)
        if len(seed_dirs) > 1:
            # Mean +/- range across seeds, resampled onto a common grid.
            grid = np.linspace(merged[xcol].min(), merged[xcol].max(), 100)
            interp = []
            for seed_dir in seed_dirs:
                d = merged[merged["seed"] == seed_dir.name].sort_values(xcol)
                if len(d) < 2:
                    continue
                interp.append(np.interp(grid, d[xcol], d[metric]))
            if interp:
                interp = np.array(interp)
                mean = interp.mean(axis=0)
                lo, hi = interp.min(axis=0), interp.max(axis=0)
                ax.plot(grid, mean, color=color, linewidth=2.5, label=ALGO_LABELS.get(algo, algo))
                ax.fill_between(grid, lo, hi, color=color, alpha=0.15)
        else:
            d = merged.sort_values(xcol)
            ax.plot(d[xcol], d[metric], color=color, linewidth=2.5, label=ALGO_LABELS.get(algo, algo))
    ax.set_xlabel(xcol)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=130)
    plt.close(fig)
    print(f"[analysis] wrote {out_path}")


def build_comparison_table(runs: dict[str, list[Path]], out_path: Path) -> pd.DataFrame:
    rows = []
    for algo, seed_dirs in runs.items():
        for seed_dir in seed_dirs:
            df = load_csv(seed_dir / "metrics" / "eval.csv")
            if df is None:
                continue
            df = df.dropna(subset=["capture_rate"])
            if not len(df):
                continue
            final = df.iloc[-1]
            best = df.loc[df["capture_rate"].idxmax()]
            rows.append({
                "algo": algo, "seed": seed_dir.name,
                "final_env_steps": final["env_steps"], "final_capture_rate": final["capture_rate"],
                "final_crash_rate": final["crash_rate"], "final_time_to_capture_mean": final["time_to_capture_mean"],
                "best_env_steps": best["env_steps"], "best_capture_rate": best["capture_rate"],
                "best_crash_rate": best["crash_rate"], "best_time_to_capture_mean": best["time_to_capture_mean"],
            })
    table = pd.DataFrame(rows)
    table.to_csv(out_path, index=False)
    print(f"[analysis] wrote {out_path}")
    return table


def steps_to_reach_threshold(runs: dict[str, list[Path]], threshold: float) -> pd.DataFrame:
    """First env_steps at which capture_rate >= threshold, per run."""
    rows = []
    for algo, seed_dirs in runs.items():
        for seed_dir in seed_dirs:
            df = load_csv(seed_dir / "metrics" / "eval.csv")
            if df is None:
                continue
            df = df.dropna(subset=["capture_rate"]).sort_values("env_steps")
            hit = df[df["capture_rate"] >= threshold]
            rows.append({
                "algo": algo, "seed": seed_dir.name,
                "env_steps_to_reach": int(hit.iloc[0]["env_steps"]) if len(hit) else None,
                "wall_time_sec_to_reach": float(hit.iloc[0]["wall_time_sec"]) if len(hit) else None,
                "reached": bool(len(hit)),
            })
    return pd.DataFrame(rows)


def load_eval_episodes(seed_dir: Path, env_steps: int) -> list[dict] | None:
    path = seed_dir / "eval_episodes" / f"step_{env_steps}.jsonl"
    if not path.exists():
        return None
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def head_to_head(runs: dict[str, list[Path]], out_path: Path) -> None:
    """Compare each algo's BEST checkpoint on the identical fixed eval seed
    set (seed_base=100000, eval_episode_id 0..N-1 — same for both algos by
    construction, see eval_common.EVAL_SEED_BASE). One "representative" seed
    per algo (lowest seed number available)."""
    reps: dict[str, tuple[Path, int]] = {}
    for algo, seed_dirs in runs.items():
        seed_dir = seed_dirs[0]
        df = load_csv(seed_dir / "metrics" / "eval.csv")
        if df is None:
            continue
        df = df.dropna(subset=["capture_rate"])
        if not len(df):
            continue
        best_row = df.loc[df["capture_rate"].idxmax()]
        reps[algo] = (seed_dir, int(best_row["env_steps"]))

    if len(reps) < 2:
        print("[analysis] head-to-head: need eval_episodes for >=2 algos, skipping")
        return

    algos = list(reps.keys())
    a, b = algos[0], algos[1]
    (dir_a, step_a), (dir_b, step_b) = reps[a], reps[b]
    eps_a = load_eval_episodes(dir_a, step_a)
    eps_b = load_eval_episodes(dir_b, step_b)
    if eps_a is None or eps_b is None:
        print("[analysis] head-to-head: eval_episodes JSONL missing, skipping")
        return
    by_id_a = {e["eval_episode_id"]: e for e in eps_a}
    by_id_b = {e["eval_episode_id"]: e for e in eps_b}
    common_ids = sorted(set(by_id_a) & set(by_id_b))

    both, only_a, only_b, neither = 0, 0, 0, 0
    catch_a, catch_b = [], []
    for i in common_ids:
        ca = by_id_a[i]["outcome"] == "capture"
        cb = by_id_b[i]["outcome"] == "capture"
        if ca and cb:
            both += 1
        elif ca:
            only_a += 1
        elif cb:
            only_b += 1
        else:
            neither += 1
        if ca:
            catch_a.append(by_id_a[i]["time_to_capture"])
        if cb:
            catch_b.append(by_id_b[i]["time_to_capture"])

    summary = {
        "algo_a": a, "algo_a_env_steps": step_a, "algo_a_seed_dir": str(dir_a),
        "algo_b": b, "algo_b_env_steps": step_b, "algo_b_seed_dir": str(dir_b),
        "n_common_episodes": len(common_ids),
        "both_caught": both, "only_a_caught": only_a, "only_b_caught": only_b, "neither_caught": neither,
        "capture_rate_a": (both + only_a) / len(common_ids) if common_ids else float("nan"),
        "capture_rate_b": (both + only_b) / len(common_ids) if common_ids else float("nan"),
        "mean_catch_time_a": float(np.mean(catch_a)) if catch_a else float("nan"),
        "mean_catch_time_b": float(np.mean(catch_b)) if catch_b else float("nan"),
    }
    out_path.write_text(json.dumps(summary, indent=2) + "\n")
    print(f"[analysis] wrote {out_path}")
    print(f"[analysis] head-to-head ({a} @ {step_a} vs {b} @ {step_b}, n={len(common_ids)}): "
          f"both={both} only_{a}={only_a} only_{b}={only_b} neither={neither}")


def plot_example_trajectories(runs: dict[str, list[Path]], out_path: Path, n_examples: int = 2) -> None:
    fig, axes = plt.subplots(1, len(runs), figsize=(6 * len(runs), 5.5), squeeze=False)
    for ax, (algo, seed_dirs) in zip(axes[0], runs.items()):
        traj_dir = seed_dirs[0] / "trajectories"
        files = sorted(traj_dir.glob("ep*.npz"))[:n_examples]
        for f in files:
            d = np.load(f)
            ax.plot(d["pursuer_pos"][:, 0], d["pursuer_pos"][:, 1], label=f"{f.stem} pursuer", linewidth=1.5)
            ax.plot(d["target_pos"][:, 0], d["target_pos"][:, 1], "--", label=f"{f.stem} target", linewidth=1)
            ax.scatter(*d["pursuer_pos"][0, :2], marker="o", color="green", zorder=5)
            ax.scatter(*d["pursuer_pos"][-1, :2], marker="x", color="red", zorder=5)
        ax.set_title(ALGO_LABELS.get(algo, algo))
        ax.set_xlabel("x (m)")
        ax.set_ylabel("y (m)")
        ax.legend(fontsize=7)
        ax.set_aspect("equal", adjustable="datalim")
        ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=130)
    plt.close(fig)
    print(f"[analysis] wrote {out_path}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs-root", default="results/ppo_vs_dreamer/runs")
    ap.add_argument("--out-dir", default="results/ppo_vs_dreamer/analysis")
    ap.add_argument("--threshold", type=float, default=0.90,
                     help="capture_rate threshold used for the 'steps/time to reach parity' table")
    args = ap.parse_args()

    runs_root = Path(args.runs_root)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    runs = find_runs(runs_root)
    if not runs:
        print(f"[analysis] no runs found under {runs_root}")
        return
    for algo, seed_dirs in runs.items():
        print(f"[analysis] {algo}: {len(seed_dirs)} seed(s) -> {[d.name for d in seed_dirs]}")

    plot_metric_vs_x(runs, "capture_rate", "env_steps", "eval.csv",
                      out_dir / "capture_rate_vs_env_steps.png",
                      "capture_rate", "Capture rate vs environment steps")
    plot_metric_vs_x(runs, "capture_rate", "wall_time_sec", "eval.csv",
                      out_dir / "capture_rate_vs_wall_time.png",
                      "capture_rate", "Capture rate vs wall-clock time (seconds)")
    plot_metric_vs_x(runs, "time_to_capture_mean", "env_steps", "eval.csv",
                      out_dir / "time_to_capture_vs_env_steps.png",
                      "mean time-to-capture (s)", "Time-to-capture vs environment steps")
    plot_metric_vs_x(runs, "crash_rate", "env_steps", "eval.csv",
                      out_dir / "crash_rate_vs_env_steps.png",
                      "crash_rate", "Crash rate vs environment steps")

    table = build_comparison_table(runs, out_dir / "final_best_comparison.csv")
    print("\n=== final / best comparison ===")
    print(table.to_string(index=False))

    parity = steps_to_reach_threshold(runs, args.threshold)
    parity_path = out_dir / f"steps_to_reach_{int(args.threshold*100)}pct.csv"
    parity.to_csv(parity_path, index=False)
    print(f"\n=== env_steps / wall_time to reach capture_rate >= {args.threshold:.0%} ===")
    print(parity.to_string(index=False))
    print(f"[analysis] wrote {parity_path}")

    head_to_head(runs, out_dir / "head_to_head.json")
    plot_example_trajectories(runs, out_dir / "example_trajectories.png")

    print(f"\n[analysis] all outputs -> {out_dir}")


if __name__ == "__main__":
    main()
