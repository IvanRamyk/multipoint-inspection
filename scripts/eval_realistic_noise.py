#!/usr/bin/env python3
"""One eval cell of the realistic-noise campaign: <arm> x <noise model> x <filter>.

Campaign: experiments/campaigns/2026-12-realistic-noise/spec.md (precommitted
before the first cell was run).

This is eval-only. It loads an existing checkpoint, wraps the real chase env in
a physically-motivated range-dependent noise model (scripts/noise_models.py) and
optionally a converted-measurement Kalman filter (scripts/kalman.py), and scores
it through the SHARED harness (scripts/ppo_vs_dreamer/eval_common.py) so the
outcome taxonomy and the capture_rate denominator are the same ones every other
entry in docs/reports/EXPERIMENTS.md uses. Nothing here is reimplemented; the
policies, the env and the scoring are imported.

    scripts/eval_realistic_noise.py --arm scripted --noise-model vision --episodes 100
    scripts/eval_realistic_noise.py --arm ppo --seed-label 4 --noise-model vision \
        --filter kf --checkpoint results/ppo_vs_dreamer/cap/rep1_purev3/ppo/4/checkpoints/best.zip

Cell layout, one directory per cell:

    results/ppo_vs_dreamer/realnoise/<arm>-s<label>_<tag>/
        eval.csv        one aggregate row, shared EVAL_COLUMNS
        episodes.jsonl  per-episode outcome (the breakdown the rate cannot show)
        cell.json       every parameter that could change the number

The tag carries the model, the filter, the dims and the episode count, because
an axis that is not in the tag cannot be told apart later -- which is exactly how
the retracted E12's contaminated cells became unidentifiable.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))

from kalman import KalmanFilterEnv  # noqa: E402
from noise_models import MODELS, RangeNoiseEnv  # noqa: E402
from scripts.eval import GeneralizationChaseEnv, load_policy  # noqa: E402
from scripts.ppo_vs_dreamer.artifact_io import (  # noqa: E402
    EvalMetricsWriter,
    git_commit,
    write_eval_episodes_jsonl,
)
from scripts.ppo_vs_dreamer.eval_common import aggregate_eval_results, run_episode  # noqa: E402
from envs.core.config import EnvConfig  # noqa: E402

CAMPAIGN = "2026-12-realistic-noise"
SEED_BASE = 990_000          # fresh bank, never used by an earlier campaign cell
RESULTS_ROOT = PROJECT_ROOT / "results" / "ppo_vs_dreamer" / "realnoise"


def build_env(config_path: str, model_name: str, use_filter: bool, perturb_velocity: bool,
              seed_for_noise: int, sigma_a: float):
    cfg = EnvConfig.from_yaml(config_path)
    env = GeneralizationChaseEnv(config=cfg, target_behavior="waypoints")
    model = MODELS[model_name]
    if not model.is_clean:
        env = RangeNoiseEnv(env, model, np.random.default_rng(seed_for_noise),
                            perturb_velocity=perturb_velocity)
    if use_filter:
        # The filter is given the cell's own sigma(R) law -- a deployed system
        # knows its sensor's calibration. On a clean cell this measures the
        # filter's LAG cost against policies that were trained unfiltered.
        # It rewrites the velocity channel only when that channel is corrupted.
        env = KalmanFilterEnv(env, model, dt=1.0 / cfg.agent_hz, sigma_a=sigma_a,
                              write_velocity=perturb_velocity)
    return env, cfg


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--arm", required=True,
                    choices=["dreamer", "ppo", "lstm", "fs4", "scripted"],
                    help="Which policy family. Determines how the checkpoint is loaded.")
    ap.add_argument("--checkpoint", default="", help="Required for every arm but scripted.")
    ap.add_argument("--seed-label", default="0",
                    help="Training seed of the checkpoint, for the cell name (not an eval seed).")
    ap.add_argument("--noise-model", required=True, choices=sorted(MODELS))
    ap.add_argument("--filter", choices=["raw", "kf"], default="raw")
    ap.add_argument("--perturb-velocity", action="store_true",
                    help="Also corrupt the target-velocity dims, as differencing two noisy "
                         "positions would. Labelled `_v` in the tag and reported separately.")
    ap.add_argument("--sigma-a", type=float, default=2.0,
                    help="Kalman process noise: target acceleration std (m/s^2). Fixed by the "
                         "spec for every cell; do not tune per cell.")
    ap.add_argument("--config-path", default="configs/target/chase_pursuit_big_v3.yaml")
    ap.add_argument("--episodes", type=int, default=100)
    ap.add_argument("--seed-base", type=int, default=SEED_BASE)
    ap.add_argument("--scripted-ema", type=float, default=0.0)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--out-root", default=str(RESULTS_ROOT))
    ap.add_argument("--overwrite", action="store_true",
                    help="Re-run a cell that already has eval.csv. Off by default: an "
                         "append-only artifact plus a re-runnable launcher is a data-integrity "
                         "bug, so the WRITER refuses rather than the caller remembering.")
    args = ap.parse_args()

    if args.arm != "scripted" and not args.checkpoint:
        ap.error("--checkpoint is required unless --arm scripted")

    tag = (f"{args.noise_model}_{args.filter}"
           + ("_v" if args.perturb_velocity else "")
           + f"@target_pos{'vel' if args.perturb_velocity else ''}"
           + f"_ep{args.episodes}")
    cell = f"{args.arm}-s{args.seed_label}_{tag}"
    out_dir = Path(args.out_root) / cell
    if (out_dir / "eval.csv").exists() and not args.overwrite:
        print(f"SKIP {cell}: eval.csv already exists (pass --overwrite to redo)")
        return 0
    out_dir.mkdir(parents=True, exist_ok=True)

    algo_for_loader = {"dreamer": "dreamer_v3", "ppo": "ppo", "lstm": "ppo",
                       "fs4": "ppo", "scripted": "scripted"}[args.arm]
    policy, _algo = load_policy(args.checkpoint, algo_for_loader, args.device,
                                None, scripted_ema=args.scripted_ema)

    env, cfg = build_env(args.config_path, args.noise_model, args.filter == "kf",
                         args.perturb_velocity, seed_for_noise=args.seed_base,
                         sigma_a=args.sigma_a)

    t0 = time.time()
    results = []
    for i in range(args.episodes):
        r = run_episode(env, policy, seed=args.seed_base + i, dt=1.0 / cfg.agent_hz)
        r.eval_episode_id = i
        results.append(r)
        if (i + 1) % 20 == 0:
            cap = sum(1 for x in results if x.outcome == "capture") / len(results)
            print(f"[{cell}] {i+1}/{args.episodes} capture~{cap:.0%} "
                  f"({time.time()-t0:.0f}s)", flush=True)
    env.close()

    aggregate = aggregate_eval_results(results)
    aggregate["env_steps"] = -1          # not a training step; this is an eval cell
    aggregate["wall_time_sec"] = round(time.time() - t0, 1)
    EvalMetricsWriter(out_dir / "eval.csv").write_row(aggregate)
    write_eval_episodes_jsonl(out_dir / "episodes.jsonl", [r.to_dict() for r in results])

    (out_dir / "cell.json").write_text(json.dumps({
        "campaign": CAMPAIGN,
        "cell": cell,
        "arm": args.arm,
        "checkpoint": args.checkpoint,
        "seed_label": args.seed_label,
        "noise_model": MODELS[args.noise_model].describe(),
        "filter": args.filter,
        "kalman": {"model": "constant-velocity CMKF", "sigma_a": args.sigma_a,
                   "dt": 1.0 / cfg.agent_hz,
                   "R_evaluated_at": "predicted range (not measured)"} if args.filter == "kf" else None,
        "perturb_velocity": args.perturb_velocity,
        "perturbed_dims": "target_pos(9,10,11)" + (" + target_vel(12,13,14)" if args.perturb_velocity else ""),
        "config_path": args.config_path,
        "catch_radius_m": cfg.target_reach_distance,
        "episodes": args.episodes,
        "seed_base": args.seed_base,
        "git_commit": git_commit(),
        "capture_rate": aggregate["capture_rate"],
        "wall_time_sec": aggregate["wall_time_sec"],
    }, indent=2))

    print(f"\n=== {cell} ===")
    print(f"capture={aggregate['capture_rate']:.1%} crash={aggregate['crash_rate']:.1%} "
          f"timeout={aggregate['timeout_rate']:.1%} target_problem={aggregate['target_problem_rate']:.1%}")
    print(f"min_distance_mean={aggregate['min_distance_mean']:.2f}m "
          f"action_change={aggregate['mean_action_change_mean']:.3f} "
          f"time_to_capture={aggregate['time_to_capture_mean']:.1f}s")
    print(f"-> {out_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
