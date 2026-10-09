#!/usr/bin/env python3
"""Backfill DreamerV3's chase-big training run into the SAME artifact shape
PPO uses (scripts/ppo_vs_dreamer/artifact_io.py), so one analysis script can
read both. See docs/reports/EXPERIMENTS.md entry E6 for the full writeup.

IMPORTANT ASYMMETRY (disclosed, not hidden): DreamerV3's 99.3% result was NOT
a single from-scratch run on configs/target/chase_pursuit_big_v3.yaml. It is
the endpoint of a real curriculum-warm-start LINEAGE across four separate
sheeprl runs and THREE different (closely related) env configs:

  1. ABLATION-big-S-s1   chase_pursuit_big.yaml     (v1)  steps      0 ->  84,000  FROM SCRATCH
  2. PUSH99-S-resume     chase_pursuit_big_v2.yaml  (v2)  steps  84,000 -> 138,000  resumed from (1)
  3. CONT-S-resume       chase_pursuit_big_v2.yaml  (v2)  steps 114,000 -> 308,000  resumed from (2)*
  4. CRASH-S-v3          chase_pursuit_big_v3.yaml  (v3)  steps 290,000 -> 334,000  resumed from (3)

  (*sheeprl's own policy_step counter continues across `checkpoint.resume_from`,
  so segment step ranges legitimately overlap at the resume points — segment 3
  was launched from segment 2's ckpt_114000 but segment 2's OWN tfevents run to
  138,000; both are kept, see stitch_train_csv.)

Only segment 4 trained on the LITERAL config PPO trains on. This script:
  - stitches all 4 segments' tfevents into ONE train.csv (env_steps continues
    correctly across resumes; wall_time_sec sums each segment's OWN elapsed
    training time and drops the multi-day idle gaps between launches);
  - tags every row with algo_run_id / algo_config_path so the lineage is
    visible in the data, not just prose;
  - runs the SAME shared eval harness (scripts/ppo_vs_dreamer/eval_common.py)
    PPO uses, on the SAME fixed 100-episode set, always against the FINAL
    v3 config — for every selected checkpoint regardless of which segment
    (i.e. which config) it was trained under. This answers "how good is this
    policy AT the actual target task at cumulative env_steps N", which is the
    fair, literal x-axis match to PPO's from-scratch curve.

Single seed (seed=1) — this is the one lineage that reached the historical
99.3% result; there was no budget in this backfill to run fresh multi-seed
DreamerV3 training (see docs/reports/EXPERIMENTS.md E6 "Discrepancies").

Usage:
    ./venv/bin/python scripts/backfill_dreamer_artifacts.py
    ./venv/bin/python scripts/backfill_dreamer_artifacts.py --eval-points 20 --eval-episodes 100
"""

from __future__ import annotations

import argparse
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import envs  # noqa: F401
from envs.core.config import EnvConfig
from scripts.ppo_vs_dreamer.artifact_io import (
    EvalMetricsWriter,
    RunPaths,
    TrainMetricsWriter,
    cpu_model,
    env_config_dict,
    git_commit,
    package_version,
    save_trajectory_npz,
    write_config_yaml,
    write_eval_episodes_jsonl,
    write_run_info,
)
from scripts.ppo_vs_dreamer.eval_common import (
    TRAJECTORY_EPISODES_DEFAULT,
    TRAJECTORY_SEED_BASE,
    build_chase_env,
    collect_trajectory,
    load_dreamer_policy,
    run_eval_set,
)

FINAL_CONFIG = "configs/target/chase_pursuit_big_v3.yaml"
LOGS_ROOT = PROJECT_ROOT / "logs/runs/dreamer_v3/DroneChase-sheeprl-v0"


@dataclass
class Segment:
    run_id: str
    dir_name: str
    config_path: str
    note: str

    @property
    def run_dir(self) -> Path:
        return LOGS_ROOT / self.dir_name / "version_0"


# The real winning lineage (seed=1 throughout), reconstructed from
# experiments/campaigns/2026-09-chase-big/{runs.jsonl,journal.md}. See module
# docstring for the step ranges each segment's OWN tfevents cover.
LINEAGE = [
    Segment("ABLATION-big-S-s1", "2026-09-03_09-01-59_dreamer_v3_DroneChase-sheeprl-v0_1",
            "configs/target/chase_pursuit_big.yaml", "S model, fresh start"),
    Segment("PUSH99-S-resume", "2026-09-06_20-16-13_dreamer_v3_DroneChase-sheeprl-v0_1",
            "configs/target/chase_pursuit_big_v2.yaml", "resumed from ABLATION ckpt_84000"),
    Segment("CONT-S-resume", "2026-09-07_18-58-57_dreamer_v3_DroneChase-sheeprl-v0_1",
            "configs/target/chase_pursuit_big_v2.yaml", "resumed from PUSH99 ckpt_114000"),
    Segment("CRASH-S-v3", "2026-09-09_12-18-20_dreamer_v3_DroneChase-sheeprl-v0_1",
            "configs/target/chase_pursuit_big_v3.yaml", "resumed from CONT ckpt_290000 — THE comparable phase"),
]

TRAIN_TAGS = {
    "Rewards/rew_avg": "train_return_mean",
    "Game/ep_len_avg": "train_episode_length_mean",
    "Loss/world_model_loss": "algo_world_model_loss",
    "Loss/policy_loss": "algo_actor_loss",
    "Loss/value_loss": "algo_critic_loss",
    "State/kl": "algo_kl",
}


def read_scalars(run_dir: Path, tag: str) -> list[tuple[int, float, float]]:
    """Returns (step, wall_time_unix, value) triples for one scalar tag."""
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

    ea = EventAccumulator(str(run_dir), size_guidance={"scalars": 0})
    ea.Reload()
    if tag not in ea.Tags().get("scalars", []):
        return []
    return [(e.step, e.wall_time, e.value) for e in ea.Scalars(tag)]


def stitch_train_csv(writer: TrainMetricsWriter) -> None:
    """Concatenate all 4 segments' tfevents into one train.csv, excluding the
    multi-day idle gaps between when one rung ended and the next was launched
    (only each segment's OWN elapsed training time counts toward wall_time_sec)."""
    cumulative_wall = 0.0
    for seg in LINEAGE:
        per_step: dict[int, dict[str, Any]] = {}
        for tag, col in TRAIN_TAGS.items():
            for step, wall, value in read_scalars(seg.run_dir, tag):
                per_step.setdefault(step, {})[col] = value
                per_step[step]["_wall"] = wall
        if not per_step:
            print(f"[backfill] WARNING: no tfevents scalars found for {seg.run_id} ({seg.run_dir})")
            continue
        steps_sorted = sorted(per_step)
        seg_start_wall = per_step[steps_sorted[0]]["_wall"]
        seg_duration = per_step[steps_sorted[-1]]["_wall"] - seg_start_wall
        for step in steps_sorted:
            row = dict(per_step[step])
            local_wall = row.pop("_wall") - seg_start_wall
            row["env_steps"] = step
            row["wall_time_sec"] = round(cumulative_wall + local_wall, 1)
            row["algo_run_id"] = seg.run_id
            row["algo_config_path"] = seg.config_path
            # Not available from sheeprl's TensorBoard logging (see AGENTS.md:
            # "Success rate is NOT in TensorBoard") — left blank, documented.
            row["episodes"] = ""
            row["train_capture_rate"] = ""
            writer.write_row(row)
        cumulative_wall += seg_duration
        print(f"[backfill] {seg.run_id}: {len(steps_sorted)} rows, "
              f"steps {steps_sorted[0]}..{steps_sorted[-1]}, "
              f"segment duration {seg_duration/60:.1f} min (cumulative {cumulative_wall/60:.1f} min)")


def list_checkpoints(seg: Segment) -> list[int]:
    ckpt_dir = seg.run_dir / "checkpoint"
    if not ckpt_dir.exists():
        return []
    steps = []
    for p in ckpt_dir.glob("ckpt_*_0.ckpt"):
        try:
            steps.append(int(p.stem.split("_")[1]))
        except (IndexError, ValueError):
            continue
    return sorted(steps)


def pick_eval_checkpoints(n_points_pre_final: int) -> list[tuple[Segment, int]]:
    """ALL of the final (v3) segment's checkpoints (the comparable phase) +
    an even subsample across the earlier curriculum segments (context)."""
    picks: list[tuple[Segment, int]] = []
    final_seg = LINEAGE[-1]
    for step in list_checkpoints(final_seg):
        picks.append((final_seg, step))

    pre_segments = LINEAGE[:-1]
    all_pre = [(seg, step) for seg in pre_segments for step in list_checkpoints(seg)]
    all_pre.sort(key=lambda x: x[1])
    if len(all_pre) > n_points_pre_final:
        idx = np.linspace(0, len(all_pre) - 1, n_points_pre_final).round().astype(int)
        idx = sorted(set(idx.tolist()))
        all_pre = [all_pre[i] for i in idx]
    picks = all_pre + picks
    return picks


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--eval-episodes", type=int, default=100)
    ap.add_argument("--pre-final-eval-points", type=int, default=14,
                     help="How many evenly-spaced checkpoints to evaluate from the 3 pre-v3 segments "
                          "(the final v3 segment's checkpoints are ALL evaluated, ~22 of them).")
    ap.add_argument("--seed", type=int, default=1)
    args = ap.parse_args()

    paths = RunPaths(algo="dreamer_v3", seed=args.seed)
    paths.make_dirs()

    env_config = EnvConfig.from_yaml(FINAL_CONFIG)

    # -- config.yaml --------------------------------------------------
    config = {
        "algo": "dreamer_v3",
        "seed": args.seed,
        "note": "BACKFILLED from a historical curriculum-warm-start lineage — see module docstring "
                "of backfill_dreamer_artifacts.py and docs/reports/EXPERIMENTS.md entry E6.",
        "env": {
            "id": "DroneChase-sheeprl-v0",
            "config_path": FINAL_CONFIG,
            "agent_hz": env_config.agent_hz,
            "max_episode_steps": env_config.max_episode_steps,
            "action_repeat": 1,
            "num_envs": 8,
            "observation_space": {"state": [15]},
            "action_space": {"shape": [3], "low": -1.0, "high": 1.0, "scale_mps": 5.0},
            "reward": env_config_dict(env_config),
        },
        "budget": {"total_env_steps": max(list_checkpoints(LINEAGE[-1]))},
        "eval": {"episodes": args.eval_episodes, "seed_base": 100_000},
        "lineage": [
            {"run_id": s.run_id, "config_path": s.config_path, "note": s.note,
             "checkpoint_steps_available": list_checkpoints(s)}
            for s in LINEAGE
        ],
        "algo_hyperparams": {"model_size": "S", "framework": "sheeprl", "algo": "dreamer_v3",
                              "note": "see logs/runs/.../version_0/config.yaml of each lineage segment for full Hydra config"},
    }
    write_config_yaml(paths, config)

    # -- run_info.json --------------------------------------------------
    total_wall = 0.0
    for seg in LINEAGE:
        steps = list_checkpoints(seg)
        if not steps:
            continue
        scal = read_scalars(seg.run_dir, "Rewards/rew_avg")
        if scal:
            total_wall += scal[-1][1] - scal[0][1]
    run_info = {
        "algo": "dreamer_v3",
        "algo_library": "sheeprl",
        "sheeprl_version": package_version("sheeprl"),
        "git_commit_at_backfill_time": git_commit(),
        "git_commit_note": "historical training predates this backfill script; original per-run commit not captured",
        "python_version": sys.version.split()[0],
        "pyflyt_version": package_version("PyFlyt"),
        "torch_version": package_version("torch"),
        "gymnasium_version": package_version("gymnasium"),
        "device": "cuda (vast.ai remote GPU; exact model not captured historically)",
        "cpu_model_backfill_host": cpu_model(),
        "num_envs": 8,
        "wall_time_sec_sum_of_segments": round(total_wall, 1),
        "wall_time_note": "sum of each lineage segment's OWN elapsed training time; excludes "
                           "multi-day idle gaps between when one rung ended and the next was launched",
        "lineage_run_ids": [s.run_id for s in LINEAGE],
    }
    write_run_info(paths, run_info)

    # -- train.csv --------------------------------------------------
    train_writer = TrainMetricsWriter(paths.train_csv_path)
    stitch_train_csv(train_writer)

    # -- eval.csv + eval_episodes --------------------------------------------------
    eval_writer = EvalMetricsWriter(paths.eval_csv_path)
    picks = pick_eval_checkpoints(args.pre_final_eval_points)
    print(f"[backfill] evaluating {len(picks)} checkpoints on {FINAL_CONFIG} "
          f"({args.eval_episodes} episodes each)...")

    eval_env = build_chase_env(FINAL_CONFIG)
    best_capture_rate = -1.0
    best_step = None
    t0 = time.time()
    for i, (seg, step) in enumerate(picks):
        ckpt_path = seg.run_dir / "checkpoint" / f"ckpt_{step}_0.ckpt"
        run_cfg_path = seg.run_dir / "config.yaml"
        print(f"[backfill] ({i+1}/{len(picks)}) {seg.run_id} step={step} ...", flush=True)
        policy = load_dreamer_policy(str(ckpt_path), str(run_cfg_path))
        aggregate, results = run_eval_set(eval_env, policy, episodes=args.eval_episodes)
        aggregate["env_steps"] = step
        aggregate["wall_time_sec"] = round(time.time() - t0, 1)
        eval_writer.write_row(aggregate)
        write_eval_episodes_jsonl(paths.eval_episodes_path(step), [r.to_dict() for r in results])
        print(f"[backfill]   -> capture_rate={aggregate['capture_rate']:.2%}  "
              f"crash_rate={aggregate['crash_rate']:.2%}  ({seg.config_path})", flush=True)
        if aggregate["capture_rate"] >= best_capture_rate:
            best_capture_rate = aggregate["capture_rate"]
            best_step = (seg, step)
        # Symlink every evaluated checkpoint into the shared layout.
        link = paths.checkpoints_dir / f"step_{step}.ckpt"
        if not link.exists():
            link.symlink_to(ckpt_path.resolve())

    # -- checkpoints/: final + best --------------------------------------------------
    final_seg = LINEAGE[-1]
    final_step = max(list_checkpoints(final_seg))
    final_ckpt = final_seg.run_dir / "checkpoint" / f"ckpt_{final_step}_0.ckpt"
    final_link = paths.checkpoints_dir / "final.ckpt"
    if not final_link.exists():
        final_link.symlink_to(final_ckpt.resolve())
    if best_step is not None:
        best_seg, best_step_n = best_step
        best_ckpt = best_seg.run_dir / "checkpoint" / f"ckpt_{best_step_n}_0.ckpt"
        best_link = paths.checkpoints_dir / "best.ckpt"
        if not best_link.exists():
            best_link.symlink_to(best_ckpt.resolve())
        print(f"[backfill] best checkpoint (by our own eval sweep): {best_seg.run_id} "
              f"step={best_step_n} capture_rate={best_capture_rate:.2%}")

    # -- trajectories/ from the FINAL checkpoint --------------------------------------------------
    final_policy = load_dreamer_policy(str(final_ckpt), str(final_seg.run_dir / "config.yaml"))
    for i in range(TRAJECTORY_EPISODES_DEFAULT):
        seed = TRAJECTORY_SEED_BASE + i
        traj = collect_trajectory(eval_env, final_policy, seed=seed)
        save_trajectory_npz(paths.trajectories_dir / f"ep{i}.npz", traj)
    print(f"[backfill] saved {TRAJECTORY_EPISODES_DEFAULT} trajectories from final ckpt_{final_step}")

    eval_env.close()
    print(f"[backfill] done -> {paths.run_dir}")


if __name__ == "__main__":
    main()
