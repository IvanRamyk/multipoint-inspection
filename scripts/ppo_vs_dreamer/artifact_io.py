"""Shared run-artifact layout for the PPO vs DreamerV3 comparison.

Both algorithms write into the SAME directory shape so one analysis script
(scripts/analysis/ppo_vs_dreamer_analysis.py) can read either:

    results/ppo_vs_dreamer/runs/{algo}/{seed}/
        config.yaml             full hyperparams + env + reward + spaces + budget + seed
        run_info.json           git commit, versions, hardware, timing, param count
        metrics/train.csv       one row per training log interval
        metrics/eval.csv        one row per periodic held-out eval (fixed 100-episode set)
        eval_episodes/step_{N}.jsonl   per-episode outcome for the eval at env_steps=N
        checkpoints/            final.*, best.*, step_{N}.*
        trajectories/           5 fixed episodes of the FINAL checkpoint, one .npz each
        logs/                   stdout/stderr + tensorboard (supplementary, not read by analysis)

``env_steps`` is the single fair x-axis: cumulative environment steps summed
across ALL parallel envs and action-repeat, counted identically for both
algorithms (see train_ppo.py / backfill_dreamer_artifacts.py — both derive it
the same way sheeprl's own ``policy_step`` does: += num_envs * action_repeat
per interaction, action_repeat=1 for this task on both sides).
"""

from __future__ import annotations

import csv
import json
import platform
import subprocess
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import yaml

RESULTS_ROOT = Path("results/ppo_vs_dreamer/runs")

# Columns every algo's train.csv must have (algo-specific losses are added on
# top with an `algo_` prefix; pandas / csv.DictWriter tolerate differing
# extra columns across the two algos' files, restcolumns filled blank).
TRAIN_CORE_COLUMNS = [
    "env_steps",
    "wall_time_sec",
    "episodes",
    "train_return_mean",
    "train_episode_length_mean",
    "train_capture_rate",
]

EVAL_COLUMNS = [
    "env_steps",
    "wall_time_sec",
    "episodes",
    "capture_rate",
    "time_to_capture_mean",
    "crash_rate",
    "out_of_bounds_rate",
    "target_problem_rate",
    "timeout_rate",
    "min_distance_mean",
    "return_mean",
    "mean_action_change_mean",
]


@dataclass
class RunPaths:
    algo: str
    seed: int
    root: Path = field(default=RESULTS_ROOT)

    def __post_init__(self) -> None:
        self.run_dir = self.root / self.algo / str(self.seed)
        self.metrics_dir = self.run_dir / "metrics"
        self.eval_episodes_dir = self.run_dir / "eval_episodes"
        self.checkpoints_dir = self.run_dir / "checkpoints"
        self.trajectories_dir = self.run_dir / "trajectories"
        self.logs_dir = self.run_dir / "logs"

    def make_dirs(self) -> None:
        for d in (self.run_dir, self.metrics_dir, self.eval_episodes_dir,
                  self.checkpoints_dir, self.trajectories_dir, self.logs_dir):
            d.mkdir(parents=True, exist_ok=True)

    @property
    def config_path(self) -> Path:
        return self.run_dir / "config.yaml"

    @property
    def run_info_path(self) -> Path:
        return self.run_dir / "run_info.json"

    @property
    def train_csv_path(self) -> Path:
        return self.metrics_dir / "train.csv"

    @property
    def eval_csv_path(self) -> Path:
        return self.metrics_dir / "eval.csv"

    def eval_episodes_path(self, env_steps: int) -> Path:
        return self.eval_episodes_dir / f"step_{env_steps}.jsonl"


def git_commit() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=Path(__file__).resolve().parents[2]
        ).decode().strip()
    except Exception:
        return "unknown"


def package_version(name: str) -> str:
    try:
        import importlib.metadata as md
        return md.version(name)
    except Exception:
        try:
            mod = __import__(name)
            return getattr(mod, "__version__", "unknown")
        except Exception:
            return "not-installed"


def cpu_model() -> str:
    try:
        if sys.platform == "darwin":
            return subprocess.check_output(
                ["sysctl", "-n", "machdep.cpu.brand_string"]
            ).decode().strip()
        return platform.processor() or platform.machine()
    except Exception:
        return platform.machine()


def write_config_yaml(paths: RunPaths, config: dict[str, Any]) -> None:
    paths.config_path.write_text(yaml.safe_dump(config, sort_keys=False))


def write_run_info(paths: RunPaths, info: dict[str, Any]) -> None:
    paths.run_info_path.write_text(json.dumps(info, indent=2) + "\n")


def env_config_dict(env_config) -> dict[str, Any]:
    """Dump the shared EnvConfig dataclass — identical for both algos."""
    return asdict(env_config)


class TrainMetricsWriter:
    """Appends rows to metrics/train.csv, unioning columns across calls."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self._fieldnames: list[str] | None = None
        if self.path.exists():
            with open(self.path, newline="") as f:
                reader = csv.reader(f)
                header = next(reader, None)
                if header:
                    self._fieldnames = header

    def write_row(self, row: dict[str, Any]) -> None:
        new_fields = list(row.keys())
        if self._fieldnames is None:
            self._fieldnames = new_fields
            with open(self.path, "w", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=self._fieldnames)
                writer.writeheader()
                writer.writerow(row)
            return
        # Union any new algo-specific columns onto the header (rewrite if grown).
        missing = [k for k in new_fields if k not in self._fieldnames]
        if missing:
            self._fieldnames = self._fieldnames + missing
            self._rewrite_header()
        with open(self.path, "a", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=self._fieldnames)
            writer.writerow(row)

    def _rewrite_header(self) -> None:
        if not self.path.exists():
            return
        with open(self.path, newline="") as f:
            rows = list(csv.DictReader(f))
        with open(self.path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=self._fieldnames)
            writer.writeheader()
            for r in rows:
                writer.writerow(r)


class EvalMetricsWriter:
    """Appends rows to metrics/eval.csv with the fixed EVAL_COLUMNS schema."""

    def __init__(self, path: Path) -> None:
        self.path = path
        if not self.path.exists():
            with open(self.path, "w", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=EVAL_COLUMNS)
                writer.writeheader()

    def write_row(self, row: dict[str, Any]) -> None:
        with open(self.path, "a", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=EVAL_COLUMNS)
            writer.writerow({k: row.get(k, "") for k in EVAL_COLUMNS})


def write_eval_episodes_jsonl(path: Path, episodes: list[dict[str, Any]]) -> None:
    with open(path, "w") as f:
        for ep in episodes:
            f.write(json.dumps(ep) + "\n")


def save_trajectory_npz(path: Path, traj: dict[str, Any]) -> None:
    import numpy as np
    np.savez_compressed(path, **traj)
