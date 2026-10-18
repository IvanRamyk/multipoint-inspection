#!/usr/bin/env python3
"""Train PPO (stable-baselines3) on DroneChaseEnv, artifacts identical in
shape to the DreamerV3 side (see scripts/ppo_vs_dreamer/artifact_io.py and
docs/reports/EXPERIMENTS.md entry E6).

SAME env, SAME config (configs/target/chase_pursuit_big_v3.yaml unless
overridden), SAME reward, SAME observation/action spaces as DreamerV3 — no
task simplifications. ``env_steps`` is counted identically to sheeprl's own
``policy_step``: cumulative env.step() calls summed across all parallel
envs x action_repeat (=1 here on both sides). SB3's ``model.num_timesteps``
already counts exactly this (+= n_envs per vectorized step call), so no
extra bookkeeping is needed.

Usage:
    ./venv/bin/python scripts/train_ppo.py --seed 1 --total-steps 2000000
    ./venv/bin/python scripts/train_ppo.py --seed 2 --total-steps 2000000 --num-envs 8
"""

from __future__ import annotations

import argparse
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import envs  # noqa: F401 — gymnasium registration (unused directly but keeps parity with sheeprl side)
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
    run_eval_set,
)


def parse_args(argv: list[str]) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config-path", default="configs/target/chase_pursuit_big_v3.yaml")
    p.add_argument("--eval-config-path", default=None,
                   help="Env config for the periodic held-out eval. Defaults to --config-path. "
                        "Set it DIFFERENT from --config-path to measure transfer, e.g. train on "
                        "chase_pursuit_big.yaml (v1) but score on _v3.yaml — which is exactly how "
                        "DreamerV3's v1-trained checkpoints were scored in backfill_dreamer_artifacts.py, "
                        "so the two curves stay comparable.")
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--total-steps", type=int, default=2_000_000)
    p.add_argument("--num-envs", type=int, default=8, help="Parallel envs (matches the S/fast DreamerV3 recipe's env.num_envs=8).")
    p.add_argument("--n-steps", type=int, default=2048, help="Rollout length per env before each PPO update.")
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--n-epochs", type=int, default=10)
    p.add_argument("--learning-rate", type=float, default=3e-4)
    p.add_argument("--gamma", type=float, default=0.99)
    p.add_argument("--gae-lambda", type=float, default=0.95)
    p.add_argument("--clip-range", type=float, default=0.2)
    p.add_argument("--ent-coef", type=float, default=0.0)
    p.add_argument("--vf-coef", type=float, default=0.5)
    p.add_argument("--max-grad-norm", type=float, default=0.5)
    p.add_argument("--use-sde", action="store_true",
                   help="Use generalized State-Dependent Exploration instead of independent "
                        "per-step Gaussian noise. E6 measured that PPO's deterministic action "
                        "barely changes between steps (~0.001 vs DreamerV3's 0.80), i.e. it "
                        "collapses to an open-loop drift; gSDE's temporally-correlated noise is "
                        "the direct test of whether uncorrelated exploration is the cause.")
    p.add_argument("--sde-sample-freq", type=int, default=-1,
                   help="Resample the gSDE noise matrix every N steps (-1 = once per rollout).")
    p.add_argument("--net-arch", default="256,256", help="Comma-separated hidden sizes, shared by pi and vf heads.")
    p.add_argument("--eval-frac", type=float, default=0.05, help="Run the fixed held-out eval every this fraction of total_steps.")
    p.add_argument("--eval-episodes", type=int, default=100)
    p.add_argument("--checkpoint-frac", type=float, default=0.10)
    p.add_argument("--device", default="cpu")
    p.add_argument("--out-root", default="results/ppo_vs_dreamer/runs")
    p.add_argument("--vecenv", choices=["subproc", "dummy"], default="subproc")
    return p.parse_args(argv)


def make_train_vecenv(config_path: str, seed: int, num_envs: int, vecenv: str):
    from stable_baselines3.common.monitor import Monitor
    from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv

    def _make(rank: int):
        def _init():
            env = build_chase_env(config_path)
            env = Monitor(env, info_keywords=("is_success",))
            return env
        return _init

    cls = SubprocVecEnv if vecenv == "subproc" else DummyVecEnv
    return cls([_make(i) for i in range(num_envs)])


class ArtifactCallback:
    """SB3 BaseCallback that writes train.csv / eval.csv / eval_episodes /
    checkpoints in lockstep with training, using the SAME eval_common harness
    DreamerV3's backfill and eval.py use."""

    def __init__(self, paths: RunPaths, args: argparse.Namespace, base_config: dict[str, Any]):
        self.paths = paths
        self.args = args
        self.eval_every = max(args.n_steps * args.num_envs, int(args.total_steps * args.eval_frac))
        self.checkpoint_every = max(args.n_steps * args.num_envs, int(args.total_steps * args.checkpoint_frac))
        self.train_writer = TrainMetricsWriter(paths.train_csv_path)
        self.eval_writer = EvalMetricsWriter(paths.eval_csv_path)
        self._episode_count = 0
        self._rollouts_seen = 0
        self._last_eval_at = 0
        self._last_ckpt_at = 0
        self._best_capture_rate = -1.0
        self._t0 = time.time()
        self._eval_env = build_chase_env(args.eval_config_path or args.config_path)

    # -- wiring into SB3's callback protocol, built as a closure-based
    # BaseCallback subclass at construction time (see build_sb3_callback) --

    def log_train_row(self, model) -> None:
        ep_buf = list(model.ep_info_buffer)
        row = {
            "env_steps": model.num_timesteps,
            "wall_time_sec": round(time.time() - self._t0, 3),
            "episodes": self._episode_count,
            "train_return_mean": float(np.mean([e["r"] for e in ep_buf])) if ep_buf else float("nan"),
            "train_episode_length_mean": float(np.mean([e["l"] for e in ep_buf])) if ep_buf else float("nan"),
            "train_capture_rate": float(np.mean([e["is_success"] for e in ep_buf])) if ep_buf else float("nan"),
        }
        nv = model.logger.name_to_value
        for key, col in [
            ("train/policy_gradient_loss", "algo_policy_loss"),
            ("train/value_loss", "algo_value_loss"),
            ("train/entropy_loss", "algo_entropy_loss"),
            ("train/approx_kl", "algo_approx_kl"),
            ("train/clip_fraction", "algo_clip_fraction"),
            ("train/explained_variance", "algo_explained_variance"),
        ]:
            if key in nv:
                row[col] = float(nv[key])
        self.train_writer.write_row(row)
        print(f"[train] env_steps={row['env_steps']:>9d}  episodes={row['episodes']:>5d}  "
              f"return={row['train_return_mean']:8.2f}  capture={row['train_capture_rate']:.2%}  "
              f"wall={row['wall_time_sec']:.0f}s", flush=True)

    def maybe_eval_and_checkpoint(self, model) -> None:
        ts = model.num_timesteps
        if ts - self._last_ckpt_at >= self.checkpoint_every:
            self._last_ckpt_at = ts
            self._save_checkpoint(model, f"step_{ts}")
        if ts - self._last_eval_at >= self.eval_every:
            self._last_eval_at = ts
            self._run_eval(model, ts)

    def final(self, model) -> None:
        self.log_train_row(model)
        self._save_checkpoint(model, "final")
        self._run_eval(model, model.num_timesteps, is_final=True)
        self._save_trajectories(model)
        self._eval_env.close()

    def _save_checkpoint(self, model, tag: str) -> None:
        model.save(str(self.paths.checkpoints_dir / tag))

    def _run_eval(self, model, ts: int, is_final: bool = False) -> None:
        policy = SB3Policy(model)
        t_eval0 = time.time()
        print(f"[eval] running {self.args.eval_episodes}-episode fixed eval @ env_steps={ts} ...", flush=True)
        aggregate, results = run_eval_set(self._eval_env, policy, episodes=self.args.eval_episodes)
        aggregate["env_steps"] = ts
        aggregate["wall_time_sec"] = round(time.time() - self._t0, 3)
        self.eval_writer.write_row(aggregate)
        write_eval_episodes_jsonl(self.paths.eval_episodes_path(ts), [r.to_dict() for r in results])
        print(f"[eval] env_steps={ts:>9d}  capture_rate={aggregate['capture_rate']:.2%}  "
              f"crash_rate={aggregate['crash_rate']:.2%}  timeout_rate={aggregate['timeout_rate']:.2%}  "
              f"took={time.time() - t_eval0:.0f}s", flush=True)
        if aggregate["capture_rate"] >= self._best_capture_rate:
            self._best_capture_rate = aggregate["capture_rate"]
            self._save_checkpoint(model, "best")

    def _save_trajectories(self, model) -> None:
        policy = SB3Policy(model)
        for i in range(TRAJECTORY_EPISODES_DEFAULT):
            seed = TRAJECTORY_SEED_BASE + i
            traj = collect_trajectory(self._eval_env, policy, seed=seed)
            save_trajectory_npz(self.paths.trajectories_dir / f"ep{i}.npz", traj)
        print(f"[trajectories] saved {TRAJECTORY_EPISODES_DEFAULT} episodes to {self.paths.trajectories_dir}", flush=True)


class SB3Policy:
    """Adapts an SB3 model to the eval_common.Policy interface (deterministic)."""

    def __init__(self, model) -> None:
        self.model = model

    def reset(self) -> None:
        pass  # PPO's MLP policy is stateless (no recurrent state to reset)

    def act(self, obs: dict[str, np.ndarray]) -> np.ndarray:
        action, _ = self.model.predict(obs, deterministic=True)
        return action


def build_sb3_callback(artifact_cb: ArtifactCallback):
    from stable_baselines3.common.callbacks import BaseCallback

    class _Callback(BaseCallback):
        def _on_step(self) -> bool:
            dones = self.locals.get("dones")
            if dones is not None:
                artifact_cb._episode_count += int(np.sum(dones))
            artifact_cb.maybe_eval_and_checkpoint(self.model)
            return True

        def _on_rollout_start(self) -> None:
            if artifact_cb._rollouts_seen > 0:
                artifact_cb.log_train_row(self.model)
            artifact_cb._rollouts_seen += 1

    return _Callback()


def main() -> None:
    args = parse_args(sys.argv[1:])
    paths = RunPaths(algo="ppo", seed=args.seed, root=Path(args.out_root))
    paths.make_dirs()

    env_config = EnvConfig.from_yaml(args.config_path)
    net_arch = [int(x) for x in args.net_arch.split(",")]

    start_time = datetime.now(timezone.utc)

    config = {
        "algo": "ppo",
        "seed": args.seed,
        "env": {
            "id": "DroneChase-sheeprl-v0",
            "config_path": args.config_path,
            "agent_hz": env_config.agent_hz,
            "max_episode_steps": env_config.max_episode_steps,
            "action_repeat": 1,
            "num_envs": args.num_envs,
            "observation_space": {"state": [15]},
            "action_space": {"shape": [3], "low": -1.0, "high": 1.0, "scale_mps": 5.0},
            "reward": env_config_dict(env_config),
        },
        "budget": {"total_env_steps": args.total_steps},
        "eval": {
            "episodes": args.eval_episodes,
            "config_path": args.eval_config_path or args.config_path,
            "seed_base": 100_000,
            "cadence_env_steps": max(args.n_steps * args.num_envs, int(args.total_steps * args.eval_frac)),
            "cadence_frac_requested": args.eval_frac,
        },
        "checkpoint": {
            "cadence_env_steps": max(args.n_steps * args.num_envs, int(args.total_steps * args.checkpoint_frac)),
            "cadence_frac_requested": args.checkpoint_frac,
        },
        "algo_hyperparams": {
            "policy": "MultiInputPolicy",
            "net_arch": {"pi": net_arch, "vf": net_arch},
            "n_steps": args.n_steps,
            "batch_size": args.batch_size,
            "n_epochs": args.n_epochs,
            "learning_rate": args.learning_rate,
            "gamma": args.gamma,
            "gae_lambda": args.gae_lambda,
            "clip_range": args.clip_range,
            "ent_coef": args.ent_coef,
            "vf_coef": args.vf_coef,
            "max_grad_norm": args.max_grad_norm,
            "use_sde": args.use_sde,
            "sde_sample_freq": args.sde_sample_freq,
            "device": args.device,
        },
    }
    write_config_yaml(paths, config)

    from stable_baselines3 import PPO
    from stable_baselines3.common.logger import configure

    vec_env = make_train_vecenv(args.config_path, args.seed, args.num_envs, args.vecenv)

    model = PPO(
        "MultiInputPolicy",
        vec_env,
        learning_rate=args.learning_rate,
        n_steps=args.n_steps,
        batch_size=args.batch_size,
        n_epochs=args.n_epochs,
        gamma=args.gamma,
        gae_lambda=args.gae_lambda,
        clip_range=args.clip_range,
        ent_coef=args.ent_coef,
        vf_coef=args.vf_coef,
        max_grad_norm=args.max_grad_norm,
        use_sde=args.use_sde,
        sde_sample_freq=args.sde_sample_freq,
        policy_kwargs={"net_arch": {"pi": net_arch, "vf": net_arch}},
        seed=args.seed,
        device=args.device,
        verbose=0,
    )
    model.set_logger(configure(str(paths.logs_dir), ["stdout", "csv", "tensorboard"]))

    num_params = sum(p.numel() for p in model.policy.parameters())

    run_info = {
        "algo": "ppo",
        "algo_library": "stable-baselines3",
        "git_commit": git_commit(),
        "python_version": sys.version.split()[0],
        "pyflyt_version": package_version("PyFlyt"),
        "torch_version": package_version("torch"),
        "stable_baselines3_version": package_version("stable-baselines3"),
        "gymnasium_version": package_version("gymnasium"),
        "device": args.device,
        "cpu_model": cpu_model(),
        "num_envs": args.num_envs,
        "num_params": int(num_params),
        "start_time_utc": start_time.isoformat(),
    }
    write_run_info(paths, run_info)

    artifact_cb = ArtifactCallback(paths, args, config)
    sb3_callback = build_sb3_callback(artifact_cb)

    print(f"[train_ppo] seed={args.seed} total_steps={args.total_steps} num_envs={args.num_envs} "
          f"n_steps={args.n_steps} -> {paths.run_dir}", flush=True)
    t_start = time.time()
    try:
        model.learn(total_timesteps=args.total_steps, callback=sb3_callback)
    finally:
        artifact_cb.final(model)
        vec_env.close()
        end_time = datetime.now(timezone.utc)
        run_info["end_time_utc"] = end_time.isoformat()
        run_info["wall_time_sec"] = round(time.time() - t_start, 1)
        write_run_info(paths, run_info)
    print(f"[train_ppo] done. wall_time={time.time() - t_start:.0f}s  artifacts -> {paths.run_dir}", flush=True)


if __name__ == "__main__":
    main()
