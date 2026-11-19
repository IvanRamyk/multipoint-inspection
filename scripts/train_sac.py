#!/usr/bin/env python3
"""Train SAC (stable-baselines3) on DroneChaseEnv — the off-policy model-free
arm of the comparison.

Why SAC. E6 ruled out six explanations for PPO's 3-10% and concluded that PPO
collapses to an open-loop near-constant action; E7 got PPO to ~26% only by
handing it the pursuit law as an explicit reward term, and with a variance band
(2-38%) wider than its own mean. Both of those are the known weak spots of an
ON-POLICY learner: each rollout is used once and discarded, so a rare catch
contributes to exactly one update, and nothing damps run-to-run divergence.

SAC differs in mechanism, not in degree:
  * off-policy with a replay buffer, so a rare catch is revisited hundreds of
    times instead of once;
  * a bootstrapped Q-function instead of Monte-Carlo returns, i.e. a different
    credit-assignment path for a reward that arrives ~500 steps late;
  * entropy-regularised with an auto-tuned temperature, which is the standard
    answer to the policy collapse E6 measured.

So until this runs, the honest scope of E6 is "model-based beats ON-POLICY
model-free here" — not "beats model-free". That is the gap this closes.

Everything else is deliberately identical to the PPO side: the same env, the
same shared eval harness and artifact layout, the same env_steps convention
(num_timesteps x action_repeat), and the same training-only reward wrappers,
imported from train_ppo rather than reimplemented.

    # fair arm — unchanged task and reward, directly comparable to E6's PPO
    ./venv/bin/python scripts/train_sac.py --seed 1 --total-steps 1000000

    # tuned arm — same knobs as E7's best PPO recipe
    ./venv/bin/python scripts/train_sac.py --seed 1 --vecnormalize --action-repeat 4 \
        --closing-speed-coef 1.0 --proximity-coef 200 --proximity-scale 1.0 \
        --config-path configs/target/chase_pursuit_big_nearspawn.yaml \
        --eval-config-path configs/target/chase_pursuit_big_v3.yaml
"""

from __future__ import annotations

import argparse
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import envs  # noqa: F401
from envs.core.config import EnvConfig
from scripts.ppo_vs_dreamer.artifact_io import (
    RunPaths, cpu_model, env_config_dict, git_commit, package_version,
    write_config_yaml, write_run_info,
)
# Reuse, never duplicate: the wrappers, the eval/artifact callback and the
# policy adapter are algo-agnostic and already proven on the PPO side.
from scripts.train_ppo import ArtifactCallback, build_sb3_callback, make_train_vecenv


def parse_args(argv: list[str]) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config-path", default="configs/target/chase_pursuit_big_v3.yaml")
    p.add_argument("--eval-config-path", default=None)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--total-steps", type=int, default=1_000_000)
    p.add_argument("--num-envs", type=int, default=4)
    p.add_argument("--learning-rate", type=float, default=3e-4)
    p.add_argument("--buffer-size", type=int, default=300_000)
    p.add_argument("--learning-starts", type=int, default=10_000)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--tau", type=float, default=0.005)
    p.add_argument("--gamma", type=float, default=0.99)
    p.add_argument("--train-freq", type=int, default=1)
    p.add_argument("--gradient-steps", type=int, default=1)
    p.add_argument("--ent-coef", default="auto")
    p.add_argument("--net-arch", default="256,256")
    # knobs shared with the PPO side (all default OFF -> fair arm)
    p.add_argument("--vecnormalize", action="store_true")
    p.add_argument("--action-repeat", type=int, default=1)
    p.add_argument("--closing-speed-coef", type=float, default=0.0)
    p.add_argument("--proximity-coef", type=float, default=0.0)
    p.add_argument("--proximity-scale", type=float, default=3.0)
    p.add_argument("--proximity-form", choices=["exp", "log"], default="exp")
    p.add_argument("--eval-frac", type=float, default=0.10)
    p.add_argument("--eval-episodes", type=int, default=100)
    p.add_argument("--checkpoint-frac", type=float, default=0.25)
    p.add_argument("--device", default="cpu")
    p.add_argument("--out-root", default="results/ppo_vs_dreamer/sac/runs")
    p.add_argument("--vecenv", choices=["subproc", "dummy"], default="subproc")
    # accepted for signature-compatibility with ArtifactCallback; unused by SAC
    p.add_argument("--n-steps", type=int, default=2048)
    return p.parse_args(argv)


def main() -> None:
    args = parse_args(sys.argv[1:])
    paths = RunPaths(algo="sac", seed=args.seed, root=Path(args.out_root))
    paths.make_dirs()

    env_config = EnvConfig.from_yaml(args.config_path)
    net_arch = [int(x) for x in args.net_arch.split(",")]
    start_time = datetime.now(timezone.utc)

    config: dict[str, Any] = {
        "algo": "sac",
        "seed": args.seed,
        "env": {
            "id": "DroneChase-sheeprl-v0",
            "config_path": args.config_path,
            "agent_hz": env_config.agent_hz,
            "max_episode_steps": env_config.max_episode_steps,
            "action_repeat": args.action_repeat,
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
            "cadence_frac_requested": args.eval_frac,
        },
        "checkpoint": {"cadence_frac_requested": args.checkpoint_frac},
        "algo_hyperparams": {
            "policy": "MultiInputPolicy",
            "net_arch": net_arch,
            "learning_rate": args.learning_rate,
            "buffer_size": args.buffer_size,
            "learning_starts": args.learning_starts,
            "batch_size": args.batch_size,
            "tau": args.tau,
            "gamma": args.gamma,
            "train_freq": args.train_freq,
            "gradient_steps": args.gradient_steps,
            "ent_coef": args.ent_coef,
            "vecnormalize": args.vecnormalize,
            "action_repeat": args.action_repeat,
            "closing_speed_coef": args.closing_speed_coef,
            "proximity_coef": args.proximity_coef,
            "proximity_scale": args.proximity_scale,
            "proximity_form": args.proximity_form,
            "device": args.device,
        },
    }
    write_config_yaml(paths, config)

    from stable_baselines3 import SAC
    from stable_baselines3.common.logger import configure

    vec_env = make_train_vecenv(
        args.config_path, args.seed, args.num_envs, args.vecenv,
        action_repeat=args.action_repeat, closing_speed_coef=args.closing_speed_coef,
        proximity_coef=args.proximity_coef, proximity_scale=args.proximity_scale,
        proximity_form=args.proximity_form, gamma=args.gamma,
    )
    vecnorm = None
    if args.vecnormalize:
        from stable_baselines3.common.vec_env import VecNormalize
        vec_env = VecNormalize(vec_env, norm_obs=True, norm_reward=True, clip_obs=10.0)
        vecnorm = vec_env

    model = SAC(
        "MultiInputPolicy", vec_env,
        learning_rate=args.learning_rate, buffer_size=args.buffer_size,
        learning_starts=args.learning_starts, batch_size=args.batch_size,
        tau=args.tau, gamma=args.gamma, train_freq=args.train_freq,
        gradient_steps=args.gradient_steps, ent_coef=args.ent_coef,
        policy_kwargs={"net_arch": net_arch},
        seed=args.seed, device=args.device, verbose=0,
    )
    model.set_logger(configure(str(paths.logs_dir), ["stdout", "csv"]))

    write_run_info(paths, {
        "algo": "sac", "algo_library": "stable-baselines3",
        "git_commit": git_commit(), "python_version": sys.version.split()[0],
        "pyflyt_version": package_version("PyFlyt"), "torch_version": package_version("torch"),
        "stable_baselines3_version": package_version("stable-baselines3"),
        "gymnasium_version": package_version("gymnasium"),
        "device": args.device, "cpu_model": cpu_model(), "num_envs": args.num_envs,
        "num_params": int(sum(p.numel() for p in model.policy.parameters())),
        "start_time_utc": start_time.isoformat(),
    })

    artifact_cb = ArtifactCallback(paths, args, config)
    artifact_cb.vecnorm = vecnorm
    sb3_callback = build_sb3_callback(artifact_cb)

    print(f"[train_sac] seed={args.seed} total_steps={args.total_steps} "
          f"num_envs={args.num_envs} -> {paths.run_dir}", flush=True)
    t0 = time.time()
    try:
        model.learn(total_timesteps=args.total_steps // max(1, args.action_repeat),
                    callback=sb3_callback, log_interval=10)
    finally:
        artifact_cb.final(model)
        vec_env.close()
        info = {"end_time_utc": datetime.now(timezone.utc).isoformat(),
                "wall_time_sec": round(time.time() - t0, 1)}
        prev = {}
        try:
            import json
            prev = json.loads(paths.run_info_path.read_text())
        except Exception:
            pass
        prev.update(info)
        write_run_info(paths, prev)
    print(f"[train_sac] done in {time.time() - t0:.0f}s -> {paths.run_dir}", flush=True)


if __name__ == "__main__":
    main()
