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
    PPOPolicy,
    build_chase_env,
    collect_trajectory,
    run_eval_set,
)


class ActionRepeatWrapper:
    """Hold each action for `repeat` consecutive env steps.

    Two effects, both aimed at the E6 finding that PPO collapses to an
    open-loop near-constant action: a held command produces actual
    DISPLACEMENT instead of the jitter that white per-step noise produces
    under a PID-damped 30 Hz velocity controller, and the decision horizon
    shrinks by `repeat` (2500 env steps -> 625 decisions at repeat=4).

    env_steps accounting: one agent decision == `repeat` env.step() calls, so
    the caller must scale SB3's num_timesteps by `repeat` to stay on the
    shared env_steps axis (see ArtifactCallback.env_steps).
    """

    def __init__(self, env, repeat: int) -> None:
        import gymnasium as gym
        self._gym = gym
        self.env = env
        self.repeat = int(repeat)
        self.observation_space = env.observation_space
        self.action_space = env.action_space
        self.metadata = getattr(env, "metadata", {})
        self.spec = getattr(env, "spec", None)

    def __getattr__(self, name):
        return getattr(self.__dict__["env"], name)

    @property
    def unwrapped(self):
        return self.env.unwrapped

    def reset(self, **kwargs):
        return self.env.reset(**kwargs)

    def step(self, action):
        total_reward = 0.0
        terminated = truncated = False
        obs = info = None
        for _ in range(self.repeat):
            obs, reward, terminated, truncated, info = self.env.step(action)
            total_reward += float(reward)
            if terminated or truncated:
                break
        return obs, total_reward, terminated, truncated, info

    def close(self):
        return self.env.close()


class ClosingSpeedRewardWrapper:
    """Add a dense closing-speed term: coef * dot(v_pursuer, unit_vector_to_target).

    This directly rewards the steering law PPO could not discover by sampling
    (E6: six ablations). It CHANGES THE REWARD, so any run using it is a
    separately-labelled result and is NOT comparable to the E6 headline
    numbers. Deliberately applied to the TRAINING env only — the eval env
    always scores the true task reward, so eval.csv stays comparable.
    """

    def __init__(self, env, coef: float) -> None:
        self.env = env
        self.coef = float(coef)
        self.observation_space = env.observation_space
        self.action_space = env.action_space
        self.metadata = getattr(env, "metadata", {})
        self.spec = getattr(env, "spec", None)

    def __getattr__(self, name):
        return getattr(self.__dict__["env"], name)

    @property
    def unwrapped(self):
        return self.env.unwrapped

    def reset(self, **kwargs):
        return self.env.reset(**kwargs)

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        base = self.env.unwrapped
        drone = base.backend.get_drone_state()
        target = base.backend.get_target_state()
        rel = target.position - drone.position
        dist = float(np.linalg.norm(rel))
        if dist > 1e-6:
            closing = float(np.dot(drone.velocity, rel / dist))
            reward = float(reward) + self.coef * closing
        return obs, reward, terminated, truncated, info

    def close(self):
        return self.env.close()


class ProximityPotentialWrapper:
    """Potential-based shaping whose potential is STEEP near contact.

    The env's built-in `reward_shaping` is linear in distance, so closing from
    5 m to 1.2 m is worth exactly as much as closing from 50 m to 46.2 m — the
    final metres carry no extra gradient. That is precisely where every PPO
    recipe stalls: min_distance falls to 3.5-8 m and then capture_rate stops
    rising (E4/E5/E6).

    Phi(s) = coef * exp(-dist / scale) concentrates the gradient in the last
    few metres. Applied as potential-based shaping,

        r += gamma * Phi(s') - Phi(s)

    it telescopes over an episode to gamma-discounted endpoint terms, so —
    unlike a flat per-step proximity bonus — it CANNOT be farmed by hovering
    just outside the catch radius, and it leaves the optimal policy unchanged
    (Ng et al., 1999). Training env only; eval always scores the true reward.
    """

    def __init__(self, env, coef: float, scale: float, gamma: float, form: str = "exp") -> None:
        self.env = env
        self.coef = float(coef)
        self.scale = max(1e-6, float(scale))
        self.gamma = float(gamma)
        # "exp": Phi = coef * exp(-d/scale). |dPhi/dd| is MAXIMAL at contact.
        # "log": Phi = -coef * ln(d + scale). |dPhi/dd| = coef/(d+scale), i.e.
        #        multi-scale -- gentle at 50 m, ~30x stronger at 1.2 m -- without
        #        any hand-set threshold. (A Gaussian exp(-d^2/2s^2) was rejected:
        #        its derivative -(d/s^2)exp(...) VANISHES at d=0, concentrating
        #        gradient at d=s and leaving the final metres flat, which is the
        #        opposite of what the terminal-precision stall needs.)
        self.form = form
        self.observation_space = env.observation_space
        self.action_space = env.action_space
        self.metadata = getattr(env, "metadata", {})
        self.spec = getattr(env, "spec", None)
        self._prev_phi = 0.0

    def __getattr__(self, name):
        return getattr(self.__dict__["env"], name)

    @property
    def unwrapped(self):
        return self.env.unwrapped

    def _phi(self) -> float:
        base = self.env.unwrapped
        d = base.backend.get_drone_state().position
        t = base.backend.get_target_state().position
        dist = float(np.linalg.norm(t - d))
        if self.form == "log":
            return -self.coef * float(np.log(dist + self.scale))
        return self.coef * float(np.exp(-dist / self.scale))

    def reset(self, **kwargs):
        out = self.env.reset(**kwargs)
        self._prev_phi = self._phi()
        return out

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        phi = self._phi()
        # Terminal states have Phi == 0 by convention, otherwise the telescoping
        # guarantee breaks and the agent can gain reward by ending the episode.
        reward = float(reward) + (0.0 if terminated else self.gamma * phi) - self._prev_phi
        self._prev_phi = phi
        return obs, reward, terminated, truncated, info

    def close(self):
        return self.env.close()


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
    p.add_argument("--lr-schedule", choices=["constant","linear"], default="constant",
                   help="linear decays the LR to 0 over training — standard PPO practice and "
                        "absent from every run so far.")
    p.add_argument("--target-kl", type=float, default=None,
                   help="Early-stop an update once mean KL exceeds this, guarding against the "
                        "destructive large steps that 256 minibatches x 10 epochs invite.")
    p.add_argument("--vecnormalize", action="store_true",
                   help="Running-mean/std normalisation of observations AND rewards (SB3 "
                        "VecNormalize). The raw obs mixes absolute positions up to +-55 m with "
                        "velocities, and rewards span -1000..+300; standard practice for PPO on "
                        "continuous control and absent from the E6 baseline. Eval reuses the "
                        "training statistics (never updates them).")
    p.add_argument("--action-repeat", type=int, default=1,
                   help="Hold each action for N env steps. env_steps stays on the shared axis "
                        "(num_timesteps x N); the eval env uses the same N so the policy is "
                        "scored at the control rate it trained at.")
    p.add_argument("--proximity-coef", type=float, default=0.0,
                   help="Coefficient of the steep proximity POTENTIAL (training env only). "
                        "Potential-based, so it cannot be farmed by hovering and does not change "
                        "the optimal policy; it only concentrates gradient in the final metres, "
                        "where the env's linear reward_shaping provides none.")
    p.add_argument("--proximity-scale", type=float, default=3.0,
                   help="Length scale (m) of the proximity potential exp(-dist/scale). Smaller = "
                        "gradient concentrated harder on the last metres.")
    p.add_argument("--proximity-form", choices=["exp","log"], default="exp",
                   help="Shape of the proximity potential. exp: coef*exp(-d/scale), gradient "
                        "maximal at contact. log: -coef*ln(d+scale), multi-scale (gentle far, "
                        "~30x stronger at 1.2 m) with no hand-set threshold.")
    p.add_argument("--closing-speed-coef", type=float, default=0.0,
                   help="Dense closing-speed reward coefficient, TRAINING env only. Non-zero "
                        "CHANGES THE REWARD -> separately-labelled result, not comparable to the "
                        "E6 headline. Eval always scores the true task reward.")
    p.add_argument("--net-arch", default="256,256", help="Comma-separated hidden sizes, shared by pi and vf heads.")
    # --- memory: the controls that separate "model-based" from "has memory" ---
    # DreamerV3 carries a recurrent latent state; the PPO baseline above is
    # feed-forward. So any DreamerV3 advantage under noisy or partial
    # observation is confounded: it could be bought by recurrence alone rather
    # than by learning a world model. These two flags are the cheap controls.
    # Both default to OFF so the whole existing result set stays unchanged.
    p.add_argument("--frame-stack", type=int, default=1,
                    help="Stack the last N observations (SB3 VecFrameStack). Gives a "
                         "feed-forward policy a finite memory window -- enough to "
                         "average over observation noise or to infer target velocity "
                         "from positions -- with no change of algorithm. Applied AFTER "
                         "VecNormalize so obs_rms stays shaped like the raw obs.")
    p.add_argument("--recurrent", action="store_true",
                    help="Train sb3_contrib RecurrentPPO (LSTM) instead of PPO. The "
                         "architectural control: unbounded memory, still model-free.")
    p.add_argument("--lstm-hidden-size", type=int, default=256,
                    help="--recurrent only. 256 keeps the LSTM parameter count in the "
                         "same order as the 256,256 MLP it replaces.")
    p.add_argument("--eval-frac", type=float, default=0.05, help="Run the fixed held-out eval every this fraction of total_steps.")
    p.add_argument("--eval-episodes", type=int, default=100)
    p.add_argument("--checkpoint-frac", type=float, default=0.10)
    p.add_argument("--device", default="cpu")
    p.add_argument("--out-root", default="results/ppo_vs_dreamer/runs")
    p.add_argument("--vecenv", choices=["subproc", "dummy"], default="subproc")
    p.add_argument("--overwrite", action="store_true",
                   help="start even if this (out_root, seed) already has metrics/eval.csv. "
                        "Off by default: the metric CSVs are append-only, so two trainers "
                        "sharing a run directory silently corrupt each other's curves.")
    return p.parse_args(argv)


def build_env_for_config(config_path: str):
    """Build the right task for ``config_path``, obstacle-aware.

    ``scripts/ppo_vs_dreamer/eval_common.build_chase_env`` is the single shared
    definition of "the one raw env both algorithms train and evaluate on", and
    it is deliberately not edited here: that package is the measurement layer
    both sides of the E6 comparison are graded against. Instead this dispatches
    in front of it, and for every configuration that existed before the obstacle
    campaign it calls straight through, so PPO's open-air behaviour is
    bit-identical to what it was.

    Detection is by content, not filename: a config carrying obstacle keys is an
    ``ObstacleEnvConfig``, because ``EnvConfig(**data)`` would raise ``TypeError``
    on them anyway.

    Args:
        config_path: path to an env config YAML.

    Returns:
        ``DroneObstacleChaseEnv`` for a pillar-field config, otherwise whatever
        ``build_chase_env`` returns.
    """
    import yaml

    with open(config_path, "r") as f:
        data = yaml.safe_load(f) or {}
    if not any(k.startswith("pillar_") or k in ("yaw_mode", "flight_ceiling",
                                                "target_velocity_cap_mode")
               for k in data):
        return build_chase_env(config_path)

    from envs.obstacles.config import ObstacleEnvConfig
    from envs.tasks.drone_obstacle_chase_env import DroneObstacleChaseEnv

    return DroneObstacleChaseEnv(config=ObstacleEnvConfig.from_yaml(config_path))


def make_train_vecenv(config_path: str, seed: int, num_envs: int, vecenv: str,
                       action_repeat: int = 1, closing_speed_coef: float = 0.0,
                       proximity_coef: float = 0.0, proximity_scale: float = 3.0,
                       proximity_form: str = "exp", gamma: float = 0.99):
    from stable_baselines3.common.monitor import Monitor
    from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv

    def _make(rank: int):
        def _init():
            env = build_env_for_config(config_path)
            if closing_speed_coef != 0.0:
                env = ClosingSpeedRewardWrapper(env, closing_speed_coef)
            if proximity_coef != 0.0:
                env = ProximityPotentialWrapper(env, proximity_coef, proximity_scale, gamma, proximity_form)
            if action_repeat > 1:
                env = ActionRepeatWrapper(env, action_repeat)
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
        # One agent decision == action_repeat env steps; everything written to the
        # shared artifacts stays on the ENV-STEP axis so PPO and DreamerV3 remain
        # directly comparable regardless of control rate.
        self.step_scale = max(1, int(args.action_repeat))
        decision_steps_per_rollout = args.n_steps * args.num_envs * self.step_scale
        self.eval_every = max(decision_steps_per_rollout, int(args.total_steps * args.eval_frac))
        self.checkpoint_every = max(decision_steps_per_rollout, int(args.total_steps * args.checkpoint_frac))
        self.train_writer = TrainMetricsWriter(paths.train_csv_path)
        self.eval_writer = EvalMetricsWriter(paths.eval_csv_path)
        self._episode_count = 0
        self._rollouts_seen = 0
        self._last_eval_at = 0
        self._last_ckpt_at = 0
        self._best_capture_rate = -1.0
        self._t0 = time.time()
        # Eval env: SAME control rate as training (action repeat applies), but the
        # TRUE task reward -- the closing-speed shaping is training-only, so
        # eval.csv keeps measuring the real task.
        eval_env = build_env_for_config(args.eval_config_path or args.config_path)
        if self.step_scale > 1:
            eval_env = ActionRepeatWrapper(eval_env, self.step_scale)
        self._eval_env = eval_env
        self._eval_dt = self.step_scale / eval_env.unwrapped.config.agent_hz
        # Set by main() once VecNormalize exists; eval must normalise observations
        # with the TRAINING statistics and never update them.
        self.vecnorm = None

    def env_steps(self, model) -> int:
        return int(model.num_timesteps) * self.step_scale

    # -- wiring into SB3's callback protocol, built as a closure-based
    # BaseCallback subclass at construction time (see build_sb3_callback) --

    def log_train_row(self, model) -> None:
        ep_buf = list(model.ep_info_buffer)
        row = {
            "env_steps": self.env_steps(model),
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
            # SAC keys (train_sac.py reuses this callback; the two sets are disjoint,
            # so whichever algo is running simply finds its own and skips the rest).
            ("train/actor_loss", "algo_actor_loss"),
            ("train/critic_loss", "algo_critic_loss"),
            ("train/ent_coef", "algo_ent_coef"),
            ("train/ent_coef_loss", "algo_ent_coef_loss"),
        ]:
            if key in nv:
                row[col] = float(nv[key])
        self.train_writer.write_row(row)
        print(f"[train] env_steps={row['env_steps']:>9d}  episodes={row['episodes']:>5d}  "
              f"return={row['train_return_mean']:8.2f}  capture={row['train_capture_rate']:.2%}  "
              f"wall={row['wall_time_sec']:.0f}s", flush=True)

    def maybe_eval_and_checkpoint(self, model) -> None:
        ts = self.env_steps(model)
        if ts - self._last_ckpt_at >= self.checkpoint_every:
            self._last_ckpt_at = ts
            self._save_checkpoint(model, f"step_{ts}")
        if ts - self._last_eval_at >= self.eval_every:
            self._last_eval_at = ts
            self._run_eval(model, ts)

    def final(self, model) -> None:
        self.log_train_row(model)
        self._save_checkpoint(model, "final")
        self._run_eval(model, self.env_steps(model), is_final=True)
        self._save_trajectories(model)
        self._eval_env.close()

    def _save_checkpoint(self, model, tag: str) -> None:
        model.save(str(self.paths.checkpoints_dir / tag))
        # Save the VecNormalize statistics NEXT TO every checkpoint, under the
        # checkpoint's own name. Without this the .zip is worthless outside this
        # process: with --vecnormalize the policy was trained on normalised
        # observations, so feeding it raw ones (absolute positions up to +-55 m)
        # puts it far outside its training distribution and it scores ~0. The
        # training-time eval looked fine only because it reuses the live
        # `self.vecnorm` from memory -- so a 99% checkpoint could not be
        # re-evaluated, deployed, or independently verified after the process
        # exited, and `scripts/eval.py` would have silently scored it
        # un-normalised and reported the result as real. Per-tag rather than one
        # shared file because obs_rms keeps drifting: `best` must be paired with
        # the statistics that were live when it was the best.
        if self.vecnorm is not None:
            self.vecnorm.save(str(self.paths.checkpoints_dir / f"{tag}_vecnormalize.pkl"))

    def _run_eval(self, model, ts: int, is_final: bool = False) -> None:
        policy = SB3Policy(model, self.vecnorm, frame_stack=self.args.frame_stack,
                           recurrent=self.args.recurrent)
        t_eval0 = time.time()
        print(f"[eval] running {self.args.eval_episodes}-episode fixed eval @ env_steps={ts} ...", flush=True)
        aggregate, results = run_eval_set(self._eval_env, policy, episodes=self.args.eval_episodes, dt=self._eval_dt)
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
        policy = SB3Policy(model, self.vecnorm, frame_stack=self.args.frame_stack,
                           recurrent=self.args.recurrent)
        for i in range(TRAJECTORY_EPISODES_DEFAULT):
            seed = TRAJECTORY_SEED_BASE + i
            traj = collect_trajectory(self._eval_env, policy, seed=seed)
            save_trajectory_npz(self.paths.trajectories_dir / f"ep{i}.npz", traj)
        print(f"[trajectories] saved {TRAJECTORY_EPISODES_DEFAULT} episodes to {self.paths.trajectories_dir}", flush=True)


# The in-loop eval adapter IS the external one (eval_common.PPOPolicy), not a
# copy of it. They were separate implementations until frame-stacking and the
# LSTM arrived: at that point two copies means the training-time number and the
# independently verified number can quietly measure different policies, and
# E11's whole value is that those two numbers agree. One class, one behaviour.
SB3Policy = PPOPolicy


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

    # Refuse to write into a run directory that already has metrics, unless
    # told to. The metric CSVs are APPEND-ONLY and `best.zip` is overwritten in
    # place, so a second trainer on the same (out_root, seed) corrupts the first
    # one silently and plausibly: a fresh 0%-capture row lands at the end of a
    # converged curve (looking like a collapse) and `best.zip` becomes untrained
    # weights (looking like a bad arm). This actually happened -- a launcher was
    # re-run to add a seed and re-executed its earlier launch lines, clobbering a
    # finished 1.5M run. Guarding every caller is the fragile fix; refusing here
    # is the one that cannot be forgotten.
    existing = paths.run_dir / "metrics" / "eval.csv"
    if existing.exists() and not args.overwrite:
        sys.exit(
            f"[train_ppo] REFUSING to start: {existing} already exists.\n"
            f"  Another run (possibly still live) owns {paths.run_dir}.\n"
            f"  Check with: pgrep -af 'train_ppo.py.*--seed {args.seed}'\n"
            f"  Use a different --seed/--out-root, or pass --overwrite to discard it."
        )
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
            "lr_schedule": args.lr_schedule,
            "target_kl": args.target_kl,
            "use_sde": args.use_sde,
            "sde_sample_freq": args.sde_sample_freq,
            "vecnormalize": args.vecnormalize,
            # Read back by eval_common.load_ppo_policy to rebuild the exact
            # wrapper stack / policy class outside this process.
            "frame_stack": args.frame_stack,
            "recurrent": args.recurrent,
            "lstm_hidden_size": args.lstm_hidden_size if args.recurrent else None,
            "action_repeat": args.action_repeat,
            "closing_speed_coef": args.closing_speed_coef,
            "proximity_coef": args.proximity_coef,
            "proximity_scale": args.proximity_scale,
            "proximity_form": args.proximity_form,
            "device": args.device,
        },
    }
    write_config_yaml(paths, config)

    from stable_baselines3.common.logger import configure

    vec_env = make_train_vecenv(args.config_path, args.seed, args.num_envs, args.vecenv,
                                 action_repeat=args.action_repeat,
                                 closing_speed_coef=args.closing_speed_coef,
                                 proximity_coef=args.proximity_coef,
                                 proximity_scale=args.proximity_scale,
                                 proximity_form=args.proximity_form,
                                 gamma=args.gamma)
    vecnorm = None
    if args.vecnormalize:
        from stable_baselines3.common.vec_env import VecNormalize
        vec_env = VecNormalize(vec_env, norm_obs=True, norm_reward=True, clip_obs=10.0)
        vecnorm = vec_env

    # VecFrameStack goes OUTSIDE VecNormalize, so the running statistics are
    # still computed over the raw 15-dim observation rather than over an
    # N x 15 vector whose older slots are zero-padded at episode starts (which
    # would bias the mean of every dimension toward zero by 1/N and make this
    # run's obs_rms incomparable to every other run's). It also keeps the saved
    # vecnormalize.pkl loadable by the unstacked eval path.
    if args.frame_stack > 1:
        from stable_baselines3.common.vec_env import VecFrameStack
        vec_env = VecFrameStack(vec_env, n_stack=args.frame_stack)

    lr = args.learning_rate
    if args.lr_schedule == "linear":
        _lr0 = float(args.learning_rate)
        lr = lambda progress_remaining: progress_remaining * _lr0

    policy_kwargs: dict[str, Any] = {"net_arch": {"pi": net_arch, "vf": net_arch}}
    if args.recurrent:
        # RecurrentPPO shares PPO's entire hyperparameter surface, so the arm is
        # a drop-in swap of the policy class and nothing else -- which is what
        # makes it a usable control rather than a second tuning problem.
        from sb3_contrib import RecurrentPPO as _Algo
        policy_name = "MultiInputLstmPolicy"
        policy_kwargs["lstm_hidden_size"] = args.lstm_hidden_size
    else:
        from stable_baselines3 import PPO as _Algo
        policy_name = "MultiInputPolicy"

    model = _Algo(
        policy_name,
        vec_env,
        learning_rate=lr,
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
        target_kl=args.target_kl,
        policy_kwargs=policy_kwargs,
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
    artifact_cb.vecnorm = vecnorm
    sb3_callback = build_sb3_callback(artifact_cb)

    print(f"[train_ppo] seed={args.seed} total_steps={args.total_steps} num_envs={args.num_envs} "
          f"n_steps={args.n_steps} -> {paths.run_dir}", flush=True)
    t_start = time.time()
    try:
        model.learn(total_timesteps=args.total_steps // max(1, args.action_repeat),
                    callback=sb3_callback)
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
