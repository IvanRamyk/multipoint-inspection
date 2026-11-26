#!/usr/bin/env python3
"""Standalone generalization / robustness harness — loads a checkpoint from
EITHER algorithm and evaluates it away from the exact training distribution:
alternate target behaviors, observation noise, and observation latency. This
is deliberately decoupled from training (scripts/train_ppo.py never calls
into this), so a new target behavior or noise model can be added without
re-running anything.

Writes results in the SAME eval.csv / eval_episodes/*.jsonl format the
periodic training eval uses (scripts/ppo_vs_dreamer/eval_common.py), plus one
extra column: mean per-step inference wall time.

Target behaviors (via a small DroneChaseEnv subclass — the core env and its
training config are untouched):
  waypoints  (default) same as training: 2-opt non-self-intersecting route
  hover      target holds its spawn position
  circle     constant-radius horizontal circle around its spawn point
  figure8    lemniscate around its spawn point
  evasive    target actively steers AWAY from the pursuer (adversarial)

Observation perturbations (applied to the pursuer's own `state` vector only —
the target's true position/reward/catch logic are unaffected, matching how
target_position_noise works in envs/core/config.py):
  --obs-noise-std   i.i.d. Gaussian noise (meters or m/s) added every step
  --obs-noise-dims  WHICH state dimensions the noise goes into (see below)
  --obs-latency-steps   feed the policy an observation from N steps ago

--obs-noise-dims EXISTS BECAUSE `all` SILENTLY MEASURED THE WRONG THING.
The chase `state` vector is
    [0:3] drone pos | [3:6] drone vel | [6:9] wind | [9:12] target rel pos | [12:15] target vel
and `wind` is identically zero whenever wind_enabled is false — which it is in
chase_pursuit_big_v3. PPO is evaluated behind VecNormalize, whose obs_rms for
those three dims therefore has std = 1e-4. So sigma = 0.05 m of noise on the
wind channel arrives at the policy as 498 normalized units, clipped to the
clip_obs=10 rail, with a random sign every step: three inputs pinned to a
value the policy never once saw in training. That is an out-of-distribution
input, not sensor noise. It explains the measured curve exactly — PPO fell
from 100% to 36% at sigma=0.05 (4% of the catch radius!) and then stayed flat
to sigma=1.0, because a saturated channel cannot saturate further.
DreamerV3 has no VecNormalize, so the same perturbation reached it as a
harmless 0.05 in physical units. The comparison was unfair in Dreamer's
favour, and `all` is kept only to reproduce that artifact on demand.

Presets (noise is applied BEFORE latency, on the chosen dims only):
  target_pos  dims 9-11  — what a real perception stack is actually noisy
              about, and the only preset the robustness claim should use
  target      dims 9-14  — position and velocity estimate
  own         dims 0-5   — the pursuer's own state estimate (IMU/GPS)
  all         every dim (legacy; includes the degenerate wind channel)
  "9,10,11"   explicit comma-separated list

Usage:
    ./venv/bin/python scripts/eval.py --checkpoint results/ppo_vs_dreamer/runs/ppo/1/checkpoints/final.zip \
        --target-behavior circle --episodes 50

    ./venv/bin/python scripts/eval.py --checkpoint resume_ckpts/best_332k_994pct.ckpt \
        --algo dreamer_v3 --obs-noise-std 0.5 --obs-latency-steps 3 --episodes 50
"""

from __future__ import annotations

import argparse
import sys
import time
from collections import deque
from pathlib import Path

import gymnasium as gym
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import envs  # noqa: F401
from envs.core.config import EnvConfig
from envs.tasks.drone_chase_env import DroneChaseEnv
from scripts.ppo_vs_dreamer.artifact_io import EvalMetricsWriter, write_eval_episodes_jsonl
from scripts.ppo_vs_dreamer.eval_common import (
    EVAL_SEED_BASE,
    aggregate_eval_results,
    load_dreamer_policy,
    load_ppo_policy,
    run_episode,
)

TARGET_BEHAVIORS = ["waypoints", "hover", "circle", "figure8", "evasive"]

_CIRCLE_RADIUS_M = 15.0
_CIRCLE_PERIOD_STEPS = 900  # 30s @ 30Hz
_FIG8_RADIUS_M = 15.0
_FIG8_PERIOD_STEPS = 1200


class GeneralizationChaseEnv(DroneChaseEnv):
    """DroneChaseEnv with an overridable target motion law, for out-of-
    distribution eval only. Training never uses this class."""

    def __init__(self, *args, target_behavior: str = "waypoints", **kwargs):
        super().__init__(*args, **kwargs)
        assert target_behavior in TARGET_BEHAVIORS, target_behavior
        self.target_behavior = target_behavior
        self._center = None

    def reset(self, *, seed=None, options=None):
        obs, info = super().reset(seed=seed, options=options)
        self._center = self.backend.get_target_state().position.copy()
        return obs, info

    def _target_command(self) -> np.ndarray:
        if self.target_behavior == "waypoints":
            return super()._target_command()

        target = self.backend.get_target_state()
        cap = self.config.chase_target_speed_cap
        gain = self.config.chase_target_gain
        t = self._step_count * self._dt

        if self.target_behavior == "hover":
            goal = self._center
        elif self.target_behavior == "circle":
            omega = 2 * np.pi / (_CIRCLE_PERIOD_STEPS * self._dt)
            offset = _CIRCLE_RADIUS_M * np.array([np.cos(omega * t), np.sin(omega * t), 0.0])
            goal = self._center + offset
        elif self.target_behavior == "figure8":
            omega = 2 * np.pi / (_FIG8_PERIOD_STEPS * self._dt)
            offset = _FIG8_RADIUS_M * np.array([np.sin(omega * t), np.sin(omega * t) * np.cos(omega * t), 0.0])
            goal = self._center + offset
        elif self.target_behavior == "evasive":
            drone = self.backend.get_drone_state()
            away = target.position - drone.position
            norm = np.linalg.norm(away[:2])
            direction = away / norm if norm > 1e-6 else np.array([1.0, 0.0, 0.0])
            cmd = cap * direction
            cmd[2] = np.clip(gain * (self._center[2] - target.position[2]), -cap, cap)  # hold altitude
            return cmd.astype(np.float32)
        else:
            raise ValueError(self.target_behavior)

        cmd = gain * (goal - target.position)
        return np.clip(cmd, -cap, cap).astype(np.float32)


class PerturbedEnv(gym.Wrapper):
    """Adds i.i.d. Gaussian noise and/or fixed-step latency to the pursuer's
    OWN `state` observation. Unknown attributes (positions, target_positions,
    velocities, config, backend, ...) pass through to the wrapped env via
    gym.Wrapper's default __getattr__, so eval_common's run_episode /
    collect_trajectory work unmodified."""

    NOISE_PRESETS = {
        "target_pos": (9, 10, 11),
        "target": (9, 10, 11, 12, 13, 14),
        "own": (0, 1, 2, 3, 4, 5),
        "all": None,  # None = every dimension (legacy; see module docstring)
    }

    def __init__(self, env: gym.Env, noise_std: float, latency_steps: int,
                 rng: np.random.Generator, noise_dims: str = "target_pos"):
        super().__init__(env)
        self.noise_std = noise_std
        self.latency_steps = latency_steps
        self._rng = rng
        self.noise_dims_spec = noise_dims
        if noise_dims in self.NOISE_PRESETS:
            dims = self.NOISE_PRESETS[noise_dims]
        else:
            dims = tuple(int(x) for x in noise_dims.split(",") if x.strip() != "")
        self._dims = np.asarray(dims, dtype=int) if dims is not None else None
        self._buffer: deque = deque(maxlen=max(1, latency_steps + 1))

    def _perturb(self, obs: dict) -> dict:
        obs = dict(obs)
        state = obs["state"].copy()
        if self.noise_std > 0.0:
            if self._dims is None:
                state = state + self._rng.normal(
                    0.0, self.noise_std, size=state.shape).astype(np.float32)
            else:
                state[self._dims] += self._rng.normal(
                    0.0, self.noise_std, size=self._dims.shape).astype(np.float32)
        obs["state"] = state
        self._buffer.append(obs)
        return self._buffer[0] if len(self._buffer) == self._buffer.maxlen else self._buffer[-1]

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        self._buffer.clear()
        return self._perturb(obs), info

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        return self._perturb(obs), reward, terminated, truncated, info


def build_eval_env(config_path: str, target_behavior: str, noise_std: float,
                    latency_steps: int, seed_for_noise: int,
                    noise_dims: str = "target_pos") -> gym.Env:
    cfg = EnvConfig.from_yaml(config_path)
    env = GeneralizationChaseEnv(config=cfg, target_behavior=target_behavior)
    if noise_std > 0.0 or latency_steps > 0:
        env = PerturbedEnv(env, noise_std, latency_steps,
                           np.random.default_rng(seed_for_noise), noise_dims)
    return env


class ScriptedPursuitPolicy:
    """The hand-coded lead-pursuit law, driven by the PERTURBED observation.

    THE ZERO-MACHINERY REFERENCE. Under observation noise, DreamerV3 retaining
    more capture than PPO is only evidence of *latent-state filtering* if a
    controller with no state, no memory and no learning degrades like PPO does.
    If instead this scripted law also holds up, then the surviving capture is a
    property of the TASK under noise -- a zero-mean error on the target
    position partly cancels over an approach, and the 1.2 m catch radius
    forgives the rest -- and attributing it to a world model would be reading
    mechanism into a task property. That mistake has already happened once in
    this campaign (the retracted E12), so the control runs alongside.

    It consumes obs["state"] exactly as the policies do, so PerturbedEnv's
    noise and latency reach it identically. Imported from tools/run_baselines
    rather than reimplemented, so the baseline cannot drift from the one every
    other comparison in the campaign uses.

    `ema` > 0 adds the ONE piece of machinery worth isolating (E12c). The
    measured result is that this law scores 0/100 at sigma=8 where DreamerV3
    scores 40%, and the standing explanation is that the RSSM integrates a
    corrupted target estimate over time while a stateless law must act on one
    noisy frame. A first-order low-pass is the cheapest possible version of
    exactly that: one scalar of state, no learning, no dynamics model. If
    --scripted-ema recovers most of the 0% -> 40% gap, then what the world
    model buys under noise is reproducible by a single filter coefficient; if
    it does not, the RSSM does something a low-pass cannot and the
    latent-filtering claim finally has content. Either way the mechanism stops
    being a guess -- and note that `mean_action_change` already rules out the
    other obvious story, since at sigma=8 this law is the SMOOTHEST arm in the
    table (0.81 vs PPO's 1.65) and still the worst.

    The filter runs on the target's WORLD position, not on the relative vector
    the observation carries. Relative position changes because the drone moves,
    so smoothing it directly would lag the pursuer's own motion and handicap
    the control arm for a reason unrelated to noise. Drone position (dims 0:3)
    is not perturbed in these cells, so reconstructing world target =
    drone_pos + rel_pos, smoothing that, and converting back is both
    legitimate and what an engineer would actually build.
    """

    _REL = slice(9, 12)   # target position relative to the drone
    _POS = slice(0, 3)    # drone world position (unperturbed in these cells)

    def __init__(self, ema: float = 0.0) -> None:
        sys.path.insert(0, str(PROJECT_ROOT / "tools"))
        from run_baselines import pursuit_action
        self._act = pursuit_action
        self.ema = float(ema)
        self._filt: np.ndarray | None = None

    def reset(self) -> None:
        # Stateless by construction unless an EMA is requested -- and then the
        # state is exactly one 3-vector, which must not survive an episode
        # boundary or the first steps of every episode chase a stale target.
        self._filt = None

    def act(self, obs: dict) -> np.ndarray:
        if self.ema <= 0.0:
            return self._act(obs)
        state = np.asarray(obs["state"], dtype=np.float64).copy()
        world = state[self._POS] + state[self._REL]
        if self._filt is None:
            self._filt = world            # no warm-up bias toward the origin
        else:
            self._filt = self.ema * world + (1.0 - self.ema) * self._filt
        state[self._REL] = self._filt - state[self._POS]
        return self._act({**obs, "state": state.astype(np.float32)})


def load_policy(checkpoint: str, algo: str, device: str, dreamer_run_config: str | None,
                scripted_ema: float = 0.0):
    if algo == "scripted":
        return ScriptedPursuitPolicy(ema=scripted_ema), algo
    if algo == "auto":
        algo = "ppo" if checkpoint.endswith(".zip") else "dreamer_v3"
    if algo == "ppo":
        return load_ppo_policy(checkpoint, device=device), algo
    return load_dreamer_policy(checkpoint, dreamer_run_config), algo


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    # Not required for --algo scripted: the hand-coded controller has no
    # checkpoint, and demanding a dummy path would mean one more thing that
    # can be silently wrong in a cell.
    ap.add_argument("--checkpoint", default="")
    ap.add_argument("--algo", choices=["auto", "ppo", "dreamer_v3", "scripted"], default="auto",
                    help="scripted = the hand-coded lead-pursuit law, the zero-machinery "
                         "reference for any robustness claim (no state, no memory, no learning).")
    ap.add_argument("--dreamer-run-config", default=None,
                     help="DreamerV3 only: path to that training run's Hydra config.yaml "
                          "(algo/model hyperparams). Defaults to <ckpt>/../../config.yaml "
                          "(the sheeprl run-dir layout) — pass this explicitly for checkpoints "
                          "copied out of that layout, e.g. resume_ckpts/*.ckpt.")
    ap.add_argument("--config-path", default="configs/target/chase_pursuit_big_v3.yaml")
    ap.add_argument("--target-behavior", choices=TARGET_BEHAVIORS, default="waypoints")
    ap.add_argument("--obs-noise-std", type=float, default=0.0)
    # Default is target_pos, NOT the legacy `all`: `all` includes the degenerate
    # wind channel and measures VecNormalize saturation rather than robustness
    # (see module docstring). A wrong default here produced a whole invalid
    # experiment, so the safe option is the default and the artifact is opt-in.
    ap.add_argument("--obs-noise-dims", default="target_pos",
                    help="target_pos | target | own | all | comma-separated dim list")
    ap.add_argument("--obs-latency-steps", type=int, default=0)
    # E12c: the mechanism probe. Only meaningful with --algo scripted; adding
    # one scalar of filter state to an otherwise stateless law isolates
    # "integrates the estimate over time" from "has a learned world model".
    ap.add_argument("--scripted-ema", type=float, default=0.0,
                    help="scripted only: EMA coefficient alpha in (0,1] on the observed "
                         "target WORLD position. 1.0 = no filtering (identical to 0.0), "
                         "smaller = heavier smoothing and more lag.")
    ap.add_argument("--episodes", type=int, default=100)
    ap.add_argument("--seed-base", type=int, default=EVAL_SEED_BASE)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--out-dir", default=None,
                     help="Defaults to results/ppo_vs_dreamer/generalization/<algo>/<scenario_tag>/")
    args = ap.parse_args()
    if args.algo != "scripted" and not args.checkpoint:
        ap.error("--checkpoint is required unless --algo scripted")
    if args.scripted_ema and args.algo != "scripted":
        # Silently ignoring it would let a filtered cell be filed as an
        # unfiltered one, which is precisely the class of bug that produced
        # the E12 retraction.
        ap.error("--scripted-ema only applies to --algo scripted")

    policy, algo = load_policy(args.checkpoint, args.algo, args.device,
                               args.dreamer_run_config, scripted_ema=args.scripted_ema)

    # The dims go in the tag: two runs with the same sigma but different dims
    # are different experiments, and one of them is the known artifact. The EMA
    # goes in for the same reason -- a filtered control is not the control.
    scenario_tag = (f"tb-{args.target_behavior}_noise-{args.obs_noise_std}"
                     f"@{args.obs_noise_dims}_lat-{args.obs_latency_steps}"
                     + (f"_ema-{args.scripted_ema}" if args.scripted_ema else ""))
    out_dir = Path(args.out_dir) if args.out_dir else Path(
        f"results/ppo_vs_dreamer/generalization/{algo}/{scenario_tag}"
    )
    out_dir.mkdir(parents=True, exist_ok=True)

    env = build_eval_env(args.config_path, args.target_behavior, args.obs_noise_std,
                          args.obs_latency_steps, seed_for_noise=args.seed_base,
                          noise_dims=args.obs_noise_dims)

    inference_times: list[float] = []
    orig_act = policy.act

    def timed_act(obs):
        t0 = time.perf_counter()
        a = orig_act(obs)
        inference_times.append(time.perf_counter() - t0)
        return a

    policy.act = timed_act  # type: ignore[method-assign]

    results = []
    for i in range(args.episodes):
        r = run_episode(env, policy, seed=args.seed_base + i, dt=1.0 / env.config.agent_hz)
        r.eval_episode_id = i
        results.append(r)
        if (i + 1) % 20 == 0:
            print(f"[eval.py] {i+1}/{args.episodes} ...", flush=True)
    env.close()

    aggregate = aggregate_eval_results(results)
    aggregate["env_steps"] = -1  # not a training checkpoint step; see checkpoint path in eval.csv row context
    aggregate["wall_time_sec"] = 0.0
    aggregate["mean_inference_time_ms"] = float(np.mean(inference_times) * 1000) if inference_times else float("nan")

    writer = EvalMetricsWriter(out_dir / "eval.csv")
    writer.write_row(aggregate)
    write_eval_episodes_jsonl(out_dir / "episodes.jsonl", [r.to_dict() for r in results])

    print(f"\n=== {algo} :: {scenario_tag} :: {args.checkpoint} ===")
    print(f"episodes={aggregate['episodes']}  capture_rate={aggregate['capture_rate']:.2%}  "
          f"crash_rate={aggregate['crash_rate']:.2%}  timeout_rate={aggregate['timeout_rate']:.2%}  "
          f"target_problem_rate={aggregate['target_problem_rate']:.2%}")
    print(f"time_to_capture_mean={aggregate['time_to_capture_mean']:.1f}s  "
          f"mean_inference_time_ms={aggregate['mean_inference_time_ms']:.3f}")
    print(f"-> {out_dir}")


if __name__ == "__main__":
    main()
