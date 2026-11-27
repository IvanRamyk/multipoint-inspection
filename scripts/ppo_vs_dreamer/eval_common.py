"""Policy-agnostic evaluation harness shared by PPO and DreamerV3.

Both algorithms are wrapped behind the same tiny ``Policy`` interface
(``reset()`` + ``act(obs) -> action``), so ``run_eval_set`` below is the ONE
place that defines what "capture", "crash", "target_problem" and "timeout"
mean, and the ONE place that computes ``capture_rate`` etc. — used by
train_ppo.py's periodic eval callback, backfill_dreamer_artifacts.py, and
eval.py (generalization / noise sweeps). This is what makes the two
algorithms' metrics/eval.csv and eval_episodes/*.jsonl directly comparable.

Fixed 100-episode eval set: seeds ``EVAL_SEED_BASE .. EVAL_SEED_BASE+99`` on
configs/target/chase_pursuit_big_v3.yaml, deterministic/greedy policy, no
learning. Distinct from training seeds and from the 5 fixed trajectory seeds.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Protocol

import numpy as np

from envs.core.config import EnvConfig
from envs.tasks.drone_chase_env import DroneChaseEnv

EVAL_SEED_BASE = 100_000
EVAL_EPISODES_DEFAULT = 100
TRAJECTORY_SEED_BASE = 200_000
TRAJECTORY_EPISODES_DEFAULT = 5

# A target is judged "broken" (not the pursuer's fault) using the same rule
# categorize_misses.py established: it crashed into the ground, or it got
# physically stuck (didn't move for 200 consecutive steps).
_TARGET_MIN_ALT_CRASH = 0.5
_TARGET_STUCK_WINDOW = 200
_TARGET_STUCK_DIST = 1.0


class Policy(Protocol):
    def reset(self) -> None: ...
    def act(self, obs: dict[str, np.ndarray]) -> np.ndarray: ...


def build_chase_env(config_path: str):
    """The one raw env both algorithms train/evaluate on. No wrappers, no
    simplifications — same config, same reward, same spaces as DreamerV3.

    The uint8-depth adapter is a no-op on the state-only configs (there is no
    depth key), so the whole PPO-vs-DreamerV3 campaign is unaffected. On a
    vision config it converts the float depth image to the SAME uint8 image
    DreamerV3 trains on, so SB3's CombinedExtractor recognises it as an image
    (CNN) instead of flattening 4096 floats through an MLP."""
    cfg = EnvConfig.from_yaml(config_path)
    env = DroneChaseEnv(config=cfg)
    if cfg.observe_depth:
        from envs.sheeprl_wrapper import SheepRLCompatWrapper
        env = SheepRLCompatWrapper(env)
    return env


class PPOPolicy:
    """Wraps a loaded stable-baselines3 model behind the shared Policy interface.

    `vecnorm` carries the observation statistics the policy was TRAINED with. It
    is not optional bookkeeping: a policy trained under VecNormalize has only
    ever seen whitened observations, and this env's raw `state` vector mixes
    absolute positions up to +-55 m with velocities, so handing it raw values
    puts it far outside its training distribution and it scores ~0. Treat a
    missing `vecnorm` for a normalised run as a corrupt checkpoint, not as a
    default.

    MEMORY. Two optional mechanisms, both off by default so every existing
    checkpoint loads unchanged:

    `frame_stack > 1` replays SB3's VecFrameStack at eval time. It must match
    byte-for-byte or the policy sees a permuted input vector, so the layout is
    copied from StackedObservations (SB3 2.9.2): stack on the LAST axis, newest
    frame at the END, zero-filled before the first n_stack steps of an episode.

    `recurrent=True` carries an LSTM hidden state across the episode
    (sb3_contrib RecurrentPPO) and flags the first step as an episode start so
    the state is zeroed per episode rather than bleeding across episodes.

    WHY EITHER EXISTS. The campaign's remaining open question is whether
    DreamerV3's recurrent latent state buys robustness under partial or noisy
    observation. Comparing a recurrent world model against a FEED-FORWARD PPO
    confounds "model-based" with "has memory at all" -- any Dreamer win could
    be bought by recurrence alone, which is one `sb3_contrib` import away and
    nothing to do with learning a world model. These are the controls that
    separate the two.
    """

    def __init__(self, model, vecnorm=None, frame_stack: int = 1,
                 recurrent: bool = False) -> None:
        self.model = model
        # normalize_obs() is read-only: VecNormalize only updates its running
        # stats inside step(), which eval never calls. So reusing it here cannot
        # leak eval observations into the statistics.
        self.vecnorm = vecnorm
        self.frame_stack = max(1, int(frame_stack))
        self.recurrent = bool(recurrent)
        self._stack: dict[str, np.ndarray] | None = None
        self._lstm_state = None
        self._episode_start = True

    def reset(self) -> None:
        # A stateless MLP has nothing to reset; a stacked or recurrent policy
        # does, and forgetting it would leak the tail of the previous episode
        # into the first steps of the next one (which inflates or deflates the
        # score depending on luck, silently).
        self._stack = None
        self._lstm_state = None
        self._episode_start = True

    def _stacked(self, obs: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
        if self._stack is None:
            # Zero-initialised, exactly like StackedObservations.reset().
            self._stack = {k: np.zeros(v.shape[:-1] + (v.shape[-1] * self.frame_stack,),
                                       dtype=v.dtype)
                           for k, v in obs.items()}
        out = {}
        for k, v in obs.items():
            d = v.shape[-1]
            rolled = np.roll(self._stack[k], -d, axis=-1)
            rolled[..., -d:] = v
            self._stack[k] = rolled
            out[k] = rolled
        return out

    def act(self, obs: dict[str, np.ndarray]) -> np.ndarray:
        if self.vecnorm is not None:
            obs = self.vecnorm.normalize_obs(obs)
        # Order matters and matches training: raw -> VecNormalize -> VecFrameStack.
        # Normalising first keeps obs_rms shaped like the RAW observation, so a
        # frame-stacked run's statistics stay comparable to every other run's.
        if self.frame_stack > 1:
            obs = self._stacked(obs)
        if self.recurrent:
            action, self._lstm_state = self.model.predict(
                obs, state=self._lstm_state,
                episode_start=np.array([self._episode_start]), deterministic=True)
            self._episode_start = False
            return action
        action, _ = self.model.predict(obs, deterministic=True)
        return action


def load_ppo_policy(checkpoint_path: str, device: str = "cpu",
                    require_vecnormalize: bool | None = None) -> "PPOPolicy":
    """Load an SB3 PPO checkpoint together with its VecNormalize statistics.

    Looks for `<tag>_vecnormalize.pkl` beside `<tag>.zip` (written by
    train_ppo.py::_save_checkpoint). Whether normalisation is REQUIRED is read
    from the run's own `config.yaml` (`algo.vecnormalize`), so a run that
    trained without it still loads cleanly.

    Raises if the run needs statistics that are not on disk, rather than
    returning a policy that will quietly score ~0 and look like a bad result.
    Runs trained before the stats were persisted are unrecoverable: the
    statistics only ever existed in the training process's memory.
    """
    ckpt = Path(checkpoint_path)

    # The wrapper stack and the policy class are properties of the RUN, not of
    # the call site: a frame-stacked checkpoint evaluated unstacked (or an LSTM
    # checkpoint loaded as a plain MLP) fails in the same silent way a missing
    # VecNormalize does -- a valid-looking policy that scores near zero and
    # reads as a bad method. So all three are read off the run's own config.
    # run_dir/checkpoints/<tag>.zip -> run_dir/config.yaml
    cfg = ckpt.parent.parent / "config.yaml"
    hp: dict = {}
    if cfg.exists():
        import yaml
        with cfg.open() as fh:
            d = yaml.safe_load(fh) or {}
        # `config.yaml` has algo: "ppo" (a string) and the knobs under
        # algo_hyperparams, so guard the type rather than falling back to d["algo"].
        _hp = d.get("algo_hyperparams")
        hp = _hp if isinstance(_hp, dict) else {}

    frame_stack = int(hp.get("frame_stack", 1) or 1)
    recurrent = bool(hp.get("recurrent", False))

    if recurrent:
        from sb3_contrib import RecurrentPPO
        model = RecurrentPPO.load(str(ckpt), device=device)
    else:
        from stable_baselines3 import PPO
        model = PPO.load(str(ckpt), device=device)

    stats = ckpt.with_name(f"{ckpt.stem}_vecnormalize.pkl")
    if require_vecnormalize is None:
        require_vecnormalize = bool(hp.get("vecnormalize", False))

    if stats.exists():
        # NOT VecNormalize.load(): in SB3 2.9.2 it calls set_venv() unconditionally
        # and raises on venv=None. We only ever call normalize_obs(), which reads
        # obs_rms / clip_obs / epsilon / norm_obs_keys and touches no venv state,
        # so unpickling the object directly is both sufficient and venv-free.
        import pickle
        with stats.open("rb") as fh:
            return PPOPolicy(model, pickle.load(fh), frame_stack=frame_stack,
                             recurrent=recurrent)
    if require_vecnormalize:
        raise FileNotFoundError(
            f"{ckpt} was trained with VecNormalize but {stats.name} is missing, so the "
            f"observation statistics it needs do not exist. Evaluating it without them "
            f"silently yields ~0% and looks like a bad policy. Runs from before these "
            f"stats were persisted cannot be recovered — retrain, or evaluate inside "
            f"the training process."
        )
    return PPOPolicy(model, None, frame_stack=frame_stack, recurrent=recurrent)


class DreamerPolicy:
    """Wraps a loaded sheeprl DreamerV3 world-model + actor behind the same
    Policy interface, replicating the proven loading pattern from
    scripts/analysis/head2head_1000.py / categorize_misses.py."""

    def __init__(self, player) -> None:
        self.player = player

    def reset(self) -> None:
        self.player.init_states()

    def act(self, obs: dict[str, np.ndarray]) -> np.ndarray:
        import torch

        torch_obs = {k: torch.from_numpy(v.copy()).float().view(1, 1, -1) for k, v in obs.items()}
        with torch.no_grad():
            actions = self.player.get_actions(torch_obs, greedy=True)
        return torch.stack(actions, -1).cpu().numpy().reshape(-1)


def load_dreamer_policy(checkpoint_path: str, run_config_path: str | None = None) -> "DreamerPolicy":
    """Load a sheeprl DreamerV3 checkpoint (ckpt_<step>_<rank>.ckpt).

    ``run_config_path`` is that TRAINING run's Hydra config.yaml (algo/model
    hyperparams — cnn_keys, mlp_keys, model sizes), auto-discovered as
    ``<ckpt>/../../config.yaml`` (the sheeprl run-dir layout) when omitted.
    This is unrelated to the env config (always chase_pursuit_big_v3.yaml for
    evaluation here) — a checkpoint trained under an earlier curriculum config
    (e.g. chase_pursuit_big_v2.yaml) is still loaded and evaluated on the
    final task, see backfill_dreamer_artifacts.py.
    """
    import gymnasium as gym
    import numpy as _np
    from lightning.fabric import Fabric
    from omegaconf import OmegaConf
    from sheeprl.algos.dreamer_v3.agent import build_agent

    ckpt_path = Path(checkpoint_path)
    if run_config_path is None:
        run_config_path = str(ckpt_path.parent.parent / "config.yaml")
    cfg = OmegaConf.load(run_config_path)

    fabric = Fabric(devices=1, accelerator="cpu", num_nodes=1)
    state = fabric.load(str(ckpt_path))

    screen = cfg.env.screen_size
    channels = 1 if cfg.env.grayscale else 3
    obs_space = gym.spaces.Dict({
        "depth": gym.spaces.Box(0, 255, (channels, screen, screen), dtype=_np.uint8),
        "state": gym.spaces.Box(-_np.inf, _np.inf, shape=(15,), dtype=_np.float32),
    })
    _wm, _, _, _, player = build_agent(
        fabric, [3], True, cfg, obs_space,
        world_model_state=state["world_model"], actor_state=state["actor"],
    )
    player.num_envs = 1
    player.eval()
    return DreamerPolicy(player)


def _classify_outcome(env: DroneChaseEnv, caught: bool, terminated: bool) -> str:
    if caught:
        return "capture"
    target = np.array(env.target_positions)
    if len(target) >= _TARGET_STUCK_WINDOW:
        stuck = float(np.linalg.norm(target[-1] - target[-_TARGET_STUCK_WINDOW])) < _TARGET_STUCK_DIST
    else:
        stuck = False
    if float(target[:, 2].min()) < _TARGET_MIN_ALT_CRASH or stuck:
        return "target_problem"
    if terminated:
        # The only other terminal condition in DroneChaseEnv is the pursuer's
        # own ground collision (drone.collision) — the target is excluded
        # from the pursuer's collision set (see pyflyt_chase_backend.py).
        return "crash"
    return "timeout"
    # "out_of_bounds" is part of the shared schema for generality (other
    # eval.py target behaviors, e.g. a fleeing target, could produce it) but
    # never occurs on this task: flight_dome_size only constrains spawning,
    # not the flown trajectory (see AGENTS.md gotcha 3), so DroneChaseEnv has
    # no dome-boundary termination.


@dataclass
class EpisodeResult:
    eval_episode_id: int
    seed: int
    outcome: str
    time_to_capture: float | None
    min_distance: float
    episode_return: float
    episode_length: int
    mean_action_change: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "eval_episode_id": self.eval_episode_id,
            "seed": self.seed,
            "outcome": self.outcome,
            "time_to_capture": self.time_to_capture,
            "min_distance": self.min_distance,
            "episode_return": self.episode_return,
            "episode_length": self.episode_length,
            "mean_action_change": self.mean_action_change,
        }


def run_episode(env: DroneChaseEnv, policy: Policy, seed: int, dt: float) -> EpisodeResult:
    obs, _info = env.reset(seed=seed)
    policy.reset()
    done = False
    terminated = False
    total_reward = 0.0
    steps = 0
    prev_action = np.zeros(env.action_space.shape, dtype=np.float32)
    action_changes: list[float] = []
    caught = False
    while not done:
        action = np.asarray(policy.act(obs), dtype=np.float32)
        action_changes.append(float(np.linalg.norm(action - prev_action)))
        prev_action = action
        obs, reward, terminated, truncated, info = env.step(action)
        total_reward += float(reward)
        steps += 1
        caught = bool(info.get("is_success", False))
        done = terminated or truncated
    outcome = _classify_outcome(env, caught, terminated)
    min_distance = float(
        np.min(np.linalg.norm(np.array(env.positions) - np.array(env.target_positions), axis=1))
    )
    return EpisodeResult(
        eval_episode_id=-1,  # filled in by caller
        seed=seed,
        outcome=outcome,
        time_to_capture=steps * dt if outcome == "capture" else None,
        min_distance=min_distance,
        episode_return=total_reward,
        episode_length=steps,
        mean_action_change=float(np.mean(action_changes)) if action_changes else 0.0,
    )


def run_eval_set(
    env: DroneChaseEnv,
    policy: Policy,
    episodes: int = EVAL_EPISODES_DEFAULT,
    seed_base: int = EVAL_SEED_BASE,
    dt: float | None = None,
    progress_cb: Callable[[int, int], None] | None = None,
) -> tuple[dict[str, Any], list[EpisodeResult]]:
    """Run the fixed deterministic eval set and return (aggregate, per-episode)."""
    if dt is None:
        dt = 1.0 / env.config.agent_hz
    results: list[EpisodeResult] = []
    for i in range(episodes):
        r = run_episode(env, policy, seed=seed_base + i, dt=dt)
        r.eval_episode_id = i
        results.append(r)
        if progress_cb is not None:
            progress_cb(i + 1, episodes)
    aggregate = aggregate_eval_results(results)
    return aggregate, results


def aggregate_eval_results(results: list[EpisodeResult]) -> dict[str, Any]:
    n = len(results)
    outcomes = [r.outcome for r in results]
    n_target_problem = outcomes.count("target_problem")
    n_capture = outcomes.count("capture")
    denom = n - n_target_problem
    capture_times = [r.time_to_capture for r in results if r.time_to_capture is not None]
    miss_dists = [r.min_distance for r in results if r.outcome != "capture"]
    return {
        "episodes": n,
        "capture_rate": n_capture / denom if denom > 0 else float("nan"),
        "time_to_capture_mean": float(np.mean(capture_times)) if capture_times else float("nan"),
        "crash_rate": outcomes.count("crash") / n,
        "out_of_bounds_rate": outcomes.count("out_of_bounds") / n,
        "target_problem_rate": n_target_problem / n,
        "timeout_rate": outcomes.count("timeout") / n,
        "min_distance_mean": float(np.mean(miss_dists)) if miss_dists else float("nan"),
        "return_mean": float(np.mean([r.episode_return for r in results])),
        "mean_action_change_mean": float(np.mean([r.mean_action_change for r in results])),
    }


def collect_trajectory(env: DroneChaseEnv, policy: Policy, seed: int) -> dict[str, Any]:
    """Full per-step trajectory of one episode, for trajectories/ep{i}.npz.

    Columns: t, pursuer_pos/vel (3), target_pos/vel (3), action (3), distance.
    """
    dt = 1.0 / env.config.agent_hz
    obs, _info = env.reset(seed=seed)
    policy.reset()
    done = False
    actions: list[np.ndarray] = []
    while not done:
        action = np.asarray(policy.act(obs), dtype=np.float32)
        actions.append(action)
        obs, _reward, terminated, truncated, info = env.step(action)
        done = terminated or truncated
    pursuer_pos = np.array(env.positions)
    pursuer_vel = np.array(env.velocities)
    target_pos = np.array(env.target_positions)
    target_vel = np.array(env.target_velocities)
    actions_arr = np.array(actions)
    n = len(pursuer_pos)
    # Under action repeat one decision spans several env steps, so the action
    # list is shorter than the per-env-step position track. Expand it so every
    # column of the trajectory file is indexed by the same env-step axis.
    if len(actions_arr) and len(actions_arr) < n:
        reps = int(np.ceil(n / len(actions_arr)))
        actions_arr = np.repeat(actions_arr, reps, axis=0)[:n]
    return {
        "t": np.arange(n) * dt,
        "pursuer_pos": pursuer_pos,
        "pursuer_vel": pursuer_vel,
        "target_pos": target_pos,
        "target_vel": target_vel,
        "action": actions_arr,
        "distance": np.linalg.norm(pursuer_pos - target_pos, axis=1),
        "caught": bool(info.get("is_success", False)),
        "seed": seed,
    }


def timed_eval(
    env: DroneChaseEnv,
    policy: Policy,
    episodes: int = EVAL_EPISODES_DEFAULT,
    seed_base: int = EVAL_SEED_BASE,
) -> tuple[dict[str, Any], list[EpisodeResult], float]:
    """Like run_eval_set but also returns mean per-step inference wall time
    (seconds), measured around policy.act() only — used by eval.py."""
    inference_times: list[float] = []
    orig_act = policy.act

    def timed_act(obs):
        t0 = time.perf_counter()
        a = orig_act(obs)
        inference_times.append(time.perf_counter() - t0)
        return a

    policy.act = timed_act  # type: ignore[method-assign]
    try:
        aggregate, results = run_eval_set(env, policy, episodes=episodes, seed_base=seed_base)
    finally:
        policy.act = orig_act  # type: ignore[method-assign]
    mean_inference_sec = float(np.mean(inference_times)) if inference_times else float("nan")
    return aggregate, results, mean_inference_sec
