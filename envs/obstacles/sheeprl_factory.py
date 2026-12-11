"""sheeprl factory for the pillar-field chase task.

Lives here rather than in :mod:`envs.sheeprl_wrapper` so the obstacle campaign
stays additive — that module is on the code path of every existing task,
including the one that produced E5. sheeprl resolves ``wrapper._target_``
through Hydra by import path, so a factory anywhere importable works, and
``cfg.env.id`` only needs to be a Gymnasium registration when something calls
``gym.spec`` on it — sheeprl's ``make_env`` wraps that call in a try/except and
falls back to an empty spec, so no entry in ``envs/__init__.py`` is needed
either.

The observation wrapper and the video-recorder helper are imported from
``envs.sheeprl_wrapper`` rather than copied: duplicating the uint8 depth
conversion would be a second definition of the observation contract, and two
definitions drift.
"""

from __future__ import annotations

import gymnasium as gym

from envs.sheeprl_wrapper import SheepRLCompatWrapper, _maybe_record
from envs.tasks.drone_obstacle_chase_env import DroneObstacleChaseEnv


def make_drone_obstacle_chase_env(
    config_path: str = "configs/target/chase_pillars_l1.yaml",
    render_mode: str | None = None,
    record_video_every: int = 0,
    record_video_dir: str = "results/training_videos",
    record_video_max: int = 0,
    record_video_3d: bool = True,
    record_video_nest_under_run: bool = True,
    **kwargs,
) -> gym.Env:
    """Build the obstacle chase task for sheeprl's Hydra instantiation.

    Args:
        config_path: path to an :class:`envs.obstacles.config.ObstacleEnvConfig`
            YAML, relative to the sheeprl process CWD (the repo root locally,
            ``/workspace/dreamer`` on a vast.ai box).
        render_mode: ``"human"`` opens a PyBullet GUI; normally None.
        record_video_every: record an episode video every N episodes; 0 is off.
        record_video_dir: where episode videos are written.
        record_video_max: cap on the number of recorded videos.
        record_video_3d: render the 3-D view rather than top-down.
        record_video_nest_under_run: nest video output under the run directory.

    Returns:
        The wrapped environment, ready for sheeprl.
    """
    env = DroneObstacleChaseEnv(config_path=config_path, render_mode=render_mode)
    env = SheepRLCompatWrapper(env)
    return _maybe_record(
        env, record_video_every, record_video_dir, record_video_max,
        record_video_3d, record_video_nest_under_run,
    )
