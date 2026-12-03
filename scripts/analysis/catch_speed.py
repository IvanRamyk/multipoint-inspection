"""PPO vs DreamerV3 on the base chase task: who catches faster, and flies less?

Original task — no obstacles, no camera, state-only (chase_pursuit_big_v3).
Both policies run on the SAME seeds (same spawn, same target route), so catch
time and path length are directly comparable. Reported on the episodes BOTH
caught, so neither is credited for an episode the other missed.

    <venv>/bin/python scripts/analysis/catch_speed.py --episodes 50
"""
import argparse
import os
import sys
from pathlib import Path

import numpy as np
import torch
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

REPO = Path("/Users/ivan.ramyk/dev/personal/dreamer")
sys.path.insert(0, str(REPO))

from omegaconf import OmegaConf  # noqa: E402
from lightning.fabric import Fabric  # noqa: E402
import gymnasium as gym  # noqa: E402
from envs.core.config import EnvConfig  # noqa: E402
from envs.tasks.drone_chase_env import DroneChaseEnv  # noqa: E402
from envs.sheeprl_wrapper import SheepRLCompatWrapper  # noqa: E402
from sheeprl.algos.dreamer_v3.agent import build_agent  # noqa: E402
from scripts.ppo_vs_dreamer.eval_common import load_ppo_policy  # noqa: E402

CFG = "configs/target/chase_pursuit_big_v3.yaml"
PPO_CKPT = "results/ppo_vs_dreamer/cap/purev3_lrdecay/ppo/2/checkpoints/best.zip"
DRM_CKPT = ("logs/runs/dreamer_v3/DroneChase-sheeprl-v0/"
            "2026-09-09_12-18-20_dreamer_v3_DroneChase-sheeprl-v0_1/version_0/"
            "checkpoint/ckpt_334000_0.ckpt")
OUT = REPO / "results" / "catch_speed"


def make_dreamer_actor(env):
    ck = REPO / DRM_CKPT
    cfg = OmegaConf.load(ck.parent.parent / "config.yaml")
    fab = Fabric(devices=1, accelerator="cpu", num_nodes=1)
    st = fab.load(str(ck))
    obs_space = gym.spaces.Dict({"state": env.observation_space["state"]})
    _, _, _, _, pl = build_agent(
        fab, [env.action_space.shape[0]], True, cfg, obs_space,
        world_model_state=st["world_model"], actor_state=st["actor"])
    pl.num_envs = 1
    pl.eval()
    ashape = env.action_space.shape

    def act(o):
        t = {"state": torch.from_numpy(o["state"].copy()).float().view(1, 1, -1)}
        with torch.no_grad():
            a = pl.get_actions(t, greedy=True)
        return torch.stack(a, -1).cpu().numpy().reshape(ashape)

    return act, pl


def run(env, act, reset_fn, seed, max_steps, dt):
    o, _ = env.reset(seed=seed)
    reset_fn()
    pos = [o["state"][:3].copy()]
    done = False
    steps = 0
    caught = False
    while not done and steps < max_steps:
        o, r, term, trunc, info = env.step(act(o))
        pos.append(o["state"][:3].copy())
        steps += 1
        done = term or trunc
        caught = bool(info.get("is_success", False))
    pos = np.array(pos)
    path = float(np.sum(np.linalg.norm(np.diff(pos, axis=0), axis=1)))
    return caught, steps, steps * dt, path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", type=int, default=50)
    ap.add_argument("--seed-base", type=int, default=7000)
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)

    raw = DroneChaseEnv(config=EnvConfig.from_yaml(str(REPO / CFG)))
    env = SheepRLCompatWrapper(raw)
    dt = 1.0 / raw.config.agent_hz
    maxs = raw.config.max_episode_steps

    ppo = load_ppo_policy(str(REPO / PPO_CKPT))
    drm_act, drm_pl = make_dreamer_actor(env)

    arms = {
        "PPO": (lambda o: ppo.act(o), ppo.reset),
        "DreamerV3": (drm_act, drm_pl.init_states),
    }
    data = {k: {"caught": {}, "time": {}, "path": {}} for k in arms}
    for ep in range(args.episodes):
        seed = args.seed_base + ep
        for name, (act, reset_fn) in arms.items():
            c, steps, t, path = run(env, act, reset_fn, seed, maxs, dt)
            data[name]["caught"][seed] = c
            if c:
                data[name]["time"][seed] = t
                data[name]["path"][seed] = path
    env.close()

    common = sorted(set(data["PPO"]["time"]) & set(data["DreamerV3"]["time"]))
    print(f"\n=== base chase task (no obstacles, state-only), {args.episodes} "
          f"episodes, same seeds ===")
    print(f"caught by BOTH: {len(common)}\n")
    print(f"{'policy':>12} {'success':>8} {'catch time':>12} {'path length':>13}")
    rows = {}
    for k in arms:
        sr = 100 * np.mean(list(data[k]["caught"].values()))
        t = np.mean([data[k]["time"][s] for s in common]) if common else float("nan")
        p = np.mean([data[k]["path"][s] for s in common]) if common else float("nan")
        rows[k] = (t, p)
        print(f"{k:>12} {sr:>6.0f}% {t:>10.1f}s {p:>11.1f}m")

    if common:
        dt_, dp_ = rows["DreamerV3"], rows["PPO"]
        faster = "PPO" if rows["PPO"][0] < rows["DreamerV3"][0] else "DreamerV3"
        shorter = "PPO" if rows["PPO"][1] < rows["DreamerV3"][1] else "DreamerV3"
        print(f"\nfaster to catch: {faster};  shorter path: {shorter}")

    # Paired scatter: each dot one seed both caught; below diagonal = PPO quicker.
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 5.2), layout="constrained")
    for ax, key, lab, unit in ((a1, "time", "catch time", "s"),
                               (a2, "path", "path length", "m")):
        xp = [data["PPO"][key][s] for s in common]
        yd = [data["DreamerV3"][key][s] for s in common]
        lim = max(max(xp or [1]), max(yd or [1])) * 1.1
        ax.plot([0, lim], [0, lim], "--", color="#999", lw=1)
        ax.scatter(xp, yd, s=28, color="#1f77b4", alpha=0.7)
        ax.set_xlabel(f"PPO  {lab} ({unit})")
        ax.set_ylabel(f"DreamerV3  {lab} ({unit})")
        ax.set_title(lab)
        ax.set_xlim(0, lim); ax.set_ylim(0, lim); ax.set_aspect("equal")
        ax.text(0.5 * lim, 0.06 * lim, "below line = PPO quicker",
                fontsize=9, color="#666", ha="center")
    fig.suptitle("Base chase: PPO vs DreamerV3, same seeds", fontsize=13)
    fig.savefig(OUT / "catch_speed.png", dpi=140)
    print(f"\nwrote {OUT / 'catch_speed.png'}")


if __name__ == "__main__":
    main()
