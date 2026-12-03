"""Find the pillar density that obstructs the pursuer without breaking the task.

Runs the BLIND scripted lead-pursuit controller (it knows the target position
but cannot perceive pillars) at several densities. The density we want is the
one where capture drops meaningfully from its obstacle-free ~96% -- driven by
collisions, not timeouts -- but the task stays winnable. That is the regime
where a policy that CAN see the pillars (vision) has something to gain.

    <venv>/bin/python vision_obstacles/calibrate_density.py --episodes 20
"""

import argparse
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from envs.core.config import EnvConfig  # noqa: E402
from envs.tasks.drone_chase_env import DroneChaseEnv  # noqa: E402
from scripts.eval_target import pursuit_action  # noqa: E402

CFG = os.path.join(ROOT, "configs", "target", "chase_vision_obstacles.yaml")


def run_density(n_obstacles: int, episodes: int, seed_base: int) -> dict:
    cfg = EnvConfig.from_yaml(CFG)
    cfg.num_obstacles = n_obstacles
    cfg.observe_depth = False  # scripted controller does not use the camera; skip the render cost
    env = DroneChaseEnv(config=cfg)
    caught = crashed = timed = 0
    steps_to_catch = []
    for i in range(episodes):
        obs, _ = env.reset(seed=seed_base + i)
        done = False
        n = 0
        while not done:
            obs, r, term, trunc, info = env.step(pursuit_action(obs))
            done = term or trunc
            n += 1
        if info["is_success"]:
            caught += 1
            steps_to_catch.append(n)
        elif term:
            crashed += 1
        else:
            timed += 1
    env.close()
    return {
        "n": n_obstacles,
        "capture": 100 * caught / episodes,
        "crash": 100 * crashed / episodes,
        "timeout": 100 * timed / episodes,
        "mean_steps": float(np.mean(steps_to_catch)) if steps_to_catch else float("nan"),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", type=int, default=20)
    ap.add_argument("--densities", type=int, nargs="+", default=[0, 10, 20, 30, 40])
    ap.add_argument("--seed-base", type=int, default=1000)
    args = ap.parse_args()

    print(f"blind scripted pursuit, {args.episodes} episodes per density\n")
    print(f"{'pillars':>8} {'capture':>9} {'crash':>7} {'timeout':>8} {'steps':>8}")
    rows = []
    for n in args.densities:
        r = run_density(n, args.episodes, args.seed_base)
        rows.append(r)
        print(f"{r['n']:>8} {r['capture']:>8.0f}% {r['crash']:>6.0f}% "
              f"{r['timeout']:>7.0f}% {r['mean_steps']:>8.0f}")

    # The sweet spot: capture in [60, 80], crash the dominant failure.
    good = [r for r in rows if 55 <= r["capture"] <= 82 and r["crash"] >= r["timeout"]]
    print()
    if good:
        best = min(good, key=lambda r: abs(r["capture"] - 70))
        print(f"-> suggested density: {best['n']} pillars "
              f"(capture {best['capture']:.0f}%, crash {best['crash']:.0f}%)")
    else:
        print("-> no density landed in the [55,82]% crash-dominated band; "
              "widen the sweep or adjust band geometry.")


if __name__ == "__main__":
    main()
