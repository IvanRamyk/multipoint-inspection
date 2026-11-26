#!/usr/bin/env python3
"""Deployment footprint: what each algorithm actually costs ON THE AIRCRAFT.

Why this is a different question from "model size". Every size comparison in
E6-E9 counted TRAINING parameters, which flatters neither side honestly:

  * DreamerV3's 9.7M trainable params are mostly NOT flown. The decoder
    (`observation_model`), the reward head, the continue head, the critic and
    its EMA target, and the RSSM's prior (`transition_model`) exist to train
    the thing and to imagine rollouts. Acting on a real observation needs only
    encoder -> RSSM recurrent step -> RSSM posterior -> actor.
  * PPO's critic is likewise training-only; only the `pi` trunk and the action
    head fly.

So "equal hardware requirements" means matching the INFERENCE path, not the
checkpoint. This script measures that path three ways, because params alone do
not determine what board you need:

  params_onboard  - parameters on the inference path (what you must store)
  rss_delta_mb    - resident memory the loaded policy actually adds (what you
                    must have RAM for; includes the framework's own tensors)
  latency_ms      - mean wall time of one act() call, measured by the shared
                    harness's timed_eval, over real episodes (what bounds your
                    control rate — the task runs at 30 Hz, so the budget is
                    33.3 ms/step and anything above that cannot fly at all)

Latency is the one that actually decides deployability, and it is the one
param counts predict worst: DreamerV3's recurrent step is sequential and must
run every control tick, while PPO's MLP is a single batched forward.

    ./venv/bin/python scripts/analysis/deploy_footprint.py
    ./venv/bin/python scripts/analysis/deploy_footprint.py --episodes 10
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np  # noqa: E402
import torch  # noqa: E402

# Which DreamerV3 submodules are on the ACTING path. Everything absent from
# this set is a training/imagination cost and never ships.
#   encoder                     obs -> embedding
#   rssm.recurrent_model        GRU step (prev state, prev action) -> h
#   rssm.representation_model   posterior z from (h, embedding)  [real obs]
#   rssm.initial_recurrent_state
#   actor                       (h, z) -> action
# Deliberately EXCLUDED, with reasons:
#   rssm.transition_model       the PRIOR; used to imagine, not to act on a
#                               real observation (the posterior supersedes it)
#   observation_model           decoder — reconstruction loss only
#   reward_model/continue_model heads used inside imagination
#   critic/target_critic        value learning only
DREAMER_ONBOARD = {
    "encoder",
    "rssm.recurrent_model",
    "rssm.representation_model",
    "rssm.initial_recurrent_state",
    "actor",
}


def rss_mb() -> float:
    """PEAK resident set size of THIS process, in MB.

    Peak is monotonic per process, so measuring several arms in one process
    makes every delta after the first meaningless (the second arm looks like it
    costs ~2 MB because the first already grew the high-water mark). Each arm is
    therefore measured in its own subprocess — see `--measure-one`.
    """
    try:
        import resource
        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        # macOS reports bytes, Linux reports kilobytes.
        return peak / (1024 * 1024) if sys.platform == "darwin" else peak / 1024
    except Exception:
        return float("nan")


def dreamer_param_split(ckpt_path: Path) -> tuple[dict[str, int], int, int]:
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    groups: dict[str, int] = {}

    def add(prefix: str, sd: dict) -> None:
        for k, v in sd.items():
            if not hasattr(v, "numel"):
                continue
            name = prefix or k.split(".")[0]
            if prefix == "":
                top = k.split(".")[0]
                name = f"rssm.{k.split('.')[1]}" if top == "rssm" else top
            groups[name] = groups.get(name, 0) + v.numel()

    add("", ck["world_model"])
    for mod in ("actor", "critic", "target_critic"):
        if mod in ck:
            add(mod, ck[mod])
    onboard = sum(n for g, n in groups.items() if g in DREAMER_ONBOARD)
    trainable = sum(n for g, n in groups.items() if g != "target_critic" and g != "moments")
    return groups, onboard, trainable


def ppo_param_split(zip_path: Path) -> tuple[int, int]:
    """Return (actor-path params, total policy params) for an SB3 PPO zip."""
    from stable_baselines3 import PPO
    model = PPO.load(str(zip_path), device="cpu")
    total, actor = 0, 0
    for name, p in model.policy.named_parameters():
        total += p.numel()
        # flown: shared feature extractor + policy trunk + action head + log_std.
        # NOT flown: value trunk (`mlp_extractor.value_net`) and `value_net`.
        if "value_net" in name:
            continue
        actor += p.numel()
    del model
    return actor, total


def measure_latency(kind: str, ckpt: Path, episodes: int, run_config: str | None) -> tuple[float, float, float]:
    """Returns (latency_ms, capture_rate, peak_rss_mb). Runs IN-PROCESS; call
    via `measure_in_subprocess` so the RSS figure is attributable to one arm."""
    from scripts.ppo_vs_dreamer.eval_common import (
        build_chase_env, load_ppo_policy, load_dreamer_policy, timed_eval,
    )
    env = build_chase_env("configs/target/chase_pursuit_big_v3.yaml")
    policy = (load_ppo_policy(str(ckpt)) if kind == "ppo"
              else load_dreamer_policy(str(ckpt), run_config))
    agg, _, mean_sec = timed_eval(env, policy, episodes=episodes)
    env.close()
    return mean_sec * 1000.0, agg.get("capture_rate", float("nan")), rss_mb()


def measure_in_subprocess(kind: str, ckpt: Path, episodes: int,
                          run_config: str | None) -> tuple[float, float, float]:
    """Re-exec this file for a single arm so peak RSS reflects that arm alone."""
    import json
    import subprocess
    cmd = [sys.executable, str(Path(__file__).resolve()), "--measure-one", kind,
           "--ppo-ckpt", str(ckpt), "--episodes", str(episodes)]
    if run_config:
        cmd += ["--dreamer-run-config", run_config]
    env = {**os.environ, "PYTHONWARNINGS": "ignore"}
    out = subprocess.run(cmd, capture_output=True, text=True, env=env, timeout=1800)
    for line in reversed(out.stdout.splitlines()):
        if line.startswith("MEASURE_JSON "):
            d = json.loads(line[len("MEASURE_JSON "):])
            return d["latency_ms"], d["capture_rate"], d["peak_rss_mb"]
    raise RuntimeError((out.stderr or out.stdout)[-400:].strip() or "no MEASURE_JSON emitted")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--episodes", type=int, default=10,
                    help="episodes per arm for the latency measurement (capture rate from "
                         "this few episodes is indicative only — quote eval.csv for that)")
    ap.add_argument("--dreamer-ckpt", default="resume_ckpts/best_332k_994pct.ckpt")
    ap.add_argument("--dreamer-run-config", default="resume_ckpts/version_0/config.yaml")
    ap.add_argument("--ppo-ckpt", default="results/ppo_vs_dreamer/cap/rep1/ppo/1/checkpoints/best.zip")
    ap.add_argument("--skip-latency", action="store_true")
    ap.add_argument("--measure-one", choices=["ppo", "dreamer"], default=None,
                    help="internal: measure a single arm and print one MEASURE_JSON line")
    args = ap.parse_args()

    if args.measure_one:
        import json
        ms, cap, peak = measure_latency(
            args.measure_one, Path(args.ppo_ckpt), args.episodes,
            args.dreamer_run_config if args.measure_one == "dreamer" else None)
        print("MEASURE_JSON " + json.dumps(
            {"latency_ms": ms, "capture_rate": cap, "peak_rss_mb": peak}))
        return

    dck = PROJECT_ROOT / args.dreamer_ckpt
    groups, d_onboard, d_trainable = dreamer_param_split(dck)

    print("=== DreamerV3-S parameter split (read from the checkpoint)")
    print(f"{'module':<34} {'params':>12}   flown?")
    for g, n in sorted(groups.items(), key=lambda kv: -kv[1]):
        if g == "moments":
            continue
        print(f"  {g:<32} {n:>12,}   {'YES' if g in DREAMER_ONBOARD else 'no (train only)'}")
    print(f"  {'-> ONBOARD (inference path)':<32} {d_onboard:>12,}")
    print(f"  {'-> trainable total':<32} {d_trainable:>12,}")

    pck = PROJECT_ROOT / args.ppo_ckpt
    rows = []
    if pck.exists():
        p_actor, p_total = ppo_param_split(pck)
        print(f"\n=== PPO (cap/rep1, net_arch 256,256)")
        print(f"  {'-> ONBOARD (pi + action head)':<32} {p_actor:>12,}")
        print(f"  {'-> policy total (incl. critic)':<32} {p_total:>12,}")
        print(f"\n  onboard ratio Dreamer/PPO: {d_onboard / max(1, p_actor):.1f}x")
        rows.append(("ppo rep1 256,256", "ppo", pck, p_actor))
    rows.append(("dreamer_v3 S", "dreamer", dck, d_onboard))

    # Any parameter-matched PPO arms that have produced a checkpoint yet.
    for arm in ("match_pol", "match_tot"):
        c = PROJECT_ROOT / f"results/ppo_vs_dreamer/cap/{arm}/ppo/1/checkpoints/best.zip"
        if c.exists():
            a, _ = ppo_param_split(c)
            rows.append((f"ppo {arm}", "ppo", c, a))

    if args.skip_latency:
        return

    print(f"\n=== Inference cost on this machine ({args.episodes} episodes/arm, CPU, "
          f"one subprocess per arm)")
    print(f"{'arm':<22} {'onboard params':>15} {'latency/step':>13} "
          f"{'of 33.3ms budget':>17} {'peak RSS':>9}")
    for label, kind, ckpt, onboard in rows:
        try:
            ms, cap, peak = measure_in_subprocess(
                kind, ckpt, args.episodes,
                str(PROJECT_ROOT / args.dreamer_run_config) if kind == "dreamer" else None)
            print(f"{label:<22} {onboard:>15,} {ms:>10.2f} ms {ms / 33.3:>16.1%} "
                  f"{peak:>7.0f}MB")
        except Exception as e:
            print(f"{label:<22} {onboard:>15,}   FAILED: {type(e).__name__}: {e}")

    print("\nThe 33.3 ms budget is one control tick at the task's 30 Hz. Params say what you must\n"
          "store; latency says whether it can close the loop at all. Peak RSS includes the whole\n"
          "Python+torch+PyBullet process, so treat the DIFFERENCE between arms as the model cost,\n"
          "not the absolute figure.")


if __name__ == "__main__":
    main()
