#!/usr/bin/env python3
"""Retroactively register the PPO-vs-DreamerV3 runs into the repo's standard
campaign state (`runs.jsonl` + `journal.md`), which they bypassed.

Why this script exists: `tools/launch_run.py` can only launch sheeprl
(`--exp <sheeprl experiment config>`), so PPO runs were started directly via
`scripts/train_ppo.py` and never entered `runs.jsonl`. That breaks rule 1 of
the constitution ("register before you spend"). This reconstructs the records
from each run's own `config.yaml` / `run_info.json` and appends them through
the normal `tools/_state.py` API — tools/ is IMPORTED, never modified.

Idempotent: a run already present in runs.jsonl is skipped.

    ./venv/bin/python scripts/register_ppo_campaign.py            # register
    ./venv/bin/python scripts/register_ppo_campaign.py --dry-run  # preview
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "tools"))

import _state as st  # noqa: E402  — repo's own campaign-state API, imported read-only

CAMPAIGN = "2026-11-ppo-vs-dreamer"
RESULTS = PROJECT_ROOT / "results/ppo_vs_dreamer"

# Which results subtree belongs to which rung of the spec.
RUNG_OF_DIR = {
    "runs": "BASE",
    "ablation_v1": "ABL-V1",
    "ablation_radius": "ABL-R5",
    "ablation_gamma": "ABL-GAMMA",
    "ablation_explore": "ABL-EXPLORE",
    "ppo_fix": "FIX",
    "ppo_prox": "FIX-REWARD",
    "ppo_log": "FIX-REWARD",
}


def find_run_dirs() -> list[tuple[str, str, Path]]:
    """Yield (rung, label, run_dir) for every run that produced a config.yaml.

    Layouts differ by depth:
        runs/ppo/1                      -> (group, algo, seed)
        ppo_prox/p_c200_s1/ppo/1        -> (group, arm, algo, seed)
    The algo segment must enter the label, otherwise `runs/ppo/1` and
    `runs/dreamer_v3/1` collapse to the same run_id and one silently
    overwrites the other.
    """
    out: list[tuple[str, str, Path]] = []
    for cfg in sorted(RESULTS.rglob("config.yaml")):
        run_dir = cfg.parent
        rel = run_dir.relative_to(RESULTS).parts
        if len(rel) < 3 or rel[0] not in RUNG_OF_DIR:
            continue
        if len(rel) == 3:            # group / algo / seed
            arm, algo_dir = rel[0], rel[1]
        else:                        # group / arm / algo / seed
            arm, algo_dir = rel[1], rel[2]
        # The DreamerV3 side is not a PPO rung — it is the reference backfill.
        rung = "BACKFILL" if algo_dir == "dreamer_v3" else RUNG_OF_DIR[rel[0]]
        label = algo_dir if algo_dir == "dreamer_v3" else arm
        out.append((rung, label, run_dir))
    return out


def build_record(rung: str, label: str, run_dir: Path) -> dict | None:
    cfg = yaml.safe_load((run_dir / "config.yaml").read_text())
    info_path = run_dir / "run_info.json"
    info = json.loads(info_path.read_text()) if info_path.exists() else {}

    algo = cfg.get("algo", "ppo")
    seed = cfg.get("seed")
    env_cfg = cfg.get("env", {}).get("config_path", "")
    hp = cfg.get("algo_hyperparams", {}) or {}

    # Reconstruct the CLI-equivalent overrides so config_hash is meaningful.
    overrides = [f"seed={seed}", f"total_steps={cfg.get('budget',{}).get('total_env_steps')}"]
    for key in ("vecnormalize", "action_repeat", "closing_speed_coef",
                "proximity_coef", "proximity_scale", "proximity_form",
                "gamma", "ent_coef", "use_sde", "n_steps"):
        if key in hp and hp[key] not in (None, False, 0, 0.0):
            overrides.append(f"{key}={hp[key]}")
    eval_cfg = cfg.get("eval", {}).get("config_path")
    if eval_cfg and eval_cfg != env_cfg:
        overrides.append(f"eval_config={eval_cfg}")

    env_path = PROJECT_ROOT / env_cfg if env_cfg else None
    try:
        cfg_hash = st.config_hash(env_path, overrides) if env_path and env_path.exists() else "sha256:unavailable"
        env_sha = st.file_sha256(env_path) if env_path and env_path.exists() else ""
    except Exception:
        cfg_hash, env_sha = "sha256:unavailable", ""

    # Status + eval summary from the run's own eval.csv.
    eval_csv = run_dir / "metrics" / "eval.csv"
    eval_block, status = None, "launched"
    if eval_csv.exists():
        import csv
        rows = list(csv.DictReader(open(eval_csv)))
        if rows:
            def f(r, k):
                try: return float(r[k])
                except Exception: return float("nan")
            best = max(rows, key=lambda r: f(r, "capture_rate"))
            status = ("evaluated" if (info.get("end_time_utc") or algo == "dreamer_v3")
                      else "training")
            eval_block = {
                "path": str(eval_csv.relative_to(PROJECT_ROOT)),
                "best_capture_rate": f(best, "capture_rate"),
                "best_at_env_steps": int(f(best, "env_steps")),
                "final_capture_rate": f(rows[-1], "capture_rate"),
                "episodes": int(f(rows[-1], "episodes")),
                "eval_seed_base": cfg.get("eval", {}).get("seed_base", 100000),
            }

    run_id = f"{rung}-{label}-s{seed}" if label != rung else f"{rung}-s{seed}"
    return {
        "run_id": run_id,
        "campaign": CAMPAIGN,
        "rung": rung,
        "backend": "local",
        "algo": algo,
        "env_config": env_cfg,
        "env_config_sha256": env_sha,
        "overrides": overrides,
        "config_hash": cfg_hash,
        "seed": seed,
        "instance_id": None,
        "host": None,
        "port": None,
        "remote_run_dir": None,
        "local_run_dir": str(run_dir.relative_to(PROJECT_ROOT)),
        "started_at": info.get("start_time_utc", ""),
        "ended_at": info.get("end_time_utc", ""),
        "wall_time_sec": info.get("wall_time_sec"),
        "status": status,
        "stop_reason": None,
        "cost_usd_est": 0.0,
        "registered_retroactively": True,
        "eval": eval_block,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    existing = {r["run_id"] for r in st.read_runs(CAMPAIGN)}
    found = find_run_dirs()
    new, skipped = [], 0
    for rung, label, run_dir in found:
        rec = build_record(rung, label, run_dir)
        if rec is None:
            continue
        if rec["run_id"] in existing:
            skipped += 1
            continue
        new.append(rec)
        existing.add(rec["run_id"])

    print(f"знайдено каталогів ранів: {len(found)} | нових: {len(new)} | вже зареєстровано: {skipped}")
    for r in new:
        ev = r["eval"]
        best = f"{ev['best_capture_rate']:.0%}" if ev else "—"
        print(f"  {r['run_id']:34} {r['rung']:12} best={best:>5}  {r['status']}")

    if args.dry_run:
        print("\n(dry-run — нічого не записано)")
        return

    for r in new:
        st.append_run(CAMPAIGN, r)
        ev = r["eval"]
        if ev:
            st.journal(CAMPAIGN,
                       f"register(retro) {r['run_id']}: best capture={ev['best_capture_rate']:.0%} "
                       f"@{ev['best_at_env_steps']} steps, final={ev['final_capture_rate']:.0%} "
                       f"({ev['episodes']} eps, seed base {ev['eval_seed_base']}) -> {ev['path']}")
        else:
            st.journal(CAMPAIGN, f"register(retro) {r['run_id']}: no eval.csv yet, status={r['status']}")
    print(f"\nзареєстровано {len(new)} ранів у {st.runs_path(CAMPAIGN)}")


if __name__ == "__main__":
    main()
