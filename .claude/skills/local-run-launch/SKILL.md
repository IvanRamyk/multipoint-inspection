---
name: local-run-launch
description: >-
  Launching training locally (no vast.ai): PPO via scripts/train_ppo.py, local sheeprl, sweeps and
  arms driven by scripts/ppo_vs_dreamer/orchestration/launch_*.sh. Carries the run contract that
  tools/launch_run.py would otherwise enforce — registration before launch, idempotent launchers,
  normalizer statistics on disk, scenario tags, artifact validation. Load before starting any local
  run, adding a seed or an arm to an existing sweep, or writing a new launcher. Triggers: "train
  PPO", "launch locally", "add a seed", "new arm", "run the sweep", "another level of the ladder".
---

# Launching a local run

`tools/launch_run.py` is sheeprl-only, so every local run — the whole PPO campaign — bypasses the
registration, idempotency and budget machinery. That bypass is where E6–E17's data-integrity bugs
came from, not from the science. These are the five rules that replace it.

Local CPU runs cannot bill, so there is no guard and no headroom check. Everything else applies.

## 1. Register before you launch

`runs.jsonl` is the campaign's ledger and the only thing that survives a lost session. A run that
is registered afterwards cannot prove its config was not edited mid-flight — the 2026-11 campaign
says so about itself, on the record.

```python
# tools/_state.py — the ledger API
config_hash(env_config_path, overrides)   # env YAML bytes + sorted overrides, seed removed
append_run(campaign, record)              # before the process starts
update_run(campaign, run_id, **fields)    # status, best capture, stop_reason
journal(campaign, message)                # one line per decision, with the evidence path
```

Record at minimum: `run_id` (`<RUNG>-<label>-s<seed>`), `rung`, `config_hash`, `seed`, the exact
command line, `status`, and the artifact dir. The hash joins the seeds of one cell, so a
re-launched covered cell is detectable.

## 2. The launcher refuses; the caller does not remember

Sweeps grow, so launchers get re-run. One re-run of `launch_match.sh` restarted seed 1 of two arms
**into the artifact directories of the still-running originals**: it appended a 0%-capture row at
75k steps to a finished 1.5M `eval.csv` and overwrote `best.zip` with untrained weights. The
corruption is silent and plausible — a stray low row reads as a collapsed run, a clobbered
`best.zip` evaluates at 0% and reads as a bad arm.

Therefore:

- Every launcher dispatches on `$1` **and** refuses to start a seed whose `metrics/eval.csv`
  already exists (`--overwrite` is explicit and never the default).
- An append-only artifact plus a re-runnable launcher is a data-integrity bug waiting to happen:
  **make the writer refuse, not the caller remember.**
- A new arm or seed is a new guarded branch in the launcher, and the earlier lines stay guarded.
- Recovery, if it happens anyway: drop rows whose `env_steps` regresses, restore `best.zip` from
  the surviving `step_<N>.zip`, and journal it.

## 3. The policy must be loadable outside the training process

**A result you cannot re-measure outside the training process is not yet a result.** Every PPO arm
runs behind `VecNormalize`; the in-loop eval normalised with live in-memory statistics and nothing
wrote them to disk, so `eval_common.load_ppo_policy` fed raw observations to policies that expect
normalised ones — scoring ~0% and reporting it as a real measurement. Two headline seeds can
never be independently verified because the statistics only ever existed in a process that exited.

- Save normalizer statistics **per checkpoint tag** (`obs_rms` drifts; one shared file
  mis-normalises every tag but the last).
- The loader **refuses** rather than returning a garbage-scoring policy when the run's own
  `config.yaml` says normalisation was used and the file is absent.
- As soon as a training loop evaluates its own policy, confirm an **external** script reproduces
  that number on a throwaway checkpoint. Doing that surfaced a second bug code review had missed
  (`VecNormalize.load(path, venv=None)` raises in SB3 2.9.2).

## 4. Everything that changes the number goes in the name

Eval cells are named `<arm>-s<seed>_<scenario_tag>`, and the tag carries **every** perturbation
axis — including the ones that feel like defaults. The retracted E12 is identifiable only by an
absence: cells with no `@dims` field in the tag were measured with noise on all 15 state dims
(three of which are constant-zero wind, which VecNormalize amplified ~10000×). If an axis is not
in the tag, a contaminated cell is indistinguishable from a clean one forever.

Same for arms: `purev3`, `lrdecay`, `prox`, `fs4`, `lstm` — the directory name says what the arm
*is*, so a reader never has to reconstruct it from a launcher.

## 5. Validate the artifacts before the run counts

```bash
./venv/bin/python tools/check_run_contract.py <run_dir>      # exits non-zero on a violation
```

The contract (`scripts/ppo_vs_dreamer/artifact_io.py` is the reference implementation):

```
runs/{algo}/{seed}/
  config.yaml     full merged config: env + reward + spaces + budget + seed
  run_info.json   git commit, package versions, hardware, timing, param count
  metrics/train.csv, metrics/eval.csv        monotone env_steps, no regressions
  eval_episodes/step_{N}.jsonl               per-episode outcome, not just the rate
  checkpoints/    final + best + step_{N}    a spread, never only the latest
  normalizer/     per checkpoint tag         (if the run normalises observations)
  trajectories/   N fixed episodes of the final checkpoint
  logs/           stdout/stderr + tfevents
```

`run_info.json`'s versions are what makes an infrastructure failure diagnosable as one — E17 was a
torch regression, identifiable only because the versions were recorded.

## The commands

```bash
# PPO, one seed. Reward wrappers are TRAINING-only and never touch the eval env.
./venv/bin/python scripts/train_ppo.py --seed 1 --total-steps 2000000 --num-envs 8 \
  --config-path configs/target/chase_pursuit_big_v3.yaml \
  --eval-frac 0.05 --eval-episodes 100 --checkpoint-frac 0.10 --out-root <arm dir>

# Local sheeprl (debug only — ~12-60 env-steps/min; never a source of a conclusion)
./venv/bin/python scripts/train_dreamer.py exp=drone_chase_fast_S \
  env.wrapper.config_path=configs/target/<rung>.yaml

# Retroactive registration, when a run escaped rule 1 anyway
./venv/bin/python scripts/register_ppo_campaign.py --dry-run
```

Concurrency on the 14-core box: ~5 training processes, but `SubprocVecEnv` blocks on IPC, so 4
concurrent runs leave the cores ~50% idle and RAM is the binding constraint. More parallel arms
than that buys nothing.

After launch, do not watch the curve yourself — the arm is not judgeable until the step axis
reaches the regime where capture moves (~800k–1.1M here). Dispatch `curve-reader`, and read
`evidence-tier` before calling any number a result.
