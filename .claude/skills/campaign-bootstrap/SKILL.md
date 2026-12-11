---
name: campaign-bootstrap
description: >-
  Starting a new experiment campaign: creating experiments/campaigns/<YYYY-MM>-<slug>/, writing the
  precommitted spec.md (gates, behaviour criteria, seed banks, controls, pinned environment), and
  the cheapest-first verification ladder that must pass before any money or any long run. Load
  whenever a new line of experiments, a new research question, a new rung ladder or a new sweep is
  being set up, before the first launch. Triggers: "new campaign", "I want to test whether", "set
  up an experiment for", "next experiment is", "let's run a sweep on".
---

# Starting a campaign

Nothing is launched before `spec.md` exists — `tools/launch_run.py` refuses, and the refusal is
the point: criteria written after a number exists are not criteria. `experiments/constitution.md`
outranks anything written here or in the spec.

```bash
cp -r experiments/campaigns/TEMPLATE experiments/campaigns/<YYYY-MM>-<slug>
```

Then fill the template's own sections (Why / Ground rules / Behaviour criteria / Baselines /
Rungs / Budget / Non-goals), and add the four blocks below, which the template does not yet carry.
Have `experiment-planner` propose the rung ladder and the numbers; a human approves or edits them.

## Block 1 — seed banks, stated before the first launch

| bank | base | used for |
|---|---|---|
| train | 1, 2, 3 | training |
| eval | 1000 | this campaign's evals |
| reviewer | 5000 | the blind re-eval at each gate |
| verification | 777000 | L3 only, never used to choose anything |

A bank used to make a decision is burnt for verification. Write them down so "fresh seeds" is
checkable rather than declarative.

## Block 2 — precommitted controls, one per hypothesis

For each claim the campaign could end up making, name **the cheapest thing that could produce the
same effect** and schedule it as an arm from the start. Not an argument — an arm.

```
Hypothesis: <X> causes <effect>.
Cheapest alternative explanation: <Y>.
Control arm: <the run that distinguishes them>, cost <N>.
Precommitment: if the control reproduces the effect, the claim is <what it becomes>.
```

This is the one practice in this repo that has never failed (E12d precommitted three branches and
survived; the two entries without a control are the two retractions). Write the branches *and
their readings* before the runs, so a surprising result cannot be re-narrated afterwards.

## Block 3 — pinned environment

```
image / driver: <...>
torch: <...>   sheeprl: <...>   stable-baselines3: <...>   PyFlyt: <...>
precision: <bf16-mixed on Ampere+ ; see E17>
smoke run: <6k steps, ~$0.01, must show N scalar tags and one checkpoint>
```

A months-old GPU recipe is not portable: the September `fp16` recipe died on a fresh torch in
November (`Gradient clipping is not implemented for optimizers handling the unscaling`) and cost
11 h and $1.68 of billed silence. Any campaign resuming an old recipe runs the smoke first and
compares versions against this block.

## Block 4 — artifact contract

State the run-directory schema every run must produce (`scripts/ppo_vs_dreamer/artifact_io.py` is
the reference) and that `tools/check_run_contract.py` must pass before a run counts. Add the
step-counting contract **before either side of a comparison trains**: define `env_steps` once, in
one file, and build both training scripts against it. Retrofitting a shared x-axis is how two
curves quietly stop meaning the same thing.

## Verification ladder — cheapest first, every level exercises more of the stack

1. **Fake trainer** (free, minutes): `tools/launch_run.py --backend fake --fake-profile
   {rising,flat,diverging,nan}` → confirm `run_health.py` returns `healthy/stalled/diverged/dead`
   and that the aggregate gate fires. `--dry-run` prints the plan without touching anything.
2. **Guard rehearsal** (free): `tools/budget_guard.py --state-dir /tmp/guardtest --cap 0.002` with
   a stub vastai CLI; confirm it destroys and latches `KILLED`.
3. **Baselines** (cheap, mandatory): `tools/run_baselines.py --env-config <c> --task <t>
   --episodes 20 --json <report>`. A rung random can solve proves nothing; a rung scripted pursuit
   cannot solve is not winnable by learning. Scripted pursuit's alignment is the reference for what
   "looks like pursuit" means on this config — set the behaviour gates from it, not from taste.
4. **CPU sanity** (free, 1–2 h): real sheeprl, real tfevents, real eval rollouts, few thousand
   steps. Never draw a conclusion from a CPU run; it is for plumbing.
5. **GPU rehearsal** (~$1–2): one instance, easy rung, short ceiling, guard at `--cap 2 --ttl 2`.
   Also where throughput for the cost model is measured.

## Authorizing spend, and the first launch

```bash
bash tools/setup_guard.sh --cap <N> --ttl <H>      # a human starts this; starting it IS the authorization
```

The guard runs from a copy of its code in `~/.dreamer-guard/`, outside this repo, so nothing an
agent edits changes what it does. Then: register before you spend (every run enters `runs.jsonl`
with its config hash *before* an instance exists), respect the concurrency limit, and destroy each
instance as soon as its artifacts are fetched.

For local CPU campaigns the guard is not running and nothing can bill — say so explicitly in
Ground rules, and use the `local-run-launch` skill, which carries the registration and
idempotency rules that `launch_run.py` would otherwise enforce for you.

## Non-goals worth copying into every spec

- No changes to `envs/` code. If a rung seems to need one, halt for human review.
- No hyperparameter tuning beyond the fixed config. **If a rung cannot learn without tuning,
  journal it and stop that axis** — DreamerV3's whole claim is one fixed config across 150+ tasks,
  so needing tuning is evidence about the task.
- No editing a criterion, ever. Two overrides per campaign, on the record, via
  `tools/request_override.py`.
