# Campaign: chase through a pillar field

Status: **L0–L2 passed. HUMAN REVIEW NEEDED before L3** — the next step changes
`envs/` code (constitution §2). Nothing has been launched; no budget authorized.

## Why

The two-drone chase is solved in open air (~99.3%, E5). The obvious next
question is whether a world model that has learned interception can also learn
to keep a lethal static environment out of its flight path — and whether depth
perception is what carries that, or whether the policy simply learns a
conservative prior.

A showable result is either: DreamerV3 keeps interception near its open-air rate
while driving obstacle crashes to near zero, or it trades one against the other
in a way we can characterise. A clean negative ("depth does not help; the policy
learns an avoidance prior and ignores the camera") is a result, and the obs
ablation is precommitted to detect exactly that.

## Ground rules

- **Nothing is launched until the env diff below is reviewed and merged by a human.**
- Budget: not yet authorized. No guard is running; nothing can bill.
- Task: `chase`, experiment config `exp=drone_chase` (vision — the CNN encoder
  returns, so `drone_chase_fast_S` does NOT apply).
- Fixed training config across every rung, so rungs stay comparable.
- Baselines before any training launch: `tools/run_baselines.py`, plus the
  scripted bracket described under L5.

## The task change, in one paragraph

Ground-anchored pillars (boxes from z=0 to 14–22 m) are generated per episode
under hard invariants, in the stretch of the world the chase actually contests.
The target's own corridor stays clear — the target drone is a P-controller with
no avoidance, so a pillar on its route breaks the episode rather than hardening
it — while pillars are aimed at the pursuer's interception chords, which are a
different curve. "Cut the corner or go around" becomes a real decision.

## Block 1 — seed banks, stated before the first launch

| bank | base | used for |
|---|---|---|
| obstacle audit | 0 | geometry audits only; never an eval seed |
| train | 1, 2, 3 | training |
| eval | 1000 | this campaign's evals |
| reviewer | 5000 | the blind re-eval at each gate |
| verification | 777000 | L3 only, never used to choose anything |

## Block 2 — precommitted controls

```
Hypothesis: DreamerV3 learns to AVOID pillars using the depth camera.
Cheapest alternative explanation: it learns a behavioural prior that happens to
  avoid them — fly higher, fly slower, hug the target's cleared corridor —
  without reading the camera at all.
Control arm: identical training, depth input ablated at eval
  (scripts/analysis/ablate_obs.py). Plus an arm trained with observe_depth:false
  on the identical obstacle field.
Precommitment: if the blind-at-eval arm loses less than 5 points of capture rate
  and gains less than 5 points of crash rate, the claim becomes "the policy
  learned an avoidance prior, not perception", and the depth camera is reported
  as not carrying the result.

Hypothesis: the pillar field is what makes the task harder.
Cheapest alternative explanation: the yaw_mode change (F2) alone changed the
  dynamics and the difficulty, pillars or not.
Control arm: open-air chase_pursuit_big_v3 retrained with yaw_mode: velocity and
  zero pillars.
Precommitment: if that arm also drops materially from 99.3%, the obstacle result
  is confounded by the yaw change and must be reported against THAT baseline,
  not against E5.
```

## Block 3 — pinned environment

```
image / driver: <fill at first launch>
torch: <fill>   sheeprl: 0.5.7   PyFlyt: <fill>
precision: bf16-mixed on Ampere+ (E17)
smoke run: 6k steps, must show the scalar tags and one checkpoint
```

Local tooling actually used so far: `.venv` (NOT `venv/` as AGENTS.md states),
numpy 1.26.4, matplotlib 3.11.2.

## Block 4 — artifact contract

Unchanged from `scripts/ppo_vs_dreamer/artifact_io.py`. Obstacle episodes add
one required field to each eval row: `crash_cause` ∈ {ground, pillar, none}, so
"it stopped crashing" can never again be reported without saying into what.

## Behaviour criteria

Carried over from the solved chase, plus one. A policy that survives the field
by refusing to pursue is a failure, and the alignment gate is what catches it.

```
--min-alignment 0.45
--min-initial-separation 5.0
--min-catch-steps 40
--max-idle-fraction 0.5
--min-separation-closed 0.5
pillar_crash_rate            reported per rung, never aggregated into "crashes"
```

## What the baselines measured, and what a learned number may mean

Filled in from L5 (200 episodes per arm, `evals/l5_scripted_bracket.json`),
before any training run exists.

| arm | success | pillar crash |
|---|---|---|
| naive pursuit, no pillars | 95.0% | 0.0% |
| naive pursuit, pillars | 41.0% | 56.0% |
| crude oracle avoider, pillars | 73.5% | 24.5% |

Reading, precommitted:

- **below 41%** — worse than ignoring the obstacles; the policy has not learned
  to handle the field at all.
- **41-73.5%** — learned something, still beaten by a dumb potential field.
- **73.5-95%** — beats the crude avoider. The interesting band, and the one the
  campaign is actually asking about.
- **about 95%** — matches open-air pursuit despite the field.

The avoider has ORACLE pillar geometry and still crashes on 24.5% of episodes,
so the bar is "beat a bad controller that sees perfectly", not "beat a good
controller". The 95% reference is measured on THIS config and must not be
compared with the 98.9% scripted figure from the E5 head-to-head.

## Verification ladder

| L | What | Cost | State |
|---|---|---|---|
| L0 | geometry predicates vs hand-computed answers (`scripts/test_obstacle_geometry.py`) | seconds | **PASS** |
| L1 | 1000-seed invariant + distribution audit (`scripts/check_obstacles.py`) | ~2 min | **PASS, 9/9 gates** |
| L2 | contact sheet, human eye (`scripts/plot_obstacle_field.py`) | minutes | **PASS** (caught 2 defects metrics missed) |
| L3 | 1000 sim resets: zero step-0 collisions, pillars grounded in PyBullet, contacts registered | minutes | blocked on env diff |
| L4 | 200 episodes, passive pursuer: target route integrity, target crash rate = 0 | ~10 min | blocked |
| L5 | scripted bracket: naive lead-pursuit must DROP, avoidance-aware pursuit must stay ≥60% | ~30 min | blocked |
| L6 | sensor fairness per `yaw_mode`: is a pillar in frame before it is unavoidable? | minutes | blocked |
| — | GPU | — | not authorized |

L5 is the gate that decides whether the field is a task at all. Two scripted
numbers bracket it: if the naive pursuit does not drop, the obstacles are
decoration; if the avoidance-aware pursuit cannot clear 60%, the field is not
winnable and the RL result would be meaningless either way.

## Precommitted obstacle-generation gates (L1)

Already enforced in `scripts/check_obstacles.py:GATES`. Reproduced here so they
cannot drift:

```
violations_total        == 0     every hard invariant, every seed
connectivity_failures   == 0
determinism_mismatches  == 0
shortfall_seed_frac     <= 0.05
lane_encounters_median  >= 1.0
los_blocked_frac        >= 0.50  the naive line must actually be lethal
detour_p95              <= 2.50  anti-maze upper bound only
corridor_radius_p5      >= 2.0 m widest available corridor, not shortest-path clearance
overfly_cheaper_frac    <= 0.20  the field must pose a LATERAL problem
```

Four of these were rewritten during construction, each time because the metric
was measuring an artefact rather than the field (see journal.md). They are frozen
as of this spec; from here an amendment is a human edit between sessions.

## Non-goals

- No hyperparameter tuning beyond the fixed config.
- No moving obstacles. No rotated footprints (every predicate here is exact for
  axis-aligned boxes; OBB distances are a separate effort).
- No AirSim.
- No change to the open-air configs or to any historical result's code path. The
  obstacle generator draws from a dedicated RNG stream for exactly this reason.
