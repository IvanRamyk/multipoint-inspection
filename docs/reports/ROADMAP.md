# Roadmap to the ideal result — PPO vs DreamerV3 on drone chase

Written for the supervisor meeting. Three tiers: **what is finished or finishes before the
meeting**, **what we present as next steps**, **what we drop and why**. Every number here is
measured and traceable to `docs/reports/EXPERIMENTS.md`; nothing is projected.

---

## 1. What the result actually is, in one table

Same env, same reward, same spaces, same eval harness, same 200 fresh seeds. DreamerV3-S via
sheeprl; PPO via SB3. Four candidate advantages for the world model were tested:

| Claim | Status | Evidence |
|---|---|---|
| Final success | **tie** | PPO 97.6% ±4.8% (5 seeds) vs Dreamer 99.3%; inside the ±3–4% eval noise floor (E11) |
| **1. Needs no reward engineering** | ✅ **holds decisively** | Unmodified reward: PPO **1.7%** @2M steps (0/5/0 over seeds) vs Dreamer **99.3%** @330k. Full machinery, one variable, 6× the budget (E13) |
| 2. Sample efficiency | ✅ samples / ❌ **hours** | @326k: Dreamer 91%, PPO 1.6% (14 seeds). But PPO hits ≥90% in **0.94 h** (laptop CPU) vs **27.4 h** (dedicated GPU) → **29× faster in wall-clock**. Break-even 76 ms/env-step; this sim is 2.4 ms, a real 30 Hz drone 33 ms (E14) |
| 3. Deployment footprint | ❌ reversed | Dreamer flies 4.48M params @1.44 ms/step; PPO 70.7k @0.18 ms → **63× smaller** (E9b) |
| 4. Observation robustness | ❌ **null** | Evasive: null. 100 ms latency: null. Position noise: null to σ=4 (3.3× catch radius). The lone survivor at σ=8: a **one-scalar EMA on a hand-written controller scores 93% vs Dreamer's 40%**. Priced properly, Dreamer's noise tolerance is a 2.4× noise reduction against that filter's free 4.4× (E12, E12c) |

**The one-sentence result.** On a task both methods solve, the world model's only decisive advantage
is that it does not need a hand-engineered reward — and that advantage is large (~58× at 6× the
budget). Everything else either ties or reverses.

**The one-sentence weakness, which we should say before the supervisor does.** PPO's side of every
row above is 5–14 seeds; DreamerV3's side is **2 checkpoints from a single run**. Until that is
3 seeds, the headline number has no error bar.

---

## 2. Tier 1 — finished, or finishes before the meeting

| Item | State |
|---|---|
| E11 independent verification, 200 fresh seeds | done |
| E12 robustness: retraction + 3 nulls + 1 survivor | done |
| E12c EMA mechanism probe (kills the survivor) | **done** — full α-ladder, 5 cells, matches √(α/(2−α)) |
| E12d memory controls: PPO+frame-stack(4), PPO+LSTM, 2 seeds each | training, ETA ~4 h |
| E13 unmodified reward, deconfounded, 3 seeds @2M | done |
| E14 three-axis sample efficiency + break-even | done |
| **3 DreamerV3 replication seeds** | **blocked: vast.ai credit (~$25)** |

Only the last item is blocked, and it is the most important one on the page. Everything else is in
hand.

---

## 3. Tier 2 — present as next steps (the path to a real paper)

The campaign's current finding is *mostly negative*: on this task, a world model buys you freedom
from reward engineering and nothing else. That is publishable as a careful negative result, but the
*ideal* result is a task where the world model's advantage is **structural rather than incidental**.
Three candidates, in the order I would spend GPU on them:

### 3.1 Turn E13 from a point into a curve — the reward-sparsity ladder (highest value per GPU-hour)

E13 is currently binary: full shaping → PPO 97.6%, no shaping → PPO 1.7%. The interesting object is
the **curve between them**: sweep the two shaping coefficients (closing-speed, proximity) over ~4
levels and measure where each method falls off. That converts the one surviving claim into a
quantitative statement — *"DreamerV3 tolerates N× sparser reward than PPO at equal final
performance"* — which is a far stronger thing to defend than a single pair of numbers.

Cost: PPO side is **free** (CPU, ~1 h/seed, already automated); Dreamer side is 4 levels × 3 seeds
on one GPU. This is the cheapest route to a headline with an axis on it.

### 3.2 Partial observability — the regime where the world model *should* win

Everything measured so far gives both methods a clean, fully observable target position. A learned
latent state has no job to do there, which is exactly why claims 2–4 came out flat. The honest test
of model-based RL is to **take information away**:

- hide the target's velocity (`target_observe_velocity: false` — config support already exists);
- occlude the target periodically (behind the dome edge / out of camera FOV);
- depth-camera-only observation (no privileged target state at all) — the original project pitch.

E12d's memory controls (frame-stack, LSTM-PPO) are the *correct* baselines here and they are already
implemented and running, so the comparison is three-way from day one: no memory / cheap memory /
learned world model. If DreamerV3 beats a frame-stacked and a recurrent PPO under genuine partial
observability, that is a real positive result about model-based RL — and it is the first one this
campaign would have earned.

### 3.3 Combinatorial planning — go back to the original task

The project's stated novelty is *"combinatorial planning + low-level control jointly learned"*
(multi-waypoint TSP), and the comparison has been run entirely on single-target chase, which has no
combinatorial structure at all. Sparse-reward multi-waypoint inspection with N ≥ 3 is where latent
imagination should pay off and where PPO has nothing to exploit — E13 already shows PPO collapses
the moment the dense term is removed, and a TSP reward is *intrinsically* sparse. Highest ceiling of
the three, highest risk, needs the most GPU.

### 3.4 Housekeeping that the write-up needs regardless

- **3 DreamerV3 seeds** (the blocker above). Non-negotiable before anything is submitted.
- **Same-hardware wall-clock**: the 29× is currently PPO-on-CPU vs Dreamer-on-GPU. That is the
  honest "what each method needs" number, but a both-on-one-GPU figure is the one a reviewer will
  ask for.

---

## 4. Tier 3 — dropped, with the reason

| Dropped | Why |
|---|---|
| Observation-noise robustness as a **claim** | Dead. E12 is a null to 3.3× the catch radius and the σ=8 survivor is beaten 93% vs 40% by a one-line EMA on a scripted controller. Keep it in the paper only as a **methods lesson** (the retraction is genuinely instructive: a VecNormalize artifact that happened to favour my own hypothesis) |
| More capacity matching | Settled and null — 15–70× wider PPO nets are neutral-to-harmful (E9), and the 141k net wins |
| Further PPO tuning | At 97.6% ±4.8% vs 99.3% there is no headroom left to find; additional tuning cannot change any verdict |
| Additional algorithms (SAC, TD3, …) | Breadth without a new claim. The question is "what does a world model buy", and one strong model-free baseline at parity answers it |
| AirSim / photorealistic validation (phase 4) | Large engineering cost, no bearing on any of the four claims |
| `--target-kl`, remaining PPO hyperparameters | Same reason as "further PPO tuning" |

---

## 5. What I would say in the meeting, in order

1. The comparison is done honestly and it is mostly a **negative result**: on a task both methods
   solve to parity, the world model's measurable advantage is freedom from reward engineering, plus
   samples — and it *loses* on wall-clock (29×) and footprint (63×).
2. The one decisive win is large, cleanly controlled, and the right spine for the write-up:
   **1.7% vs 99.3% on the unmodified reward**, one variable, 6× the budget.
3. One claim was **retracted** mid-campaign (observation robustness) because the harness was
   unfair in favour of my own hypothesis. The retraction, the mechanism, and the control that
   killed it are all written up. That is a feature of the log, not an embarrassment.
4. Two holes I am not hiding: DreamerV3 has **one run** behind it, and the task has **no
   combinatorial structure**, so the most interesting version of the thesis is untested.
5. The ask: GPU budget for 3.1 (reward-sparsity ladder) and 3.2 (partial observability). 3.1 is
   cheap and turns the surviving claim into a curve; 3.2 is where a world model should finally win
   on its own terms — and the memory baselines that make that comparison fair already exist.
