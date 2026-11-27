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
| 4. Observation robustness | ⚠️ **real but narrow: ×1.2** | Evasive: null. 100 ms latency: null. Noise: now a **10-point curve**, σ=0…10 m. The curves cross at σ≈5.5 and Dreamer stays above PPO at every larger σ with non-overlapping per-run ranges at 5 of 7 (σ=8: **40.0%** vs **15.8%**; σ=10: 16.5% vs 4.0%). Honest magnitude is the *horizontal* shift, not the ratio off a cliff: **σ₅₀ = 7.20 m vs 5.89 m → ×1.2**. Mechanism measured — Dreamer's control effort is flat across a 10× noise sweep (0.88→0.92), PPO's inflates ×17 from its clean baseline (**fig 2C**). Ceiling: a one-scalar EMA on a hand-written controller still captures **79% at σ=10** (E12, E12c, E12e, **E12f**) |

**The one-sentence result.** On a task both methods solve, the world model's only *decisive*
advantage is that it does not need a hand-engineered reward — and that advantage is large (~58× at
6× the budget). There is a second, smaller advantage that is real and mechanistically explained
(noise is absorbed internally rather than passed to the actuators), but it only appears at
extreme noise and is beaten there by a one-line filter. Everything else ties or reverses.

**The one-sentence weakness, which we should say before the supervisor does.** PPO's side of every
row above is 5–14 seeds; DreamerV3's side is **2 checkpoints from a single run**. Until that is
3 seeds, the headline number has no error bar. *(Status 27 Nov: it will **not** close before the
meeting. Seeds 11 and 12 were launched on vast.ai on 26 Nov and both died at startup on
`NotImplementedError: Gradient clipping is not implemented for optimizers handling the unscaling` —
torch ≥2.x marks Adam as AMP-aware, so Lightning refuses `clip_gradients` under fp16, and sheeprl
clips every optimizer. Infrastructure, not science: the same config trained fine in September on an
older torch. Fixed by forcing `fabric.precision=bf16-mixed`, which needs no GradScaler
(`scripts/train_dreamer.py::_dedupe_overrides`, since `deploy/train_remote.sh` hardcodes
`16-mixed`). Remaining credit is **$2.84** against ~$4 per 400k-step seed, so n=3 is a credit
question, not an engineering one. Present it as the one open hole with a named fix and a price.)*

### Why the negative rows are negative — a mechanism, not an excuse

This task is **state-only**: `observe_depth: false`, and the observation hands the policy the
target's exact relative position and velocity as 6 of its 15 numbers. There is no camera, the
world model has no CNN, and there is nothing for a latent state to infer. Read the negative rows
through that lens and they stop being four independent nulls and become one fact seen four times:

- **Claim 4 (noise) is real but capped by a 1-scalar EMA.** DreamerV3 *does* degrade more
  gracefully — 40% vs 16% at σ=8, every checkpoint above every PPO seed — and fig 2C shows why:
  its control effort does not grow with σ, so the noise is being absorbed by the latent state
  instead of reaching the motors. But there *is* an explicit "observed target position" channel,
  and hand a policy a corrupted copy of the answer and the optimal response is a low-pass filter —
  which is why a hand-written controller plus one scalar beats both learned methods
  (93% vs 40% vs 16%). The world model is **rediscovering a filter**, not exploiting structure
  only a model can see. Remove the explicit channel (§3.2) and that ceiling goes away.
- **Memory buys nothing** (E12d) because a state carrying position *and* velocity is already
  Markov. Frame-stacking and an LSTM have no hidden variable left to recover.
- **Capacity buys nothing** (E9, E16, fig3) because the map from relative position to velocity
  command is nearly linear: a 141k MLP fits it and a 9.83M one does worse.

So the honest headline is not *"world models don't help"* but **"world models don't help when the
observation is already the answer"** — a sharper claim, and one that names its own next experiment
(§3.2). This is the most important thing to say in the meeting: it converts a pile of nulls into a
hypothesis with a test attached.

---

## 2. Tier 1 — finished, or finishes before the meeting

| Item | State |
|---|---|
| E11 independent verification, 200 fresh seeds | done |
| E12 robustness: retraction + 3 nulls + 1 survivor | done |
| E12c EMA mechanism probe (kills the survivor) | **done** — full α-ladder, 5 cells, matches √(α/(2−α)) |
| E12e control-effort invariance (the mechanism behind the survivor) | **done** — 10-point sweep, Dreamer flat 0.88→0.92, PPO ×17 |
| **E12f noise dose–response at σ=5,6,7,9,10** | **done** — 45 cells. Branch (a) PLATEAU confirmed; σ₅₀ = 7.20 m vs 5.89 m = **×1.2** |
| E13 unmodified reward, deconfounded, 3 seeds @2M | done |
| E14 three-axis sample efficiency + break-even | done |
| **Figures 1–3** (`scripts/analysis/meeting_figures.py`) | **done** — reward specification, robustness + EMA law, equal parameter count |
| E12d memory controls: PPO+frame-stack(4), PPO+LSTM, 2 seeds each | **trained** (1.5M, 4 runs); noise evals 9/12 cells in |
| E15 reward-sparsity ladder, PPO side (shaping ×0.3/0.1/0.03) | **stage 1 done** (n=1): 69% / 16% / 2% — knee between ×0.3 and ×0.1. Stage 2 (seeds 2–3) ETA ~8 h |
| E16 PPO on the unmodified reward **at DreamerV3's 9.83M params** | **done** — **0.0%** @2M. Inside the precommitted 0–10% band, so no extra seeds |
| **3 DreamerV3 replication seeds** | ❌ **will not land before the meeting** — see the weakness note in §1. Both 26 Nov launches died at startup (fp16 + grad-clip); fix verified, blocked on ~$8 of credit |

Only one item is blocked, and it is blocked on credit rather than on engineering. The remaining
balance is **$2.84**; a 400k-step DreamerV3-S seed costs ~$2.5–4 at the ~$0.09/h boxes currently
available, so n=3 needs roughly a $25 top-up — which Tier 2 needs regardless.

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
| Observation-noise robustness as a **headline claim** | Demoted, not deleted. E12 is a null to 3.3× the catch radius, and at σ=8 — where DreamerV3 genuinely wins 40% vs 16% — a one-line EMA on a scripted controller scores 93%. It cannot carry a paper. Keep it as (a) the **mechanism result** (fig 2C: control effort invariant vs ×17 inflation — the one place a latent state is visibly doing work) and (b) a **methods lesson** (the retraction is genuinely instructive: a VecNormalize artifact that happened to favour my own hypothesis). It becomes a headline claim again only under §3.2, where the filterable channel no longer exists |
| More capacity matching | Settled and null — 15–70× wider PPO nets are neutral-to-harmful (E9), and the 141k net wins |
| Further PPO tuning | At 97.6% ±4.8% vs 99.3% there is no headroom left to find; additional tuning cannot change any verdict |
| Additional algorithms (SAC, TD3, …) | Breadth without a new claim. The question is "what does a world model buy", and one strong model-free baseline at parity answers it |
| AirSim / photorealistic validation (phase 4) | Large engineering cost, no bearing on any of the four claims |
| `--target-kl`, remaining PPO hyperparameters | Same reason as "further PPO tuning" |

---

## 5. What I would say in the meeting, in order

1. The comparison is done honestly and it is mostly a **negative result**: on a task both methods
   solve to parity, the world model's measurable advantage is freedom from reward engineering, plus
   samples — and it *loses* on wall-clock (29×) and footprint (63×). **Figure 1.**
2. The one decisive win is large, cleanly controlled, and the right spine for the write-up:
   **1.7% vs 99.3% on the unmodified reward**, one variable, 6× the budget. And it is not a
   capacity artefact — PPO at DreamerV3's own 9.83M parameters is *worse* than at 141k
   (**figure 3**), with the like-for-like 9.83M-on-unmodified-reward cell measured in E16.
3. **The nulls have one shared cause, and it is the most useful sentence in the talk**: the task is
   state-only, so the observation already contains the exact answer. That is why noise robustness
   reduces to a one-line filter, why memory buys nothing, and why capacity buys nothing. The claim
   we can defend is *"a world model buys nothing when the observation is already the answer"* —
   which immediately specifies the experiment that would falsify it (§3.2).
4. One claim was **retracted and then partially reinstated** (observation robustness). It was
   retracted because the harness was unfair in favour of my own hypothesis; re-run fairly it is a
   null up to σ=4 but a real win at σ=8 (**40% vs 16%**, every checkpoint above every seed), and
   **figure 2C** supplies the mechanism — DreamerV3's control effort does not grow with the noise,
   PPO's inflates ×17. What keeps it off the headline is **figure 2B**: a one-scalar EMA on a
   scripted controller scores 93% in the same cell, and its measured gain matches `σ√(α/(2−α))`
   with no fitted parameter. So the world model is rediscovering a filter. The whole arc —
   retraction, mechanism, and the control that caps it — is a feature of the log, not an
   embarrassment.
5. The hole I am not hiding: the task has **no combinatorial structure**, so the version of the
   thesis in the project's own pitch (multi-waypoint TSP) is untested. (The other hole — DreamerV3
   at n=1 — closes the night before the meeting.)
6. The ask: GPU budget for 3.1 (reward-sparsity ladder) and 3.2 (partial observability, ideally
   straight to depth-camera-only). 3.1 is cheap and turns the surviving claim into a curve; 3.2 is
   the direct test of the sentence in point 3 — and the memory baselines that make that comparison
   fair already exist and are already null on the easy version.
