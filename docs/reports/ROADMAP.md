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
| **1. Needs no reward engineering** | ✅ **holds decisively, now with an axis and an off-policy control** | Unmodified reward: PPO **1.7%** @2M steps (0/5/0 over seeds) vs Dreamer **99.3%** @330k. Full machinery, one variable, 6× the budget (E13). The ladder between the endpoints prices the requirement: PPO needs **≥~30%** of the two hand-written terms to stay viable — 75.7% ±13% @f0.3, 24.7% ±17% @f0.1, 7.3% ±10% @f0.03, 3 seeds each — Dreamer needs **0%** (E15). And it is not an on-policy artefact: **SAC** on the same reward gets **8.3% ±2%** (3 seeds), better than PPO, still 90% timeouts at 8.1 m (E18) |
| 2. Sample efficiency | ✅ samples / ❌ **hours** | @326k: Dreamer 91%, PPO 1.6% (14 seeds). But PPO hits ≥90% in **0.94 h** (laptop CPU) vs **27.4 h** (dedicated GPU) → **29× faster in wall-clock**. Break-even 76 ms/env-step; this sim is 2.4 ms, a real 30 Hz drone 33 ms (E14) |
| 3. Deployment footprint | ❌ reversed | Dreamer flies 4.48M params @1.44 ms/step; PPO 70.7k @0.18 ms → **63× smaller** (E9b) |
| 4. Observation robustness | ❌ **null as a *world-model* claim** | Dreamer does beat a memoryless PPO (σ=10: 16.5% vs 4.0%, a full 10-point curve, σ₅₀ 7.2 m vs 5.9 m). But it loses to **PPO + LSTM on the identical budget — 84.5% at σ=10, retaining 96% of its own clean score where Dreamer retains 17%** — and to a one-scalar EMA on a scripted controller (79%). Evasive: null. 100 ms latency: null. So noise tolerance tracks **having a temporal state**, which costs ~10 lines of wrapper; the world model is the most expensive way to buy one (E12, E12c, E12e, E12f, **E12d**) |

**The one-sentence result.** On a task both methods solve, the world model has exactly **one**
advantage that survives its own control: it does not need a hand-engineered reward, and that
advantage is large (~58× at 6× the budget). The robustness advantage looked like a second one until
it was given a fair control — a PPO with an LSTM, same budget, same reward, one extra flag — which
*beats* it. Everything else ties or reverses.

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

- **Claim 4 (noise) is a filtering result, not a world-model result.** There *is* an explicit
  "observed target position" channel; hand a policy a corrupted copy of the answer and the optimal
  response is a low-pass filter. So everything with a temporal state does well and everything
  without one dies — at σ=10, PPO+LSTM **84.5%**, EMA 79%, PPO+frame-stack 58%, DreamerV3 17%,
  memoryless PPO 4%, scripted 0%. DreamerV3 is not *exploiting* structure only a model can see; it
  is **rediscovering a filter**, worse than an LSTM and worse than one scalar. Remove the explicit
  channel (§3.2) and that ceiling goes away — which is the whole reason §3.2 is the next experiment.
- **Memory is the mechanism, and PPO can have it** (E12d). The task is Markov in the *clean* state,
  so memory buys nothing on the clean task — but under noise the state is no longer observed and
  temporal integration is exactly what recovers it. That is a property of recurrence, not of
  learned dynamics: DreamerV3 pays 9.83M parameters and 27 GPU-hours for it, `--recurrent` costs
  one flag.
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
| E15 reward-sparsity ladder, PPO side (shaping ×0.3/0.1/0.03) | **done, n=3 per level** (11 Dec): **75.7% ±13% / 24.7% ±17% / 7.3% ±10%**, knee between ×0.3 and ×0.1 as stage 1 indicated. Written up as E15. Upper two cells had not converged at 2M → lower bounds |
| **E18 SAC, off-policy control on the unmodified reward** | **done, 3 seeds @1M** (ran 20 Nov, written up 11 Dec): **8.3% ±2%**. Lifts E6's *on-policy* scope limit. The `tuned` arm is contaminated by `action_repeat=4` and needs ~3 CPU-h to redo |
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

**The PPO half is done — see E15.** 3 seeds at each of f=0.3 / 0.1 / 0.03, 2M steps, giving
**75.7% ±13% / 24.7% ±17% / 7.3% ±10%** against the known endpoints (97.6% at f=1, 1.7% at f=0).
The knee is between f=0.3 and f=0.1, so the quantitative form of the claim is *"PPO needs at least
~30% of the hand-written shaping to stay viable; DreamerV3 needs none"*.

**What remains is DreamerV3's half, and without it this is a falloff curve rather than a
dose–response.** Dreamer is a single point at f=0. The untested possibility — unlikely but not
excluded — is that the shaping terms *hurt* DreamerV3, which would make the f=1 comparison a
Dreamer handicap rather than a tie, and would change how the ladder reads. Cost: 4 levels × 3 seeds
on one GPU. Two cheaper things would also help: the f=0.3 and f=0.1 cells were **still climbing at
2M** (so their numbers are lower bounds and the knee may sit sparser than reported), and the knee's
seed spread is 30 points at f=0.1, which a 5-seed fill would settle.

### 3.2 Partial observability — the only regime left where the world model *can* win

This was a nice-to-have a day ago. After E12d it is the **decisive** next experiment, because E12d
closed off the alternative: on the *fully observable* task the memory controls came out **against**
the world model — PPO+LSTM holds **84.5% at σ=10 where DreamerV3 holds 16.5%**, and a one-scalar
EMA on the scripted controller holds 79%. Noise tolerance there is a *filtering* problem, and a
filter is the wrong thing to need a world model for: the signal is corrupted but complete, so there
is nothing latent to infer and recurrence (or an exponential average) is sufficient.

§3.2 is the regime where that stops being true. Take information *away* rather than corrupt it:

- hide the target's velocity (`target_observe_velocity: false` — config support already exists);
- occlude the target periodically (behind the dome edge / out of camera FOV);
- depth-camera-only observation (no privileged target state at all) — the original project pitch.

Now there *is* a hidden variable, and estimating it requires predicting forward through the target's
motion model — which is precisely what a learned transition model is for, and what an LSTM has to
discover from reward alone.

The controls are **finished, not pending**: E12d's frame-stack-4 and LSTM-PPO arms are implemented,
trained, parity-checked and seed-replicated, so the comparison is four-way from day one at no extra
engineering cost — no memory (PPO-MLP) / hand-written filter (EMA) / cheap learned memory
(frame-stack, LSTM) / learned world model. The precommitment follows from E12d and should be written
down before the runs start:

- **If DreamerV3 beats both memory controls** under genuine occlusion, that is the campaign's first
  real positive result about model-based RL, and it is strong *because* the same controls beat it on
  the easy version — the win would be attributable to inference, not to capacity or tuning.
- **If PPO+LSTM matches it again**, the campaign's conclusion is sharper than a win would be: on this
  task family, every advantage attributed to the world model reduces to either reward shaping (E13,
  which survives) or temporal state (E12d/§3.2, which PPO can buy for one flag). That is a defensible
  paper, and the controls are what make it defensible.

Cost: PPO+LSTM and frame-stack are **free** (CPU, already automated); the Dreamer side is 2–3
occlusion levels × 3 seeds on one GPU, i.e. the same order as §3.1.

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
| Observation-noise robustness as a **world-model claim** | Dropped outright, 27 Nov, by its own control. E12d gives PPO an LSTM on the identical budget and it reaches **84.5% at σ=10 vs DreamerV3's 16.5%** — so whatever noise tolerance exists belongs to *recurrence*, which PPO can have for one flag. What survives is worth keeping and is now a different result: (a) **noise tolerance tracks temporal state** across six arms spanning scripted, filtered, feedforward, frame-stacked, recurrent and model-based; (b) a **methods lesson** — one retraction (a VecNormalize artifact that favoured my own hypothesis), one mechanism published and then demoted by its own control (E12e). It can only become a *world-model* claim under §3.2, where the filterable channel no longer exists |
| More capacity matching | Settled and null — 15–70× wider PPO nets are neutral-to-harmful (E9), and the 141k net wins |
| Further PPO tuning | At 97.6% ±4.8% vs 99.3% there is no headroom left to find; additional tuning cannot change any verdict |
| ~~Additional algorithms (SAC, TD3, …)~~ **SAC was run after all** | The "breadth without a new claim" reasoning was wrong on one count: E6 had written its own scope limit as *on-policy* model-free, so SAC was not breadth, it was the missing **control** on the campaign's only surviving claim. Run 20 Nov, written up as **E18**: 8.3% ±2% on the unmodified reward, and claim 1 now reads *model-free* rather than *on-policy model-free*. TD3 and the rest remain dropped for the original reason |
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
   reduces to filtering, why capacity buys nothing, and why a world model has no hidden variable to
   infer. The claim we can defend is *"a world model buys nothing when the observation is already
   the answer"* — which immediately specifies the experiment that would falsify it (§3.2).
4. **The robustness claim died to its own control, and that is the best methodological story in the
   log.** It was retracted once (a harness artifact that favoured my hypothesis), re-run fairly, and
   partially reinstated at σ=8 with a measured mechanism. Then E12d gave PPO an LSTM — DreamerV3's
   memory without its world model, same budget, one extra flag — and at σ=10 it scores **84.5% to
   DreamerV3's 16.5%**, beating even the one-scalar EMA (79%). **Figure 2A.** The mechanism I had
   published for the σ=8 win (control-effort invariance, fig 2C) does not survive either: PPO+LSTM's
   effort inflates ×11 and it is the most noise-tolerant arm, so flat effort is a *property* of
   DreamerV3, not the *reason* it tolerates noise. The honest lesson is specific and worth stating
   out loud: **every advantage I measured for the world model that was not reward specification
   disappeared the moment it was given a matched control.**
5. The holes I am not hiding: the task has **no combinatorial structure**, so the version of the
   thesis in the project's own pitch (multi-waypoint TSP) is untested; and DreamerV3 is still
   **n=1** (two vast.ai seeds died at startup on an fp16/grad-clip incompatibility — fixed and
   verified on GPU, blocked only on ~$25 of credit).
6. The ask: GPU budget for 3.1 (reward-sparsity ladder) and 3.2 (partial observability, ideally
   straight to depth-camera-only). 3.1 is cheap and turns the surviving claim into a curve; 3.2 is
   the direct test of the sentence in point 3 — and the memory baselines that make that comparison
   fair are already built, trained and seed-replicated, so the only new cost is the Dreamer arm.
   What makes 3.2 worth buying is exactly that those controls came out **against** the world model on
   the easy version: a win under occlusion would then be attributable to inference rather than to
   capacity or tuning, and a tie would settle the campaign's thesis in the other direction. Either
   outcome is a result; that is the definition of an experiment worth running.
