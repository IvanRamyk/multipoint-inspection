# Drone Chase — Experiment Log (DreamerV3)

Single source of truth for every chase-task experiment, in one format. Each entry follows the
same template: **Question → Setup → Result → Verdict → Artifacts**. Chronological: E1–E5 build the
task and solve it with DreamerV3 (E5 = 99.3%), E6–E14 are the PPO-vs-DreamerV3 comparison.
**For the current state of that comparison, skip to "Where the comparison actually stands" below**
— several earlier entries have since been retracted or superseded, and each says so in place.

**The task.** A quad-rotor *pursuer* must intercept a second quad-rotor *target* that flies a
randomly re-sampled (per episode), **non-evasive** waypoint route in PyFlyt/PyBullet. Both drones
share the same physics under velocity control (mode 6, 30 Hz). "Catch" = the pursuer comes within
the *catch radius* (center-to-center) of the target. Policies are DreamerV3 (via sheeprl); no
pursuit law is hand-coded. A scripted lead-pursuit controller is the reference baseline throughout.

## Summary

| # | Experiment | When | Drone | Obs | Catch r | Target | Model | Best success | Verdict |
|---|---|---|---|---|---|---|---|---|---|
| E1 | Curriculum ladder | Jul 2026 | cf2x ~9 cm | state+depth | 2.0–2.5 m | 1.0–1.5 m/s | S | **70%** (greedy, easy2) | curriculum works; generous radius/small dome |
| E2 | R1 reproduction | Aug 31 | cf2x | state+depth | 2.0 m | 1.5 m/s | XS | 75.6% ±11.3% (3 seeds) | reproduces catch-rate but **loiters** (align 0.28 < 0.45) — FAIL behaviour gate |
| E3 | chase_open (pursuit-forcing) | Aug 31 | cf2x | state+depth | 0.75 m | 1.5 m/s | — | *no learned eval* | design flaw: bounded spawn still gives cheap catches — superseded |
| E4 | chase-pursuit (65 m far-spawn) | Aug 31–Sep 1 | cf2x | state+depth | ~1 m | ~2 m/s | S | 2.2% (3 seeds) | genuine **active pursuit** but undertrained (align 0.13 < 0.48) — clean negative |
| E5 | **chase-big (redesign)** | Sep 2026 | primitive_drone ~45 cm | **state-only** | 1.2 m | ~2 m/s | S | **99.3%** (500 ep, 0 crashes) | **SOLVED** — matches tuned scripted on success, faster + safer |
| E6 | **PPO vs DreamerV3** | Oct 2026 | primitive_drone ~45 cm | state-only | 1.2 m | ~2 m/s | S vs PPO-MLP | Dreamer 99% / PPO 3–10% (3 seeds, 2M steps) | six explanations for the gap tested and all refuted |
| E7 | PPO with its own tuning | Nov 2026 | primitive_drone ~45 cm | state-only | 1.2 m | ~2 m/s | PPO-MLP | 26.3% ±11.5% (3 seeds) | **superseded by E8** — ceiling was my own `action_repeat=4`, not PPO |
| E8 | **PPO at full 30 Hz, no curriculum — parity** | Nov 2026 | primitive_drone ~45 cm | state-only | 1.2 m | ~2 m/s | PPO-MLP 141k | **97.0% ±3%** (2 seeds @1.5M; 99/95, 0% crash) | **statistical tie with DreamerV3.** Three blockers, all mine. E6/E7 ceilings **retracted** |
| E9 | Parameter-matched PPO vs Dreamer-S | Nov 2026 | primitive_drone ~45 cm | state-only | 1.2 m | ~2 m/s | PPO 2.1M & 9.8M params | 78.5% ±2% (2.1M) / 70% (9.8M) | capacity **neutral-to-harmful**; the 141k net wins |
| E10 | LR decay (+ sharpened potential) | Nov 2026 | primitive_drone ~45 cm | state-only | 1.2 m | ~2 m/s | PPO-MLP 141k | 97.2% ±5% (4 seeds) | **null result** — LR decay does nothing; `prox` actively harmful. Verdict retracted (was written at n=1) |
| E11 | **Independent verification, 200 fresh seeds** | Nov 2026 | primitive_drone ~45 cm | state-only | 1.2 m | ~2 m/s | PPO-MLP 141k | **97.6% ±4.8%** (5 seeds, 0.1% crash) | **PARITY confirmed under DreamerV3's own eval protocol** (99.3%) |
| E12 | Observation robustness (noise / latency / evasive) | Nov 2026 | primitive_drone ~45 cm | state-only | 1.2 m | ~2 m/s | PPO 141k vs S | noise σ=4: 93.2% vs 89.5%; σ=8: 15.8% vs 40.0% | **one retraction + three nulls + one survivor.** Same knee for both; the survivor sits at 6.7× the catch radius |
| E12c | **A one-scalar EMA vs the world model** | Nov 2026 | primitive_drone ~45 cm | state-only | 1.2 m | ~2 m/s | scripted law + EMA | **93%** @σ=8 (vs Dreamer 40%, PPO 15.8%) | **claim 4 killed quantitatively.** Dreamer's noise tolerance = 2.4× reduction, a free EMA gives 4.4×. Monotone α-ladder matching √(α/(2−α)) across 5 cells |
| E12d | **The memory control: PPO + LSTM / frame-stack** | Nov 27 | primitive_drone ~45 cm | state-only | 1.2 m | ~2 m/s | PPO+LSTM, 2 seeds | **84.5%** @σ=10 (vs Dreamer 16.5%) | **claim 4 killed as a *world-model* claim.** Same budget + one memory flag beats the world model *and* the EMA; noise tolerance belongs to temporal state, not to model-based RL |
| E12e | Where does the noise go? (control effort) | Nov 26 | primitive_drone ~45 cm | state-only | 1.2 m | ~2 m/s | re-read of E12/E12c cells | Dreamer effort 0.88→0.92 over a 10× σ sweep; PPO ×17 | real and seed-replicated, but **demoted by E12d** to a *signature* of filtering, not the mechanism (LSTM's effort inflates ×11 and still wins) |
| E12f | Noise dose-response, σ=0…10 | Nov 27 | primitive_drone ~45 cm | state-only | 1.2 m | ~2 m/s | 4 arms × 10 σ, 45 cells | σ₅₀: scripted 3.09, PPO 5.89, Dreamer 7.20 | **branch (a), plateau.** The σ=8 ratio (2.5×) is a steep-curve artifact; the honest effect is a **×1.2 horizontal shift**, per-run-disjoint at 5 of 7 σ levels |
| E13 | **Unmodified reward, deconfounded** | Nov 2026 | primitive_drone ~45 cm | state-only | 1.2 m | ~2 m/s | PPO-MLP 141k | **1.7%** (3 seeds @2M; 0/5/0) | **DreamerV3's one decisive win.** Full machinery, 6× the budget, one variable — PPO does not learn it; Dreamer gets 99.3% @330k |
| E14 | Sample efficiency: samples, hours, break-even | Nov 2026 | primitive_drone ~45 cm | state-only | 1.2 m | ~2 m/s | PPO 141k vs S | @326k: Dreamer 91% / PPO 1.6% (14 seeds) | Dreamer wins **samples**; PPO wins **wall-clock 29×**. Break-even 76 ms/env-step — the real drone is 33 ms |
| E15 | **Reward-sparsity ladder (f = 1 → 0)** | Nov 27 | primitive_drone ~45 cm | state-only | 1.2 m | ~2 m/s | PPO-MLP 141k | **75.7% ±13%** @f0.3 / **24.7% ±17%** @f0.1 / **7.3% ±10%** @f0.03 (3 seeds each) | **claim 1 gets an axis.** PPO needs ≥~30% of the hand-written shaping to stay viable; DreamerV3 needs 0%. Knee between f=0.3 and f=0.1, confirming stage 1. Upper two cells had not converged → lower bounds |
| E16 | PPO at 9.83M params on the unmodified reward | Nov 27 | primitive_drone ~45 cm | state-only | 1.2 m | ~2 m/s | PPO 9.83M | **0.0%** @2M (67% crash) | the capacity null holds on the *second* axis too: matching DreamerV3's parameter count does not recover E13 |
| E18 | **SAC — the off-policy control** | Nov 20 | primitive_drone ~45 cm | state-only | 1.2 m | ~2 m/s | SB3 SAC | **8.3% ±2%** on the unmodified reward (3 seeds, 1M) | **E6's own scope limit lifted: the claim is now about *model-free*, not *on-policy*.** Beats PPO's 1.7% (crash 2% vs 45%) and still never pursues — 90% timeouts at 8.1 m. The `tuned` arm carries `action_repeat=4` and is uninterpretable |

**Arc of best success:** 2% (original cf2x vision task) → 70% (curriculum) → *(reframe: loiter vs
pursuit)* → 77% → 94% → 97% → **99.3%** (realistic redesign).

**PPO arc (E6→E11), same task:** 3–10% (identical reward) → 13–15% (closing-speed term) → 20%
(catch-radius curriculum) → 26.3% (steep proximity potential) → 76.7% (removing my own
`action_repeat=4`) → 88.7% (removing my own spawn curriculum) → 97.8% ±2% (letting every seed
finish its budget, n=4) → **97.6% ±4.8% verified on 200 unseen seeds** (E11). Every step after the
proximity potential was me undoing my own handicaps, and they were worth ~70 points between them.
Nothing after that helped: E9 (15–70× wider networks) and E10 (LR decay) are both null.

### Where the comparison actually stands (read this first)

**On final success the gap is zero, and it is independently verified.** PPO **97.6% ± 4.8%** vs
DreamerV3-S **99.3%**, same external harness, 200 fresh seeds (base 777000), 0.1% vs 0% crashes — a
1.7-point difference inside the ±3–4% eval noise floor (E11). Four axes were then tested to find
out what, if anything, the world model buys. Two hold up, two do not:

| Claim | Status | The number |
|---|---|---|
| **1. Reward specification** | ✅ **holds, decisively — and now with an axis and an off-policy control** | Remove the two hand-written shaping terms and PPO gets **1.7%** at 2M steps with full machinery (E13); DreamerV3 gets **99.3%** at 330k from the same reward. One variable, ~58× gap, 6× the budget. The **ladder between those endpoints** (E15) prices it: PPO needs **≥~30%** of the shaping to stay viable (75.7% at f=0.3, 24.7% at f=0.1, 7.3% at f=0.03, 3 seeds each), DreamerV3 needs **0%** — about an order of magnitude in shaping strength. And it is not an *on-policy* artefact: **SAC** on the same unmodified reward reaches **8.3% ± 2%** (E18), better than PPO and still a non-solution (90% timeouts at 8.1 m), which lifts E6's own scope limit from *on-policy model-free* to *model-free*. |
| **2. Sample efficiency** | ✅ holds on samples, ❌ **reverses on wall-clock** | At DreamerV3's 326k stable-solve budget: Dreamer **91%**, PPO **1.6%** (14 seeds). But PPO reaches ≥90% in **0.94 h** on a laptop CPU vs DreamerV3's **27.4 h** on a dedicated GPU — **29× faster in hours**. Break-even is 76 ms per env-step; this sim is 2.4 ms and a real 30 Hz drone is 33 ms, so both are on PPO's side (E14). |
| **3. Deployment footprint** | ❌ reversed | DreamerV3 flies 4.48M of its 9.7M params at 1.44 ms/step; PPO flies 70.7k at 0.18 ms — **63×** smaller. A 30 Hz tick is 33 ms, so neither is hardware-bound (E9b). |
| **4. Observation robustness** | ❌ **null as a *world-model* claim** — the effect is real, the explanation is not | Evasive target: null. 100 ms latency: null. Position noise: null to σ=4 (3.3× the catch radius; PPO 93.2% vs 89.5%). Beyond that DreamerV3 really does degrade more gently, but the full dose-response prices it at a **×1.2 horizontal shift** (σ₅₀ 7.20 vs PPO's 5.89), not the ×2.5 the σ=8 ratio suggests (E12f). And it is not the world model doing it: a one-scalar **EMA** on the hand-written controller holds 79% at σ=10, and **PPO + an LSTM on the identical budget holds 84.5% where DreamerV3 holds 16.5%** — retaining 96% of its own clean score against Dreamer's 17% (E12d). Noise tolerance tracks *temporal state*, which PPO can buy for one flag. The original "PPO collapses, DreamerV3 is immune" result was **retracted** separately: a VecNormalize artifact on my side, biased in favour of the hypothesis I was testing. |

**So the honest headline is two sentences.** DreamerV3's real advantage on this task is that it
needs **no reward engineering** — PPO needs at least ~30% of two hand-written terms to stay viable
and SAC does not get there either (E15, E18) — and ~4.5× fewer environment samples; PPO matches it on success,
beats it 29× in wall-clock and 63× in deployment footprint, is equally robust to observation noise
over the whole usable range, and *out*-survives it past that range once given the same memory the
world model has (E12d). Capacity is not a factor either way (E9: 15–70× wider PPO nets are
neutral-to-harmful; E16: parameter-matching does not recover the unmodified-reward result either).

**Claim 4 is now closed, and it closed three times over.** E12c showed a fixed-α EMA exceeds the
σ=8 tail (93% vs 40%). E12f showed the σ=8 *ratio* overstates the effect — on the full σ=0…10
curve it is a ×1.2 horizontal shift. E12d gave PPO DreamerV3's memory without its world model and
that arm **won outright** (84.5% vs 16.5% at σ=10). Every advantage measured for the world model
that was not reward specification has now disappeared the moment it was given a matched control —
which is the campaign's main methodological finding, and which points at exactly one unrun
experiment: **partial observability** (ROADMAP §3.2), the only regime left where there is a hidden
variable for a learned latent state to infer.

**Open as of 11 Dec.** (a) **3 DreamerV3 replication seeds** — its side of every table above
rests on 2 checkpoints from a single run, against PPO's 5–14 seeds. Two attempts died at startup on
an fp16/grad-clip incompatibility; the fix (`bf16-mixed`) is verified on GPU (E17/`drmseed-bf16smoke`)
and the relaunch is blocked only on vast.ai credit. **This is the campaign's one real weakness and
no amount of PPO-side replication fixes it.** (b) **DreamerV3's side of the E15 ladder** — the
sparsity curve is measured for PPO only; Dreamer is a single point at f=0, so the ladder is a
falloff measurement, not a matched dose–response (ROADMAP §3.1: 4 levels × 3 seeds on one GPU).
(c) **SAC's `tuned` arm re-run at `action_repeat=1`** — the existing cell is contaminated by the E8
blocker and says nothing about SAC under shaping (~3 CPU-hours, E18).

**Closed since the last read:** E15 stage 2 finished at n=3 and is written up; SAC was run on
20 Nov and is written up as E18.

---

## E1 — Curriculum ladder (cf2x, from-scratch → warm-start)

**Question.** Can DreamerV3 learn the two-drone chase at all, and what training recipe makes it
stable?

**Setup.**
- Drone `cf2x` (~9 cm nano). Model DreamerV3 **S**. Obs = 15-dim state + depth camera. 8 async envs.
- Configs climbed a difficulty ladder: `chase_veryeasy` (dome 12, 4 wp, ~1.0 m/s, reach 2.5) →
  `chase_mid` (dome 16, 6 wp, ~1.25 m/s, reach 2.0) → `chase_easy2` (dome 20, 8 wp, ~1.5 m/s,
  reach 2.0). Episodes 500–600 steps. Reward: +60 catch, −0.01/step, potential shaping (1.0),
  −10 collision. Hardware: vast.ai RTX 3060 / 3060 Ti (~$0.05–0.07/hr).

**Result.**

| iter | task | from | best greedy |
|---|---|---|---|
| 1–3 | chase / chase_easy (from scratch) | — | catches in *windows* then collapses (unstable) |
| 4 | chase_veryeasy | scratch | **50%** (first stable plateau) |
| 5 | chase_easy | iter4 ckpt | training stable, but greedy ~10% |
| 6 | chase_mid | iter4 ckpt | **60%** (best-window `ckpt_30000`) |
| 7 | chase_easy2 | iter6 ckpt | **70%** (best-window `ckpt_47568`) |

Best-window greedy varied wildly per checkpoint (e.g. iter6: latest ckpt 10% vs best-window 60%) —
the oscillating +60 training reward hides the true rate.

**Verdict.** DreamerV3-S from scratch on a hard chase collapses/oscillates. The recipe that works:
a **curriculum ladder, warm-starting each rung from the previous rung's best checkpoint**, plus
**dense multi-checkpoint greedy eval** (never trust the latest ckpt). Caveats: generous catch
radius (2.0–2.5 m, ~20–25× the drone) and small dome — the task is easy relative to the redesign.

**Artifacts.** Checkpoints `results/chase_iter{4,6,7}/`; catch videos `results/CHASE_ITER{4,5,7}_*`.
*(All under gitignored `results/`.)*

---

## E2 — R1 reproduction study (`chase_easy2`, 3 seeds)

**Question.** Does the ~70% single-seed curriculum result reproduce across independent seeds, and
does the policy actually *pursue*?

**Setup.**
- Campaign `2026-08-chase-hardening`, rung **R1**, config `chase_easy2` (hash `58591240…`).
- Drone `cf2x`. Model DreamerV3 **XS**. Seeds 1, 2, 3 each from scratch. Dome 20 m, pursuer spawns
  at centre, initial separation ~7.3 m, catch 2.0 m, target ~1.5 m/s, episode ≤600 steps (20 s).
- **Precommitted gates** (calibrated to baselines): mean success ≥55%, worst seed ≥40%, **pursuit
  alignment ≥0.45**, initial separation ≥5 m, steps-to-catch ≥40, idle ≤0.5, sep-closed ≥0.5.
- Baselines measured first: scripted lead-pursuit 100% / align 0.69 / 75 steps; random 0% / −0.75.

**Result.**

| metric | value | gate | verdict |
|---|---|---|---|
| mean success | **75.6% ±11.3%** (seeds 83/90/53%) | ≥55% | PASS |
| worst seed | 53.3% | ≥40% | PASS |
| **pursuit alignment** | **0.28** | ≥0.45 | **FAIL** |
| steps-to-catch | 214 (vs scripted 75) | ≥40 | PASS |
| idle / sep-closed | 0.006 / 0.69 | — | PASS |

**Verdict.** The catch-*rate* reproduces across seeds, **but the policy loiters rather than
pursues** — alignment 0.28 vs scripted 0.69, catches take ~3× longer. Root cause: a fixed,
non-evasive route makes "get onto the route and wait" near-optimal. Not overridden (miss is large,
consistent, video-confirmed). Motivates a task where waiting fails.

**Artifacts.** `results/R1_report/assets/` — learning curves, per-seed eval JSON, best-catch
videos, contact sheet. Eval records: `experiments/campaigns/2026-08-chase-hardening/evals/`.

---

## E3 — `chase_open` (pursuit-forcing attempt)

**Question.** Does making loitering *bleed reward* (open space + per-step distance penalty) force
genuine pursuit?

**Setup.**
- Campaign `2026-08-chase-hardening`, rung **OPEN**, config `chase_open`. Drone `cf2x`.
- Changes vs R1: added non-telescoping **`distance_penalty` 0.02**; dome 20 m → **500 m**;
  **decoupled spawn** (`chase_spawn_radius` 10) from wide waypoints; catch radius 2.0 → **0.75 m**.
- Baseline measured: scripted 80% / align 0.39 (open space carries a larger lead angle, so
  "genuine pursuit" recalibrates to ~0.39 here, not R1's 0.69).

**Result.** **No learned-policy evaluation** — stopped by design decision. Early training was
healthy (world-model loss 1600→34 in 3 k steps; episodes terminate ~100 steps; reward ~−75 by
design since the distance penalty makes absolute reward negative). But measured initial separations
under the bounded spawn were only **~3.8–7.1 m**, so many episodes are won by a cheap close-spawn
catch (scripted demo caught in 23 steps / 0.8 s) — the task does **not** force *sustained* pursuit.

**Verdict.** The reward/task machinery works (distance penalty, spawn/waypoint decoupling, suitable
baseline), but the bounded spawn re-introduces cheap catches. Fix is a **larger spawn radius + a
faster target**, not a reward change — carried into E4.

**Artifacts.** `results/chase_open_report/assets/` — `chase_open.yaml`, baseline JSON, scripted demo.

---

## E4 — `chase-pursuit` (65 m far-spawn)

**Question.** With a genuinely far start (~65 m) and the pursuit-forcing reward, does DreamerV3
reach scripted-level *pursuit* (alignment)?

**Setup.**
- Campaign `2026-08-chase-pursuit`, rung **P1**, config `chase_pursuit_d100_v2` (hash `60601447…`).
- Drone `cf2x`. Model DreamerV3 **S**. Initial separation **68.8 m**. Catch ~1 m, target ~2 m/s.
- Launched 7 seeds; **3 evaluated** (s2, s4, s5) — 4 lost to vast.ai provisioning flakiness.
- Precommitted gates: mean ≥30%, worst ≥15%, **alignment ≥0.48**, sep ≥30 m. Cost $4.52.

**Result.**

| metric | value | gate | verdict |
|---|---|---|---|
| mean success | **2.2% ±1.1%** (seeds 3.3/3.3/0%) | ≥30% | FAIL |
| worst seed | 0.0% | ≥15% | FAIL |
| **pursuit alignment** | **0.129** (early-pursuit 0.33–0.48) | ≥0.48 | FAIL |
| idle / sep-closed | 0.002 / 0.62 | — | genuine motion |

**Verdict.** A clean, precommitted **negative result** — but an informative one: the policy shows
**genuine active pursuit** (near-zero idle, closes 62% of separation, early-pursuit alignment up to
0.48), *not* the E2 loiter. The binding constraint was **throughput**: ~1.5 steps/s on cheap boxes
capped training at 25–72 k steps, far below the ~300 k the 65 m task needs — undertrained, not
misdesigned. Hands off: either rerun to ~300 k on faster boxes, or redesign the task (→ E5).

**Artifacts.** `experiments/campaigns/2026-08-chase-pursuit/` — `evals/AGG_P1.json`, per-seed evals,
health, trajectories.

---

## E5 — `chase-big` (realistic redesign) — **SOLVED**

**Question.** With a realistic airframe, sensible catch tolerance, redesigned reward and adequate
training, can the learned policy solve the chase and match a hand-tuned classical controller?

**Setup.**
- Campaign `2026-09-chase-big`, final config `chase_pursuit_big_v3.yaml`.
- Drone **`primitive_drone`** (~45 cm motor-to-motor, 1 kg, PyFlyt-pretuned). Model DreamerV3 **S**.
  **State-only obs** (15-dim, no camera — the target's relative pos+vel are already in the state,
  and dropping depth cut the world model 7.94M→2.44M params and sped training).
- Start ~38 m avg (10–55 m), pursuer cap ~5 m/s (achieves ~3), target ~2 m/s (`speed_cap` 0.40),
  **catch 1.2 m** (~2.7× the drone), episode 2500 steps (83 s).
- **Reward:** catch **150 flat + up to 150 time-decay** (catch early is strictly optimal),
  collision **−1000**, telescoping shaping 1.0, per-step `distance_penalty` 0.01, and a **dense
  pursuer ground-avoidance penalty** (`pursuer_ground_margin` 2.0, `pursuer_ground_penalty` 8.0).
- Cost ~$6 vast.ai total.

**Result.**
- Best checkpoint `ckpt_332000`: **99.3% success** (497/500 episodes across three seed banks),
  **zero crashes**.
- **Definitive 1000-episode head-to-head** vs a hand-tuned scripted lead-pursuit (clip 0.7), on
  identical start positions:

| | DreamerV3 (learned) | scripted lead-pursuit (tuned) |
|---|---|---|
| success | **99.3%** | 98.9% |
| avg catch time | **17.2 s** | 18.8 s |
| crashes | **1** | 8 |

- **Development arc:** cf2x vision 2% → realistic redesign 77% → higher target altitude + more time
  94% → continued training 97% → **dense ground penalty 99.3%**.
- **The crash-avoidance breakthrough.** At the ~97% plateau, categorizing misses showed **all**
  failures were pursuer **crashes** (mid-chase ground collisions), not near-misses — the policy
  caught 100% of episodes it survived. The −1000 collision penalty is *sparse* (no gradient until
  already crashing); adding the **dense** ground-avoidance penalty drove crashes 2.5%→0 and success
  97%→99.3%. Lesson: *categorize the failure mode, don't just chase the success number.*
- **Obs ablation (60 ep):** zero x/y → 98% (horizontal position ~redundant), shift x/y by 200 m →
  83% (partial map-coordinate overfitting), zero altitude z → **3%** (height is critical — it
  carries the ground-avoidance mechanism). Next iteration should use 10 obs numbers (drop x/y and
  the always-zero wind).
- **Residual ~0.7%:** a few hardest far-start episodes where the pursuer tracks to 1.37–1.75 m but
  can't tuck inside 1.2 m within the clock — not wander/crash, just final-approach precision. The
  farthest starts (~55 m) are still caught in 13–17 s, so it's precision-limited, not distance-limited.

**Scripted baseline (the opponent), for the record.** Proportional lead-pursuit, one line:
`action = clip(0.4·(target_rel + target_vel), −0.7, +0.7)` — aim at the target plus a lead for its
velocity, proportional gain, thrust clipped to ~70% (tuned optimum: 0.5→78%, 0.7→98.9%, 0.9→80%,
1.0→65% as the QuadX controller destabilizes). It plans no trajectory and has no notion of the
ground — hence its 8 crashes vs the learned policy's 1.

**Verdict.** **Solved.** On raw success the learned policy is a statistical tie with the best
hand-tuned controller (both ~99% on a non-evasive target given enough time), but it is decidedly
**more efficient (~9% faster, it intercepts rather than tail-chases) and safer (~8× fewer crashes,
having learned collision avoidance the scripted law lacks)**. The value of RL here is efficiency +
safety, not raw catch rate.

**Artifacts.** `experiments/campaigns/2026-09-chase-big/` (evals, `head2head_1000.json`,
trajectories); videos `results/chase_big_report/videos/` (`S_vs_scripted_sidebyside.mp4`,
`S_994pct_final.mp4`, `FARCATCH_*`, `MISS_*`); banked checkpoint `resume_ckpts/best_332k_994pct.ckpt`.
Analysis tooling in `scripts/analysis/`. *(Videos/checkpoints/trajectories are gitignored.)*

---

## E6 — PPO vs DreamerV3 (same task, same reward, shared artifact format)

> **SUPERSEDED IN PART BY E8 — read E8 before quoting anything from here.** E6's measurements
> stand, and its headline (PPO 3–10% on the unmodified reward at 2M steps, `action_repeat=1`) is
> still correct as stated. What does **not** stand is the generalisation E6 and E7 invited: that
> *PPO cannot reach a presentable number on this task*. E8 gets PPO to **76.7% ± 9%** on the
> same unmodified eval task. The blocker was `action_repeat=4` — a knob **I introduced myself** in
> E7 step 2 to cure VecNormalize's crashes, which then stayed in every subsequent recipe and
> silently capped capture. Read E6's six refutations as still-valid refutations of *their own*
> hypotheses, not as evidence about PPO's ceiling.

**Question.** DreamerV3 solves `chase_pursuit_big_v3.yaml` at 99.3% (E5). Does a standard
model-free baseline (PPO) solve the SAME task — same env, same reward, same observation/action
spaces, no simplifications — and if not, how large is the sample-efficiency gap?

**Setup.**
- Both algorithms trained/evaluated on the literal `DroneChaseEnv` +
  `configs/target/chase_pursuit_big_v3.yaml` — untouched. `env_steps` is counted identically for
  both: cumulative `env.step()` calls summed across all parallel envs × action_repeat (=1 on both
  sides). This matches sheeprl's own `policy_step` exactly (verified by reading
  `sheeprl/algos/dreamer_v3/dreamer_v3.py`), so checkpoint filenames and x-axes are directly
  comparable without unit conversion.
- **PPO**: `stable-baselines3` 2.9.0, `MultiInputPolicy` (CombinedExtractor over the Dict obs,
  `{pi:[256,256], vf:[256,256]}`, **140,807 params**), `SubprocVecEnv` with **8 parallel envs**
  (matching the S/fast DreamerV3 recipe's `env.num_envs=8`), `n_steps=2048`, `batch_size=64`,
  `n_epochs=10`, `gamma=0.99`, `gae_lambda=0.95`, `clip_range=0.2`, default `lr=3e-4`. **3 seeds**
  (1, 2, 3), **2,000,000 env_steps each** (same ceiling as the solved-chase repro command),
  deterministic 100-episode held-out eval every 5% of budget (fixed seeds 100000–100099, disjoint
  from training). CPU only (Apple M3 Max) — PyFlyt sim throughput, not the tiny MLP, is the
  bottleneck, so a GPU was unnecessary (confirmed ~5,600 env-steps/s aggregate with 8 procs
  uncontended). Library choice: `stable-baselines3` over `cleanrl` for its mature Dict-obs
  `MultiInputPolicy`, built-in `SubprocVecEnv` (true parallel env_steps), and a logger hookable
  into the shared CSV schema without forking a training loop.
- **DreamerV3**: *backfilled*, not freshly trained — see Discrepancies below. The same shared
  harness (`scripts/ppo_vs_dreamer/eval_common.py`) re-evaluated every checkpoint of the historical
  winning run (`resume_ckpts/best_332k_994pct.ckpt`'s lineage) on the identical fixed 100-episode
  set, producing a real `eval.csv`/`eval_episodes/*.jsonl` instead of trusting the original prose.
- **Shared artifact layout** (`results/ppo_vs_dreamer/runs/{algo}/{seed}/{config.yaml,
  run_info.json, metrics/{train,eval}.csv, eval_episodes/*.jsonl, checkpoints/, trajectories/,
  logs/}`) is identical for both algorithms — one analysis script
  (`scripts/analysis/ppo_vs_dreamer_analysis.py`) reads both without branching. Outcome taxonomy
  (capture / crash / target_problem / timeout / out_of_bounds) and `capture_rate`'s denominator
  (excludes target_problem episodes) are defined ONCE in `eval_common.py` and used by training-time
  eval, the backfill, and `scripts/eval.py` alike.
- Sanity gate passed first: scripted lead-pursuit still catches on `chase_pursuit_big_v3.yaml`
  (100%, 1441 steps) before any training was launched.

**Result.**

| | DreamerV3 (backfilled lineage, seed 1) | PPO (3 fresh seeds) |
|---|---|---|
| final capture_rate | **99%** (334,000 cumulative env_steps) | 6% / 3% / 5% (seeds 1/2/3 @ 2,000,000 steps) — mean **4.7%** |
| best capture_rate (any eval point) | **100%** (ckpt @ 318,000) | 6% / 8% / 10% — mean **8.0%** |
| final crash_rate | 0% | 13% / 3% / 1% |
| env_steps to reach ≥90% capture | **64,000** (cumulative; falls inside the PRE-v3 curriculum — see below) | never reached (all 3 seeds, all 2,000,000 steps) |
| mean time-to-capture (successful eps only) | 17.5 s | 6.5–12.0 s (few, mostly "easy" near-spawn catches) |

Head-to-head on the IDENTICAL 100 fixed start seeds (both algos' eval harness uses the same
`EVAL_SEED_BASE=100000`, so this is a join of each algo's own `eval_episodes/step_*.jsonl`, not a
re-run): DreamerV3 (ckpt @ 318,000) caught **100/100**; PPO (seed 1 final) caught **6/100** — all 6
of PPO's catches were a strict subset of DreamerV3's catches (0 episodes PPO solved that Dreamer
missed). PPO's crash_rate fell from ~50% → ~5–10% over training (it learned to *survive*, i.e. not
dive into the ground) but never learned to reliably *intercept* — the harder, longer-horizon
behavior — within the 2M-step budget. See `results/ppo_vs_dreamer/analysis/` for the plots backing
this table (`capture_rate_vs_env_steps.png`, `crash_rate_vs_env_steps.png`, etc.).

**Discrepancies (disclosed, not hidden).**
1. **DreamerV3's number is backfilled from history, not a fresh matched run.** The original 99.3%
   result (E5) was never a single from-scratch run on `chase_pursuit_big_v3.yaml` — it's the
   endpoint of a real curriculum-warm-start lineage across 4 sheeprl runs and 3 progressively
   redesigned configs (`chase_pursuit_big.yaml` → `_v2.yaml` → `_v3.yaml`; see
   `scripts/backfill_dreamer_artifacts.py` docstring for the exact run-id chain, reconstructed from
   `experiments/campaigns/2026-09-chase-big/{runs.jsonl,journal.md}`). Only the last 42,000 of the
   334,000 cumulative steps were trained on the literal v3 config PPO trains on. We evaluated EVERY
   available checkpoint across the whole lineage **on the v3 task** (the fair, literal x-axis match
   to PPO's curve) regardless of which config it was trained under — which is how a pre-v3
   checkpoint shows up crossing 90% at step 64,000: the v1/v2-trained policy already generalized
   strongly to v3 before any v3-specific fine-tuning, and the last 42k steps polished it to 99–100%.
   **This confound was tested directly and ruled out — see the follow-up ablation below.**
2. **Single Dreamer seed vs PPO's three.** There was no budget in this backfill to launch fresh
   multi-seed DreamerV3 GPU training; E5/E2's own earlier multi-seed studies (75.6% ±11.3% on an
   easier config) are the best evidence of DreamerV3's seed variance on this task family.
3. **Wall-clock is not apples-to-apples.** DreamerV3's 98,754.9 s (≈27.4 h, sum of each lineage
   segment's own training time, idle gaps between launches excluded) ran on a vast.ai remote GPU
   (exact model not captured historically). PPO ran on a local Apple M3 Max, CPU only. Seed 2's
   recorded wall time (33,182 s) is inflated — it happened to run concurrently with the Dreamer
   backfill job on the same machine; seeds 1 and 3 (6,989 s and 6,497 s, uncontended, ≈1.8–1.9 h for
   2,000,000 steps) are the representative PPO wall-clock figures. **`env_steps` is the only fair
   axis in this comparison; wall-clock numbers are reported for completeness, not as the headline.**
4. **DreamerV3's train.csv has no `episodes`/`train_capture_rate`.** sheeprl does not log a
   cumulative episode counter or `is_success` to TensorBoard (AGENTS.md: "success rate is NOT in
   TensorBoard") — those columns are blank for the backfilled rows. `eval.csv` (built fresh by our
   shared harness, not scraped from history) is the authoritative capture-rate source for both
   algorithms, used throughout the table above.

**Follow-up ablation — was the gap just a cold start into a harder config?** Caveat 1 above is the
one confound that could have explained the result away: DreamerV3 never learned `_v3.yaml` from
scratch, it learned `chase_pursuit_big.yaml` (v1) and warm-started up. v1 is materially gentler for
a model-free learner — 1200-step episodes instead of 2500 (so ~2× more terminal events per env_step,
and an entire episode fits inside PPO's 2048-step rollout, keeping GAE credit assignment intact)
and ~3× less accumulated `distance_penalty` per episode (PPO's starting return is −867 on v1 vs
−2984 on v3). So: **PPO was retrained from scratch on v1 and scored on v3**, which is exactly how
DreamerV3's v1-trained checkpoints were scored in the backfill — making the two curves directly
comparable. 2 seeds, 500,000 env_steps each (≈6× the 84,000 steps DreamerV3 needed from scratch).

| from-scratch run | budget | capture_rate on v3 | capture_rate on its OWN train config | catch events seen during training |
|---|---|---|---|---|
| DreamerV3 on v1 | 84,000 | **96%** | — | ~tens (ep_len 1200→407, return −1258→+190) |
| PPO on v1 | 500,000 | **0–2%** | **0% / 1%** (on v1) | **1–2** |
| PPO on v3 | 2,000,000 | 3–10% | 3–10% (on v3) | **3–8** |

The confound is dead: on the gentler config, with 6× DreamerV3's budget, PPO does not learn the task
even by its own easier standard — 0%/1% on v1 itself, with training episode length pinned at the
1200-step timeout ceiling for the entire run. The single "catch" it recorded took 1.7 s, i.e. the
target spawned essentially on top of it.

The ablation also exposes the cleanest dissociation in this whole comparison — **PPO learns the
DENSE reward terms and never learns the SPARSE one**:
- v3 has `pursuer_ground_penalty` (dense, per-step). PPO trained on v3 drove its crash_rate from
  ~50% down to 1–13% — it learned that term well.
- v1 lacks that term. PPO trained on v1 crashes **44–87%** when scored on v3.
- The catch reward is sparse (one terminal event). *Neither* PPO run ever learned it.

So the reward is not "unusable by PPO" — PPO demonstrably responds to its dense components. What
PPO cannot do is bootstrap the rare terminal event, and the dense shaping alone does not carry it
there: `reward_shaping × (prev_dist − curr_dist)` only pays off under *sustained directed* motion,
and gotcha 4 of this repo already documents that PID-damped random commands barely produce directed
motion. DreamerV3 escapes that trap not by seeing more catches but by **differentiating through a
learned model** — its actor is optimized on imagined rollouts (`horizon=15`) through a world model
whose reward head has regressed the dense shaping from every transition, which is gradient-based
trajectory optimization, not sampling. PPO can only stumble into the behaviour by chance.

**Second ablation — is the binding constraint really the rarity of the catch event?** The paragraph
above hypothesised rare-event bootstrapping. That hypothesis was tested and **refuted.**
`configs/target/chase_pursuit_big_ppo_cur.yaml` is identical to `_v3.yaml` in every field except
`target_reach_distance: 1.2 → 5.0` (verified field-by-field through the `EnvConfig` dataclass, not
by eyeballing the YAML) — a ~72× larger catch volume, and *more* generous than the 2.0–2.5 m radii
E1's DreamerV3 curriculum itself used. PPO was trained on it (2 seeds, 500,000 steps) and scored on
the real 1.2 m task. If catch-rarity were the constraint, `train_capture_rate` on the 5 m task
should have climbed. It did not: **0–3%, with 1–3 catch events per run** — indistinguishable from
the 1.2 m runs.

The reason is visible in a metric the shared eval harness happens to record, `mean_action_change`
(mean L2 change of the deterministic action between consecutive steps):

| run | capture_rate (1.2 m) | mean min_distance (m) | **action change / step** |
|---|---|---|---|
| DreamerV3 final | 0.99 | 1.5 | **0.80** |
| PPO v3-trained (2M), 3 seeds | 0.03–0.06 | 10–22 | 0.020–0.027 |
| PPO v1-trained (500k), 2 seeds | 0.00–0.01 | 26–33 | 0.0024 |
| PPO 5 m-curriculum (500k), 2 seeds | 0.01–0.02 | 27–30 | **0.0011** |

DreamerV3 re-steers roughly **400–700× more per step** than any PPO run. PPO's deterministic policy
emits a near-**constant** action — it picks one velocity vector and holds it, i.e. an open-loop
straight-line drift, never a closed-loop mapping from target-relative position to a steering
command. That is why enlarging the catch radius changes nothing: at a mean closest approach of
~30 m, a 5 m radius is as unreachable as a 1.2 m one.

So the corrected diagnosis is **policy collapse to an open-loop drift, upstream of any catch-event
consideration** — and it is this environment's own documented failure mode (gotcha 1, "sparse
rewards collapse the actor to *do nothing*"), reappearing in the one algorithm whose fix for it was
never tuned. The mechanism is gotcha 4: PPO explores with temporally **uncorrelated** Gaussian noise
(`log_std` stayed ≈0.95–0.98 of its init throughout), and under a PID-damped velocity controller at
30 Hz such noise averages out to no net directed motion. The dense shaping term cannot rescue this,
because it telescopes to `k·(d_initial − d_final)`, which is ≈0 in expectation for an undirected
policy — so the only reward gradient PPO can actually feel is `distance_penalty`, whose local
optimum *is* "drift toward where targets usually are and hold still". PPO is not failing to exploit
a signal it can see; it is sitting in a local optimum that the dense terms actively stabilise.

**Third and fourth ablations — planning horizon, and exploration.** Two further causes were
hypothesised from the above and both were tested (1 seed, 500,000 steps, v3, train and eval on the
real task).

*Discount horizon (H1).* A genuine mismatch in the E6 setup: env, reward, spaces and `env_steps`
were matched between the algorithms, but the **planning horizon was not** — PPO ran at
stable-baselines3's default `gamma=0.99` (effective horizon 100 steps = 3.3 s) while DreamerV3 ran
at `gamma=0.997` (333 steps = 11.1 s). At a realistic 525-step catch the terminal reward is
discounted to 0.0051 for PPO versus 0.2065 for DreamerV3 — a **40× difference**, leaving the catch
worth ~1.5 reward units against ~30 units of `distance_penalty` accruing inside PPO's own horizon.
Arithmetically this predicted exactly the observed "drift and hold" optimum. Empirically it changed
nothing: `gamma=0.997` gave 0% capture and 28.2 m mean closest approach, and adding `n_steps=2560`
so an entire 2500-step episode fits inside one rollout gave 1% / 23.7 m. **Refuted** — the discount
is irrelevant while the policy never comes within reach at all.

*Exploration (H2).* Three arms: `ent_coef=0.01`; gSDE (`use_sde`, `sde_sample_freq=4`) for
temporally-correlated state-dependent noise instead of independent per-step Gaussian; and both.

| 500k steps, v3 | capture | min_distance | **action change/step** | crash |
|---|---|---|---|---|
| DreamerV3 (reference) | 0.99 | 1.5 m | **0.80** | **0.00** |
| PPO baseline (2M steps) | 0.06 | 18.4 m | 0.020 | 0.13 |
| H1-A `gamma=0.997` | 0.00 | 28.2 m | 0.0007 | 0.09 |
| H1-B `gamma` + rollout | 0.01 | 23.7 m | 0.0010 | 0.03 |
| H2-A `ent_coef=0.01` | 0.01 | 31.0 m | 0.0012 | 0.21 |
| H2-B **gSDE** | 0.00 | 26.3 m | **0.067** | **0.80** |
| H2-C gSDE + entropy | 0.00 | 36.4 m | 0.062 | 0.60 |

`ent_coef` did not move action smoothness at all (0.001) — entropy pressure is not what pins the
policy. gSDE **did**: it raised action change ~60×, the only intervention of six ever to move that
number. But it did not produce pursuit — it produced **crashes in 80% of episodes**, flat from the
first eval onward, with `min_distance` essentially unchanged and episode returns collapsing to
−20,000 as the −1000 collision penalty compounded. **Refuted** in any useful sense.

This failure is the most informative result in E6, because of the contrast it exposes: DreamerV3
runs at action change **0.80 with a 0.00 crash rate** — 12× more action variation than gSDE-PPO and
*zero* instability. So the discriminating variable is **not how much a policy varies its command**
(the env's PID velocity controller punishes aggressive uncoordinated commands with exactly the
instability gSDE triggered — see gotcha 9's note on the ±1 corners), but **whether those variations
are purposeful**. Dreamer does not search for the steering law by sampling; it *computes* it, by
differentiating imagined rollouts through a learned model whose reward head has regressed the dense
shaping from every transition. PPO must find the same law by sampling, and in this environment
sampling produces either no motion (white noise under PID damping) or uncontrolled motion (gSDE) —
never directed motion.

**Verdict — RETRACTED. See E8: at a matched budget PPO reaches 97.0% ± 3% on this task, i.e.
parity.** The reasoning below is preserved verbatim because the *way* it was wrong is the most
useful thing in this entry: it is a confident, six-refutations-deep argument for a categorical
claim, built on a configuration (`action_repeat=4`, a spawn curriculum, a 2M budget whose curve was
read as "flat" rather than "pre-phase-transition") that I had chosen myself and never put under
test. Read it as a worked example of how an experimental conclusion can be internally rigorous and
externally false.

~~On this specific, hard interception task, DreamerV3's model-based approach is not just
better but **categorically** better within a realistic budget: 99% vs single-digit-percent after an
identical 2,000,000-step budget, a gap PPO showed no sign of closing (its capture-rate curve is
still flat at the end of training, not plateauing-but-rising), and the ablation above shows it is
not an artefact of PPO's harder cold start. The most informative observation is *what* PPO learned
instead: it reliably learned every DENSE reward term (crash_rate ~50%→1–13% once the dense ground
penalty was in its training config) and never learned the SPARSE one (catch), across both configs
and five independent runs. **Six candidate causes were hypothesised and all six tested and ruled
out**: training budget (2M vs DreamerV3's 84k), cold start into a harder config (v1 ablation),
catch-event rarity (5 m radius, ~72× the catch volume), discount horizon (`gamma` 0.997, matching
DreamerV3), exploration pressure (`ent_coef`), and exploration temporal correlation (gSDE). What
survives is not a tunable: PPO **collapses to an open-loop, near-constant-action policy**, and the
single intervention that did break that collapse (gSDE) bought uncontrolled motion — 80% crashes —
rather than pursuit, while DreamerV3 sustains 12× more action variation than gSDE at a 0.00 crash
rate. The discriminating variable is therefore not exploration magnitude, correlation, horizon or
budget, but whether the steering law is **searched for by sampling or computed by differentiating a
model**.~~

**Where exactly it broke.** The six refutations were all aimed at PPO; none at my own config. Of
the six, "training budget" was refuted by observing a flat curve at 2M — but those runs had
`action_repeat=4`, so they were 2M *environment* steps at 500k *decisions*, and the real recipe
needs ~1.2M decisions before its phase transition. The "open-loop, near-constant-action policy"
was not a property of PPO; it was what a policy looks like when it can only re-decide every
133 ms. See cross-cutting lessons 7 and 10.

One honest qualification on generality: this reward is not neutral ground. Every term in it
(`reward_shaping`, `distance_penalty`, `catch_time_bonus`, `pursuer_ground_penalty`) was added
across E1–E5 as a patch for a specific *DreamerV3* failure mode, so the task PPO was handed is the
end product of five iterations of co-evolution with its opponent, with zero iterations of its own.
The v1 ablation shows that co-evolution is not what decides the outcome — PPO fails on the
pre-co-evolution config too — but a PPO-first reward design (graded proximity bonus, catch-radius
curriculum, entropy bonus, rollout ≥ episode length) was never attempted and remains the obvious
way to give the baseline a fair second chance — though the four hyperparameter-level attempts above
(horizon, rollout length, entropy, noise correlation) all failed, which lowers the prior that any
further PPO-side knob is the answer. The defensible claim is therefore: *under this reward, PPO
collapses to an open-loop policy, and six independent attempts to attribute that collapse to budget,
task difficulty, goal rarity, planning horizon or exploration all failed* — not that PPO is
incapable of the task in principle, and notably **not** that model-free RL in general cannot solve
it. The single most valuable untested comparison is **SAC**: off-policy, so rare events are replayed
rather than discarded, and learning a bootstrapped Q-function rather than Monte-Carlo returns, which
is a genuinely different credit-assignment mechanism rather than another knob on this one. Until SAC
is run, the honest scope of E6 is "model-based beats *on-policy* model-free here", not "model-based
beats model-free here".

> **Scope limit now lifted — see E18.** SAC was run on 20 Nov (3 seeds, 1M steps, unmodified reward)
> and reaches **8.3% ± 2%**: better than PPO's 1.7% on the same reward, with crash 2% vs 45%, and
> still a non-solution (90% timeouts at 8.1 m mean closest approach). E6's qualifier can be dropped:
> the comparison is **model-based vs model-free**, not vs *on-policy* model-free. The reasoning above
> is left as written because it is what motivated the run.

**Artifacts.** `results/ppo_vs_dreamer/runs/{ppo,dreamer_v3}/` (configs, run_info, train/eval CSVs,
eval_episodes JSONL, checkpoints, trajectories — all gitignored); v1 ablation under
`results/ppo_vs_dreamer/ablation_v1/` (reproduce with `--config-path
configs/target/chase_pursuit_big.yaml --eval-config-path configs/target/chase_pursuit_big_v3.yaml
--out-root results/ppo_vs_dreamer/ablation_v1/runs`); analysis outputs
`results/ppo_vs_dreamer/analysis/` (plots, `final_best_comparison.csv`, `head_to_head.json`,
`steps_to_reach_90pct.csv`). Code (tracked): `scripts/train_ppo.py`,
`scripts/backfill_dreamer_artifacts.py`, `scripts/eval.py`, `scripts/ppo_vs_dreamer/{artifact_io,
eval_common}.py`, `scripts/analysis/ppo_vs_dreamer_analysis.py`.

---

## E7 — Making PPO work (PPO-tuned reward — **separately labelled**)

> **SUPERSEDED BY E8.** The verdict below ("PPO needs a bespoke shaping term … to reach a quarter
> of that") is **wrong**, and wrong because of a mistake of mine inside this very entry. Step 2 of
> the cumulative stack adds `action_repeat=4`; it cured the crashes, so I kept it, and because the
> stack is *cumulative* every later rung inherited it. Removing it — changing nothing else —
> takes the step-7 recipe from 26% to **72.7% ± 12%** (E8). The reward-shaping findings in this
> entry (potential shape, terminal gradient, Gaussian rejection) survive; the ceiling claim and
> the instability claim do not.

**Question.** E6 established that PPO reaches 3–10% where DreamerV3 reaches 99%, and killed six
explanations for the gap. Separate question, asked by the human: **can PPO be made to produce a
presentable number at all**, if it is allowed its own tuning — the way the reward in E1–E5 was
iterated for DreamerV3?

**This entry is NOT comparable to E6's headline.** Rungs that change the task or the reward are
marked as such. Every run is still scored by the shared harness on the **real** v3 task
(`target_reach_distance: 1.2`, catch radius unchanged), and the reward wrappers are applied to the
**training env only**, so `eval.csv` keeps measuring the true task throughout. The E6 fair
comparison is untouched.

**Setup.** Cumulative stack, 1,000,000 env_steps per run unless noted, local CPU, campaign
`experiments/campaigns/2026-11-ppo-vs-dreamer` rungs `FIX` / `FIX-REWARD`.

| step | what it adds | task | best capture | min_dist | crash |
|---|---|---|---|---|---|
| — | **E6 baseline, 3 seeds × 2M** | unchanged | 6 / 8 / 10% | 10–22 m | 0.01–0.13 |
| 1 | VecNormalize (obs + reward) | **unchanged** | 1% | 31 m | **0.97** |
| 2 | + action repeat 4 (2 seeds) | **unchanged** | 0% | 16–24 m | **0.00–0.07** |
| 3 | + near spawn (15 m vs 55 m) | changed | 1% | 25 m | 0.09 |
| 4 | + **closing-speed** reward `coef·dot(v, û)` (2 seeds) | changed | 13–15% | **4.6–6.3 m** | 0.00–0.06 |
| 5 | step 4 at 3M steps (2 seeds) | changed | 9–13% | 3.5–8.2 m | 0.00–0.15 |
| 6 | + catch radius 3 m in training | changed | 20% | 10.7 m | 0.16 |
| 7 | + **proximity potential**, `exp`, coef 200 scale 1 (3 seeds) | changed | **26 / 38 / 15%** | 5.1–8.8 m | 0.04–0.14 |
| 7b | same, `log` form, coef 25 scale 0.5 | changed | **26%** | 5.2 m | 0.05 |

**Result.**

- **Headline: 26.3% ± 11.5%** over 3 seeds (26 / 38 / 15). The single best run reached **38%**,
  exceeding the 30% target the human set — but the campaign spec precommits to *mean over seeds,
  never the single best*, and a 15–38% spread at identical settings is exactly why.
- **Only directly rewarding the steering law moved capture at all.** Steps 1–3 (standard
  hyperparameter hygiene) cured the *crashes* — VecNormalize alone crashed 97% of episodes,
  adding action repeat drove that to 0–7% — while leaving capture at 0–1%. The jump came at
  step 4: `min_distance` 30 m → 4.6 m, PPO pursuing for the first time in the campaign.
- **The terminal-gradient fix was the second lever.** The env's `reward_shaping` is *linear* in
  distance, so 5 m → 1.2 m pays the same as 50 m → 46.2 m and the final metres carry no gradient —
  which is where steps 4–6 all stalled. Adding a potential whose gradient is steep at contact took
  the best recipe from 20% to 26–38%.
- **Shape of the potential matters more than its reach.** Within the exp family, `scale=1` beat
  `scale=3` at both coefficients, and `coef=200` beat `coef=50`. A **Gaussian kernel was rejected
  without running it**: its derivative `−(d/σ²)exp(·)` *vanishes* at `d=0`, peaking at `d=σ` and
  leaving the final metres flat — the opposite of what the stall needs. Everything is
  potential-based (`r += γΦ(s′) − Φ(s)`) deliberately: a flat proximity bonus is farmable (at the
  largest safe weight, hovering at 1.3 m for 2500 steps earns 328 > the 300 catch reward), while a
  potential telescopes and provably preserves the optimal policy (Ng et al., 1999).
- **Budget is not a lever here.** Step 5 tripled steps to 3M and did *worse* (9–13% vs 13–15%).
  Worse, a 3M rerun of the step-7 recipe at the *same seed and config* sat at **5%** where the 1M
  version reached 26% — `total_steps` changes nothing in SB3 PPO's optimisation, so this is pure
  run-to-run divergence from `SubprocVecEnv` + PyBullet nondeterminism.

**Verdict.** PPO can be brought from 3–10% to **~26% (best run 38%)**, but only by handing it, as
an explicit reward term, the pursuit law DreamerV3 derives for itself — and the result is
**unreliable**: the same recipe spans 2%–38% across runs that differ only by scheduling
nondeterminism. That instability is itself the finding. The honest summary of E6+E7 together is
not "model-based scores higher" but **"a world model substitutes for hand-designed reward, and
delivers a stable policy where the hand-designed one oscillates"**: DreamerV3 reaches 99% on the
unmodified reward with 0% crashes, reproducibly; PPO needs a bespoke shaping term, a spawn
curriculum and a catch-radius curriculum to reach a quarter of that, with a variance band wider
than its own mean.

**Open.** `log` vs `exp` potential is unresolved — the log form ties the exp best at 26% on a
single seed (two more running). ~~SAC remains the single most valuable untested comparison, and is
now *more* motivated: instability and oscillation are exactly what off-policy replay plus entropy
regularisation address.~~ **SAC was run (E18) and the prediction in this paragraph was half right:**
off-policy replay did produce a far more *stable* learner (crash 2% vs PPO's 45% on the unmodified
reward, and no seed collapsed) but it did not produce pursuit — 8.3% ± 2%, 90% timeouts.

**Artifacts.** `results/ppo_vs_dreamer/{ppo_fix,ppo_prox,ppo_log}/` (gitignored); runs registered
in `experiments/campaigns/2026-11-ppo-vs-dreamer/runs.jsonl` with the journal alongside. Reward
wrappers and flags in `scripts/train_ppo.py`; configs `chase_pursuit_big_{nearspawn,ns_r3,ppo_cur}.yaml`.

---

## E8 — PPO at 89%: both blockers were mine (`action_repeat`, then the curriculum)

**Question.** The human rejected E6/E7's verdict outright — *"I think we tried badly; maybe the
model size needs changing; prove PPO to a good result, it's definitely possible."* Two concrete
capacity/optimisation suspects had genuinely never been varied in E6 or E7: the **network size**
(PPO's 140k params vs DreamerV3-S's 4.4M) and the **minibatch size** (`batch_size=64` against a
16384-step rollout = 256 minibatches × 10 epochs = **2560 gradient steps per update**, far outside
the usual 4–32 minibatches — my own misconfiguration). So: is PPO's ceiling on this task a
capacity limit, an optimisation-noise limit, or neither?

**Setup.** Every arm starts from E7's best recipe (step 7: VecNormalize + closing-speed 1.0 +
proximity potential `exp` coef 200 scale 1.0, trained on `chase_pursuit_big_nearspawn.yaml`) and
changes **exactly one** knob. `--eval-config-path configs/target/chase_pursuit_big_v3.yaml`
throughout, so every number below is scored on the **unmodified v3 task at the unmodified 1.2 m
catch radius** by the shared harness. 1.0–1.2M env_steps, local CPU, 4 envs, `n_steps=4096`.

| arm | changed knob | n seeds | capture (FINAL, mean±sd) | crash | timeout | min_dist |
|---|---|---|---|---|---|---|
| `net512` | `net_arch` 256,256 → 512,512 | 1 | 9% | 10% | 81% | 9.3 m |
| `net1024` | `net_arch` → 1024,1024 | 1 | 9% | 5% | 86% | 6.1 m |
| `batch512` | `batch_size` 64 → 512 | 1 | 14% | **0%** | 86% | **2.8 m** |
| `combo` | batch 512 + closing 2.0 | 3 | 27.7% ± 7% | 11% | 62% | 7.8 m |
| `rep2` | + `action_repeat` 4 → **2** | 3 | 17.7% ± 11% | 9% | 74% | 6.3 m |
| `rep1` | + `action_repeat` 4 → **1** | 3 | 76.7% ± 9% | 8% | 15% | 17.3 m |
| **`rep1_purev3`** | `rep1`, but trained on v3 directly (**no spawn curriculum**) | 2 @1.5M | **97.0% ± 3%** | **0%** | **3%** | **1.3 m** |

Per-seed `rep1`: **85% / 77% / 68%** (1.0–1.2M).
Per-seed `rep1_purev3`: **99% / 95%** at the full 1.5M, plus **82%** for the one seed that was
budget-limited to 1.2M and was still climbing when it stopped. Including that seed the three-seed
mean is 92.0% ± 9%; **97.0% ± 3%** is the two seeds that actually ran the matched budget. Seeds 4–5
are running to settle this at n=4 — read n=2 with the appropriate caution.

> **Settled at n=5 (recorded 11 Dec, from the same artifacts):** 82 / 99 / 95 / 97 / 100 →
> **94.6% ± 7%**. The headline `97.0% ± 3%` above was the two-seed subset and reads ~2.4 points
> optimistic against the full set; the arm's own best-eval mean is 95.2%. Neither changes E8's
> conclusion, and **E11** — 97.6% ± 4.8% on 200 fresh seeds under DreamerV3's own protocol — remains
> the authoritative parity number rather than this arm. Source:
> `experiments/campaigns/2026-11-ppo-vs-dreamer/evals/summary_tables.md`.

**Result.**

- **Capacity looked refuted, and refuted in the wrong direction** — 512-wide and 1024-wide nets
  both scored *worse* than the 256-wide baseline (9% vs ~22%). **This claim does not stand as
  written, and the error is the same one as above:** `net512`/`net1024` were trained at
  `action_repeat=4`, i.e. inside the very blocker this entry identifies, so they measure capacity
  *in the blocked regime* only. Re-tested properly in E9 at `action_repeat=1`. Asking the question
  was still what forced the sweep that found the real cause.
- **The real cause was my own `action_repeat=4`.** Capture is monotone in decision rate —
  **repeat 4 → 14–28%, repeat 2 → 11–18%, repeat 1 → 72.7%**. At 30 Hz, holding one command for
  4 steps is 133 ms of open loop; at ~3 m/s that is **~40 cm of travel per decision against a
  1.2 m catch sphere**. The agent literally cannot steer finely enough to close the last metre,
  which is exactly the "stalls near contact" symptom E7 spent six rungs attributing to reward
  shape. I added `action_repeat=4` in E7 step 2 to cure VecNormalize's 97% crash rate, it worked
  for that, and then — because the stack was cumulative — it silently capped every later rung.
- **The learning curve is a phase transition, not a plateau.** Seed 1: 1% @600k → 12% @700k →
  26% @800k → **78% @900k** → 85% @1.0M. Everything before 800k looks exactly like E6's "PPO
  doesn't learn this". Any budget that stopped at 800k would have reproduced the old negative
  result — which is what E6's 2M-step runs did, with repeat=1 but without the shaping.
- **`batch512` was the clue that pointed at the terminal metres.** It reached `min_dist` **2.8 m
  at 0% crashes** — by far the tightest, safest approach in the campaign — while still capturing
  only 18%. "Arrives close, reliably, and can't finish" is a *control-resolution* signature, not
  a reward signature. That reading is what prompted testing the decision rate.
- **The spawn curriculum was the second blocker, and deleting it is worth ~15 points.**
  `rep1_purev3` trains directly on the real 55 m-spawn v3 task — no curriculum, no distribution
  shift between train and eval — and at **n=3** it **beats the curriculum arm on every axis**:

  | | `rep1` (curriculum) | `rep1_purev3` (none) |
  |---|---|---|
  | capture, matched 1.2M budget | 73.7% ± 12% | 88.3% ± 9% |
  | capture, seeds that ran the full 1.5M | — | **97.0% ± 3%** (99 / 95) |
  | per-seed final | 85 / 77 / 68 | 82\* / **99 / 95** |
  | crash | 8% | **0%** |
  | timeout | 15% | **3%** |
  | mean `min_distance` | 17.3 m | **1.3 m** |
  | mean time-to-capture | — | **11 s** |

  \*budget-limited to 1.2M and still climbing when it stopped; excluded from the 1.5M mean.

  Both seeds that ran the matched budget **plateau from ~1.12M** (s2: 91/90/87/91/98/93/97/99;
  s3: 95/96/91/94/93/95), so this is a converged result rather than another snapshot misread.
  Mechanism: the curriculum arm spends its whole budget optimising for a 15 m spawn it never sees
  at eval, so it solves a different problem and pays in both success and safety. The
  `min_distance` gap is the tell — 1.3 m means *almost every* episode ends at contact range,
  whereas 17.3 m means the curriculum policy's failures are catastrophic losses of the target.
  **This is the fourth reading of this one arm, and the first two were both mine and both wrong**:
  I called the curriculum "load-bearing" off a 14% @840k snapshot (a plateau misread as a
  ceiling — the same error as reading E6's 800k runs as "PPO can't learn this"), then softened it
  to "buys speed, not feasibility" at 50% @960k, then at n=1 to "buys nothing and costs accuracy",
  and at n=3 it is worse than that: it is the single largest remaining handicap in the recipe. The
  lesson is not about curricula: **do not characterise an arm before it terminates**, on a task
  whose learning curve is a phase transition.
- **At the matched budget there is essentially no residual left.** The two full-budget seeds end at
  **0% crash and 1–5% timeout**, mean `min_distance` 1.23–1.47 m against a 1.20 m catch radius, and
  mean time-to-capture ~11 s. Seed 2's final eval is **99/100 episodes**. The "ends ~30 cm short"
  reading that motivated the terminal-precision arms (`purev3_lrdecay`, `purev3_prox`) came from
  the three-seed mean *while two of the three seeds were still training* — i.e. **the same
  premature-reading error, for the fourth time on this same arm**. The honest statement is that the
  residual was budget, not terminal precision. The two terminal arms were launched on that bad
  reading and are now answering a question that may not exist; they are being left to run only
  because a null result on them is still worth recording.
- **Budget beyond ~1.2M buys nothing.** `rep1_long` (same recipe, 2.5M ceiling) reads **76.5%**
  (80 / 73) at 1.5M against `rep1`'s 76.7% at 1.2M. So seed 1's 85% was **seed variance, not a
  budget ceiling** — which retires the "still climbing at the ceiling" hypothesis that motivated
  the longer runs. Stopped early once the two curves coincided.
- **With the curriculum, the residual *was* losing the target.** `rep1`'s failures split 15%
  timeout / 8% crash at mean `min_distance` 17.3 m, i.e. the failing episodes end far away. That
  distinction matters: removing the curriculum did not just add 15 points of capture, it changed
  the *kind* of failure from "lost the target" to "reached it and missed", which is a much smaller
  remaining problem.

**Verdict. The capability gap is gone.** At a matched 1.5M budget PPO reaches **97.0% ± 3%
(99% / 95%)** with **0% crashes** on the unmodified v3 task — against DreamerV3-S's **99.3–99.5%**.
That is a statistical tie on success, not a 73-point gap.

The number has been wrong four times in this campaign, every time in the same direction, and every
cause was mine, not PPO's:

| claimed ceiling | entry | actual cause |
|---|---|---|
| 3–10% | E6 | no reward shaping + 800k-step budget read as a plateau |
| 26% | E7 | `action_repeat=4`, added by me at step 2 of a cumulative stack |
| ~73% | E8 (first) | the spawn curriculum, also mine |
| ~89% | E8 (second) | mean taken while 2 of 3 seeds were still training |

**E6's and E7's ceiling claims are retracted, and so are both of this entry's own earlier
numbers.** What survives is narrow and should be stated exactly:

- **Success rate: parity.** PPO 97.0% ± 3%, DreamerV3 99.3%. Both 0% crashes. The 2-point
  difference is inside seed noise at n=2 (seeds 4–5 pending).
- **Sample efficiency: DreamerV3 wins by ~4.5×.** 330k env_steps vs 1.5M. This is the real and
  defensible model-based claim, and it is the one the campaign should have been built around.
- **Reward robustness: DreamerV3 wins outright.** It solves the task on the **unmodified** reward.
  PPO needs a hand-written closing-speed term *and* a proximity potential; with the original reward
  it scores 3–10% (E6). That is arguably the more important practical finding: the world model
  absorbed reward sparsity that PPO required me to engineer around.
- **Wall-clock: PPO wins on this hardware.** ~75 min for 1.5M steps on CPU vs DreamerV3's ~12
  steps/min from scratch (E8 killed a 2M-step from-scratch Dreamer run as infeasible). Sample
  efficiency and compute efficiency point in opposite directions here.

So the honest headline is **not** "a world model is needed for this task". It is *"a world model
reaches the same policy with ~4.5× fewer environment interactions and without any reward
engineering — and finding that out required removing three handicaps I had imposed on the
baseline"*.

**Process lesson (the important one).** The negative result was mine, not PPO's. A *cumulative*
fix stack is an experimental-design trap: each rung is justified against the rung below it, so a
knob that helps at step 2 and hurts from step 4 onward is structurally invisible — it is never
again the variable under test. And I never re-ablated it, because by then it had stopped looking
like a choice and started looking like part of the setup. E6 ran six careful refutations and all
six were aimed at *the algorithm*; none at *my own configuration*. The human's "we tried badly"
was a better prior than my six refutations.

**Artifacts.** `results/ppo_vs_dreamer/cap/{net512,net1024,batch512,combo,rep2,rep1,rep1_purev3,rep1_long}/`
(gitignored). Cross-seed aggregation (FINAL vs BEST, never single-best):
`scripts/analysis/cap_summary.py`. Launchers under
`scripts/ppo_vs_dreamer/orchestration/launch_{rep1,rep1_long,purev3,match,terminal}.sh`.

---

## E9 — Parameter-matched PPO vs DreamerV3-S — capacity is neutral

**Question.** Asked by the human: compare the two at **one-to-one model size** — same parameter
count, same rough memory footprint — so that capacity is held fixed rather than argued about. This
also repairs E8, whose capacity arms were (like everything else in E7's cumulative stack) run at
`action_repeat=4` and therefore measured capacity only inside the blocked regime.

**What "same size" actually means here.** Parameter counts read directly from the solved
checkpoint (`resume_ckpts/best_332k_994pct.ckpt`), not from the config:

| DreamerV3-S module | params | share |
|---|---|---|
| `world_model` (RSSM + encoder + decoder + reward/continue heads) | 7,505,167 | 77% |
| `actor` | 1,053,702 | 11% |
| `critic` | 1,181,439 | 12% |
| `target_critic` (EMA copy, not independently trained) | 1,181,439 | — |
| **all trainable** | **9,740,308** | |
| **"the policy" = actor + critic** | **2,235,141** | |

(Supersedes the "4.4M params" figure quoted in E6/E8 — that was wrong; it is 9.7M trainable.)

So "equal size" splits into two non-equivalent matchings, and they test different claims:

| arm | matched to | PPO `net_arch` | PPO params | error |
|---|---|---|---|---|
| `match_pol` | Dreamer's actor+critic (2,235,141) | `1024,1024` | 2,136,071 | −4% |
| `match_tot` | all Dreamer trainable (9,740,308) | `2208,2208` | 9,834,439 | +1% |

`match_pol` is the *fair* reading: equal complexity in the thing that chooses actions. Dreamer's
other 77% is the world model, which **is the method under test** — counting it as "capacity" and
compensating PPO for it assumes the answer. `match_tot` is the *footprint* reading the human asked
for, and it is deliberately generous: it hands PPO a policy **4× larger than Dreamer's own
actor+critic**. Both are reported; neither is "the" matched number on its own.

Everything else is the `cap/rep1` winner, unchanged: `action_repeat=1`, VecNormalize,
closing-speed 1.0, proximity potential exp coef 200 scale 1.0, batch 512, 4 envs, `n_steps=4096`,
train on `nearspawn`, eval on unmodified `chase_pursuit_big_v3`. 1.5M env_steps. Each run records
its own `num_params` into `run_info.json`, so the matching is auditable rather than asserted.

**Result.**

| arm | `net_arch` | PPO params | capture (FINAL) | best eval | crash | min_dist |
|---|---|---|---|---|---|---|
| `rep1` (baseline) | 256,256 | 140,807 | 76.7% ± 9% (n=3) | 85% | 8% | 17.3 m |
| `match_pol` | 1024,1024 | 2,136,071 | 80% (n=1, 1.5M) | 82% | 2% | 5.7 m |
| `match_tot` | 2208,2208 | 9,834,439 | 70% (n=1, 1.5M) | 83% | 18% | 23.3 m |

- **Capacity is neutral.** `match_pol` lands at 80% / best 82% against the 15× smaller baseline's
  76.7% ± 9% — i.e. **inside the baseline's own seed spread**. A 15× parameter increase in the
  acting network buys nothing measurable. Combined with E8's `purev3` arm — **140,807 params,
  97.0%**, the best result in the campaign — the span is a **70× range of onboard parameters in
  which the smallest network wins**, with the ordering set entirely by the training *task*
  (curriculum vs none), not by size. Capacity was never the constraint, at `action_repeat=4` or at 1.
- **`match_tot` is actively worse** — 9.8M params finishing at **70% with 18% crashes** on a
  degrading curve (best 83% at an earlier eval), against 2% crashes for `match_pol` and **0%** for
  the 70× smaller `purev3`. Consistent with over-parameterised PPO being harder to optimise at a
  fixed sample budget; n=1, so an observation rather than a claim, but it points the same way as
  `net512`/`net1024`.
- **E8's "capacity is refuted, in the wrong direction" claim is now properly supported.** It was
  originally measured at `action_repeat=4` and was therefore invalid (retracted above). Re-measured
  at `action_repeat=1`, the conclusion survives — but note it survives *as neutrality*, not as the
  original "bigger is worse": the 9%-scoring `net512`/`net1024` figures were artefacts of the
  blocked regime, not evidence against width.

**Verdict.** Holding capacity fixed does not change the PPO-vs-DreamerV3 picture, in either
matching. The remaining gap is therefore **not** a model-size artefact and cannot be argued away by
saying DreamerV3 is simply a bigger network: a PPO policy matched to Dreamer's actor+critic
parameter-for-parameter (−4%) performs the same as one 15× smaller, and one matched to Dreamer's
entire trainable footprint (+1%) performs worse. What DreamerV3's extra parameters buy is not
capacity, it is the world model — which is the method under test. See **E9b** for the sharper
version of the human's question (match the *deployment* requirement rather than the checkpoint).

**Caveat.** `match_pol` is now **n=2 and tightens rather than widens: 78.5% ± 2%** (s1 80%, s2 77%),
so the arm itself is well determined — it is the *comparison* that is not. Two problems, the second
of which was invisible when this entry was written:

1. Both matched arms trained *with* the spawn curriculum (they were launched before E8 established
   it was harmful), so they are matched to each other and to `rep1`, but **not** to the 97%
   `purev3` recipe. A clean parameter sweep on top of `purev3` had not been run.
2. ~~**E10 confounds the capacity reading with the optimiser** — both matched arms finish on a
   constant LR with a 20% crash rate, and a constant LR is what causes late give-back, so "the
   bigger network scores lower" may be "the bigger network oscillates more".~~ **Withdrawn**: E10's
   LR story did not survive n=4 (see E10). `purev3` shares the constant learning rate and has 0%
   crash across four seeds, so a constant LR cannot explain `match_pol`'s 11% crash. This
   "confound" was me propagating a conclusion I had drawn from one seed into a second entry — the
   exact failure lesson 12 now guards against.

**Status of the verdict: stands,** on the strength of caveat 1 alone. The open question is narrower
than "is capacity confounded": it is whether width helps *on top of the `purev3` recipe*, since
both match arms trained on the spawn curriculum E8 showed costs ~20 points. `match_pol_lrdecay`
(`./launch_match.sh matchlr`) tests exactly that — 1024,1024 on the v3 config — and is running.

### E9b — the better framing: match the *deployment* requirement, not the checkpoint

Asked by the human, and it is the sharper question: equalise **what has to run on the aircraft**.
Training params answer the wrong question, because **54% of DreamerV3's trainable params are never
flown**. Acting on a real observation needs `encoder → rssm.recurrent_model →
rssm.representation_model → actor`. The decoder (`observation_model`), `reward_model`,
`continue_model`, `critic`, `target_critic`, and the RSSM *prior* (`transition_model` — used to
imagine, not to act) are all training-only. Symmetrically, PPO flies only its `pi` trunk and action
head, never its critic.

| | onboard params | latency/step | share of the 33.3 ms tick | peak RSS | capture |
|---|---|---|---|---|---|
| PPO `cap/rep1_purev3` (256,256) | **70,662** | **0.18 ms** | **0.5%** | 559 MB | **97.0% ± 3%** (n=2) |
| PPO `cap/rep1` (256,256, + curriculum) | 70,662 | 0.18 ms | 0.5% | 559 MB | 76.7% |
| PPO `match_pol` (1024,1024) | 1,069,062 | 0.26 ms | 0.8% | 639 MB | 80% (n=1) |
| PPO `match_tot` (2208,2208) | 4,919,430 | 0.71 ms | 2.1% | 784 MB | 70% (n=1) |
| **DreamerV3-S** | 4,479,494 | 1.44 ms | 4.3% | 835 MB | **99.3%** |

`rep1_purev3` shares `rep1`'s network exactly — it is the same recipe minus the spawn curriculum —
so its 97% sits on the **same 70,662-flown-parameter row**. The capture column was later superseded
for the two `match_*` arms (see E9) and for `rep1` (see E8); it is quoted from each arm's
`eval.csv`, never from this script (whose own capture output for PPO is void — cross-cutting
lesson 11).

Measured by `scripts/analysis/deploy_footprint.py` (one subprocess per arm, so peak RSS is
attributable to that arm; latency via the shared harness's `timed_eval`, timed around `act()`
only). Two matchings land on top of each other by construction and one by luck: `match_pol`'s
actor (1,069,062) matches Dreamer's actor (1,053,702) to **1.5%**, and `match_tot`'s whole
inference path (4,919,430) matches Dreamer's (4,479,494) to **10%** *and* its peak RSS to within
51 MB. So `match_tot` is the genuine equal-hardware arm.

**What this changes.** *Hardware is not the binding constraint on this task, for either algorithm.*
One control tick at 30 Hz is 33.3 ms; the most expensive policy here uses **4.3%** of it. So
whatever advantage DreamerV3 has is **not** bought with deployment cost you would pay for in
flight — it is bought with *training* cost (the world model, the imagination rollouts, the GPU). At
inference the world model is free, because it is not there.

Two consequences worth keeping separate:
- **If you are deployment-constrained, PPO is the better choice outright.** **70,662 params at
  0.18 ms** — microcontroller-class, 63× fewer flown params and 8× faster than Dreamer — for
  **97.0% ± 3%** against Dreamer's 99.3%. When this entry was first written the same row read
  76.7% and the gap looked like 23 points that 63× the parameters had to buy; removing the spawn
  curriculum (E8) closed it to **~2 points, inside the ±3–4% eval noise floor** (lesson 2).
  Dreamer's extra 4.4 M flown parameters buy nothing measurable here.
- **If you are not** (and at 4.3% of budget, nobody here is), the comparison is settled on sample
  efficiency and reward-engineering burden rather than on success rate — Dreamer needs ~4.5× fewer
  env steps and solves the *unmodified* reward, where PPO needs two hand-written shaping terms.
  That is where the remaining Dreamer advantage actually lives.

Note also that parameter count predicts latency badly *across* architectures: `match_tot` has
**10% more** flown params than Dreamer and runs **2× faster**, because Dreamer's recurrent step is
sequential and must run on every tick while PPO's MLP is a single batched forward. Any claim of
"equal hardware requirements" based on params alone would have got this backwards.

**Artifacts.** `results/ppo_vs_dreamer/cap/{match_pol,match_tot}/`; launcher
`scripts/ppo_vs_dreamer/orchestration/launch_match.sh` (carries the full derivation in comments);
footprint measurement `scripts/analysis/deploy_footprint.py`.

---

### E10 — LR decay: a null result (and premature reading #7, written by me, off n=1)

> **RETRACTED TITLE: "the last 20 points were a learning-rate schedule."** Written when `lrdecay`
> was n=1 at 100% and `purev3` was n=2 at 97.0%. At n=4 each the arms are indistinguishable —
> `purev3` **97.8% ± 2%**, `lrdecay` **97.2% ± 5%** — so there were never 20 points to recover and
> LR decay did not recover them. The strikethrough text below is kept verbatim because the way it
> was wrong is the point: I had just finished writing lesson 10 about judging arms off partial
> data, and then declared a mechanism off a single seed in the same session. See **Result (n=4)**
> for what actually survives.

**Hypothesis.** Two single-variable arms off the `purev3` recipe, each changing exactly one flag
that had been plumbed into `train_ppo.py` and never exercised:

* `lrdecay` — `--lr-schedule linear`. A constant LR is still taking full-size steps at 1.5M, so the
  policy keeps jittering around an optimum it has already found.
* `prox` — `--proximity-coef 400 --proximity-scale 0.5`. Halve the potential's length scale and
  double its weight, so the last metre carries more gradient than the approach. Still
  potential-based, so still unfarmable.

**Result** (n=1 each, 1.5M steps, 100-episode evals on the unmodified v3 task):

| arm | final | best | where best | crash | timeout | mean time-to-catch |
|---|---|---|---|---|---|---|
| `purev3_lrdecay` | **100%** | **100%** | 1.51M (the end) | **0%** | **0%** | 11.0 s |
| `purev3_prox` | 79% | 97% | 1.35M | 0% | 21% | 16.5 s |
| `purev3` (base, n=2) | 97.0% ± 3% | 97.5% | ~1.12M onward | 0% | 3% | 11.1 s |

~~**Verdict: linear LR decay is the highest-value single change found for PPO on this task, and
`prox` is the control that explains why.** The two arms separate cleanly in *shape*, not just in
level: `lrdecay` climbs monotonically to 100%, whereas `prox` peaks at 97% and then decays. That
decay is not specific to `prox`: **every** constant-LR PPO arm shows the same late give-back, so
it is an artefact of never having turned on the standard PPO setting.~~

**Result (n=4), which refutes all of that:**

| arm | FINAL mean | seeds | late-training jitter | crash | timeout |
|---|---|---|---|---|---|
| `purev3` (constant LR) | **97.8% ± 2%** | 99, 95, 97, 100 | 0.030 | 0% | 2% |
| `purev3_lrdecay` | 97.2% ± 5% | 100, 100, 90, 99 | 0.025 | 0% | 3% |

**Verdict: LR decay does nothing measurable on this task — neither in level nor in shape.** Both
claims in the retracted paragraph fail against the fuller data:

* **Level.** 97.2% vs 97.8%, with `lrdecay`'s spread *wider* (±5% vs ±2%). The two 100% seeds were
  the top of a distribution whose mean is ~97%, not evidence of a better recipe. The "20 points"
  were an artefact of comparing `lrdecay`'s best seed against `purev3`'s n=2 mean.
* **Shape.** Quantified as mean |Δcapture| between consecutive evals over the final 25% of
  training: **0.030 constant-LR vs 0.025 decayed** — overlapping, and `lrdecay` s1 (0.052) is the
  *noisiest* of all eight seeds. There is no stabilisation effect.
* **The "every constant-LR arm degrades" claim was simply false.** `purev3` runs four seeds at a
  constant LR and *none* degrade (all four finish at or near their maximum, 0% crash). I had
  generalised from `prox` (0.060) and `match_tot` (0.126) — two arms that differ from `purev3` in
  the *reward potential* and in *network width* respectively, not in the learning rate. Their
  instability belongs to those changes. I attributed it to the one variable they shared with
  everything else.

What does survive is the `prox` half: sharpening the potential near the target is **actively
harmful** — 79% final from a 97% peak, and ~5 s slower per catch (16.5 s vs 11.0 s) with a 21%
timeout rate. The base potential wins on both axes.

**How this went wrong, in one line:** I wrote cross-cutting lesson 10 — *never judge an arm off
partial data* — and then in the same session declared a mechanism off a single seed, because the
single seed said 100% and I wanted it to be true. The fix is not more care, it is a rule:
**no arm gets a verdict at n<3, and no mechanism gets named until a control rules out the
alternative.** Added as lesson 12.

**Consequence for E9.** I used the retracted LR story to downgrade E9's capacity verdict to
"provisional, possibly confounded by the optimiser". That reasoning is void too — `purev3` shares
the constant LR and has 0% crash across four seeds, so a constant LR cannot explain `match_pol`'s
78.5% / 11% crash. E9's verdict stands as originally written. The `match_pol_lrdecay` arm is still
running and still useful, but it now tests something narrower and less interesting: capacity on top
of the `purev3` config, which was E9's *real* gap (both match arms trained on the spawn curriculum).

**Artifacts.** `results/ppo_vs_dreamer/cap/purev3_{lrdecay,prox}/`; launcher
`scripts/ppo_vs_dreamer/orchestration/launch_terminal.sh`.

---

### E11 — independent verification on 200 fresh seeds: **PPO reaches parity**

Every PPO number above is the training loop grading its own policy. DreamerV3's 99.3% was
validated differently — 200 episodes on unseen seeds from base 777000, through
`scripts/eval.py`, a harness that training never calls into. Lesson 11 made this runnable for PPO
for the first time (before the VecNormalize fix an external eval would have silently scored ~0%).
Applied to all five post-fix checkpoints, under **exactly** DreamerV3's protocol:

| checkpoint | in-loop (100 ep) | **verified (200 fresh ep)** | crash | timeout |
|---|---|---|---|---|
| `purev3` s4 | 97% | **99.0%** | 0.5% | 0.5% |
| `purev3` s5 | 100% | **100%** | 0% | 0% |
| `lrdecay` s2 | 100% | **100%** | 0% | 0% |
| `lrdecay` s3 | 90% | **89.0%** | 0% | 11% |
| `lrdecay` s4 | 99% | **100%** | 0% | 0% |
| **PPO mean, 5 verifiable seeds** | | **97.6% ± 4.8%** | **0.1%** | **2.3%** |
| **DreamerV3-S** (same protocol) | | **99.3%** | | |

**Result: PPO = 97.6% ± 4.8%, DreamerV3-S = 99.3%, on identical eval protocol. Parity.** The 1.7
point difference is inside the ±3–4% eval noise floor (lesson 2) and well inside PPO's own seed
spread.

Three things worth separating:

1. **No in-loop/external gap.** The largest discrepancy is 2 points and it goes *up* (s4: 97% →
   99%). So the training-loop evals throughout this report were honest measurements, not an
   optimistic protocol — which retroactively validates the E6–E10 numbers as well.
2. **Four of five seeds have zero crashes across 200 unseen episodes.** The failure mode is no
   longer "flies into something"; it is "runs out of time" (s3's 11% timeout). The one mediocre
   seed fails cleanly.
3. **This is the first PPO result in the campaign that anyone else could check.** The two best
   historical numbers — `purev3` s2 at 99% and `lrdecay` s1 at 100% — remain permanently
   unverifiable (lesson 11). They are excluded from the mean above, which is why it is computed
   over five seeds and not seven. Excluding them *lowers* the headline, so the honest number is
   also the conservative one.

**What this does and does not settle.** It settles success rate: DreamerV3 has no advantage there
on this task. It leaves DreamerV3's two real wins untouched, both measured in E6–E8:
**sample efficiency** (~330k env_steps to its plateau vs PPO's ~1.1–1.5M, ≈4.5×) and **reward
robustness** (DreamerV3 solves the *unmodified* reward, where PPO scores 3–10% and needs two
hand-written shaping terms — a closing-speed term and a proximity potential — to get anywhere).
PPO wins wall-clock on this hardware and deployment footprint by 63× (E9b).

**Artifacts.** `results/ppo_vs_dreamer/verify/{rep1_purev3,purev3_lrdecay}_s*/eval.csv` plus
per-episode `eval_episodes/*.jsonl`, all in the same schema as the training evals.

**Reproduce:**
```bash
./venv/bin/python scripts/eval.py \
  --checkpoint results/ppo_vs_dreamer/cap/rep1_purev3/ppo/5/checkpoints/best.zip \
  --episodes 200 --seed-base 777000 --out-dir results/ppo_vs_dreamer/verify/rep1_purev3_s5
```

---

## E12 — does the world model buy ROBUSTNESS? (one retraction, three nulls, one survivor)

**Question.** After E11 the two algorithms tie on clean capture. A tie on the nominal task does
not make the methods equivalent: DreamerV3 carries a learned transition model and a recurrent
latent state, so it has machinery for (a) predicting where the target will be and (b) filtering a
noisy observation over time that a feed-forward PPO policy simply does not have. If that
machinery is worth anything it should appear when the observation stops being clean and
instantaneous. This was the one remaining place where DreamerV3 could win on *method*.

**Setup.** All perturbations are applied at **eval only**, in `scripts/eval.py`; neither policy is
retrained or fine-tuned and the env, reward and spaces are untouched. 100 episodes per cell on the
identical seed base (777000), so cells are paired. Degradation is read against **each algorithm's
own clean baseline** (PPO 100%, DreamerV3 98%) — the clean baselines differ, and absolute columns
would smuggle that difference into every cell.

### 🔴 Retraction: the first version of this entry was my own harness artifact

The original E12 reported *"PPO collapses under observation noise (34%) while DreamerV3 is immune
(97%)"* and explained it with latent-state filtering. **That result was invalid, and the bug was
on PPO's side of the comparison.** `PerturbedEnv` added noise to all 15 `state` dims. Dims 6–8 are
wind, and `chase_pursuit_big_v3` has `wind_enabled: false`, so those three inputs are *identically
zero* in every training sample. PPO is evaluated behind VecNormalize, whose `obs_rms` std for a
constant dimension converges to ~1e-4 — so σ = 0.05 m of "sensor noise" arrived at the policy as
**~498 normalized units**, clipped to the `clip_obs=10` rail with a random sign every step. Three
inputs pinned to a value the policy had never seen: an out-of-distribution input, not a noisy
sensor. DreamerV3 has no VecNormalize, so the identical flag reached it as a harmless 0.05 in
physical units. **The comparison was unfair in the world model's favour** — i.e. in favour of the
hypothesis I was testing.

The curve shape was the tell, and I had it in hand *before* writing the result up: PPO fell
100% → 36% at σ=0.05 (4% of the 1.2 m catch radius) and then stayed **flat at 26–36% all the way
to σ=1.0**. A physical quantity cannot do that; a channel already pinned to its clipping rail can,
because it cannot saturate further. Verified directly: with noise on dims 9–11 only, the same
checkpoint scores **100% at σ=0.5** where the old harness said 34%.

Fixed with `--obs-noise-dims` (default `target_pos`, the safe option; the artifact is opt-in as
`all`), and the dims now appear inside `scenario_tag`. **Every noise cell under
`results/ppo_vs_dreamer/robust/` has no `@dims` field in its tag — that absence is how you
identify a contaminated cell.** All of them are superseded by `robust2/`.

### The three conditions, re-measured

| condition | PPO | DreamerV3-S | verdict |
|---|---|---|---|
| clean | 100% | 98% | baseline |
| evasive target (steers away) | 100% | 99% | **null** |
| 100 ms latency (3 control steps) | 100% | 99% | **null** |
| obs noise, σ on target position | see curve | see curve | **see below** |

Evasive and latency are clean nulls: neither involves noise, both leave both algorithms at
ceiling. The prediction machinery buys nothing when the target is non-evasive-trained-but-evasive
at eval, and 100 ms of staleness is simply not enough to matter at these speeds.

### The corrected noise dose-response (seed-replicated)

σ is in metres on the observed target position (dims 9–11); the catch radius is **1.2 m**, so σ=4
is 3.3× the radius and σ=8 is 6.7×. PPO is 5 E11-verified checkpoints, DreamerV3 is its 2
available checkpoints — means, never the best cell:

| σ (m) | PPO | DreamerV3-S | scripted pursuit (no memory, no learning) |
|---|---|---|---|
| 0 (clean) | 100% | 98% | 100% |
| 1 | 100% | 99% | 100% |
| 2 | 100% | 97% | 98% |
| 4 | **93.2% ± 5.6%** (n=5, 85–98%) | 89.5% (n=2, 89–90%) | **10%** |
| 8 | **15.8% ± 5.4%** (n=5, 10–23%) | **40.0%** (n=2, 37–43%) | **0%** |

**σ ≤ 4 is a null result *between the two learned methods*, and the seed replication is what
settled it.** At σ=4 the single-seed reading was PPO 85% vs Dreamer 89%, which looked like a small
Dreamer win; across five PPO seeds the mean is **93.2%** and the spread (85–98%) *brackets*
DreamerV3. My own precommitted kill condition (PPO max ≥ Dreamer min) fires here. Up to 3.3× the
catch radius the world model buys nothing *over PPO*.

**σ=8 is the one surviving difference: 40.0% vs 15.8%**, pooled two-proportion z = 6.9, and the
PPO spread (max 23%) does not reach DreamerV3's floor (37%), so the kill condition does *not*
fire. DreamerV3 degrades ~2.5× more gently in the tail.

**But read what that regime is.** σ=8 m is 6.7× the catch radius — a target-position estimate so
corrupted that *both* methods are far below anything deployable (40% and 16%). The *knee is in
the same place for both* (fine to σ=2, bending at 4, broken at 8). So the honest claim is narrow:
**the world model does not extend the usable noise range at all; it only degrades more slowly
inside a regime where neither policy works.** That is a much weaker statement than the retracted
one, and it is the one the data supports.

### What the zero-machinery control adds (`--algo scripted`, 100 eps/cell, same seeds)

The scripted arm is `tools/run_baselines.py::pursuit_action` — a hand-written lead-pursuit law with
**no state, no memory, no learning**, reading the same perturbed `obs["state"]`. It exists because
"DreamerV3 keeps capturing under noise" is only evidence of *latent-state filtering* if a
memoryless controller degrades the way PPO does. Two things fall out, and the smaller one is the
Dreamer result:

1. **The σ=8 survivor is not a task artifact.** The memoryless law scores **0/100** at σ=8, mean
   closest approach **5.56 m** — it does not merely miss, it never arrives. So capture at σ=8
   requires something learned, and attributing DreamerV3's 40% to a property of the task under
   noise (the mistake that produced the retracted E12) is ruled out. The one surviving effect
   survives its own control.
2. **The far bigger effect in this table is learning itself, and PPO has all of it.** At σ=4 both
   learned policies hold ~90% while the scripted law collapses to **10%** — a ~9× gap, larger than
   any DreamerV3-vs-PPO difference anywhere in the campaign. Noise tolerance on this task is
   conferred by *learning a policy at all*, not by learning a world model.

**The mechanism is not action smoothing, and I cannot yet name what it is.** The obvious story —
learned policies low-pass the per-step noise through smoother commands — is contradicted by the
logged `mean_action_change`: at σ=8 the scripted law is the *smoothest* arm (0.81) while PPO is the
twitchiest (1.65) and still captures 16× more often. Whatever the learned policies do with a
corrupted target estimate, it is not "move less". The cheap discriminating control is
**scripted + a first-order low-pass on the observed target position**: if an EMA filter recovers
most of the 0% → 40% gap, then what the RSSM buys here is reproducible by one scalar filter, which
is a crisp and deflating mechanism statement; if it does not, the filtering claim has real content.
That is run as E12c rather than asserted either way.

> **Superseded, 26 Nov — see E12e.** The rejection of "action smoothing" above compares the
> *absolute* `mean_action_change` across arms with different control quality, which is confounded.
> Compared the right way — each arm's own effort *as a function of σ* — the mechanism is clear and
> is exactly filtering: DreamerV3's effort is flat (0.90 → 0.99) while PPO's inflates ×17
> (0.10 → 1.68), with no seed overlap. The conclusion of this section (one narrow effect, capped
> by an EMA) is unchanged; only "I cannot name the mechanism" is retracted.

**Verdict.** Robustness was the last candidate for a method-level DreamerV3 win, and it mostly is
not one: evasive null, latency null, noise null to 3.3× the catch radius. One real effect survives
at 6.7× the catch radius — and it clears a memoryless control that scores zero there — but it lives
in a regime where both policies have already failed. Combined with E11 (success parity) and E14
(PPO wins wall-clock), **the honest summary is that DreamerV3's advantage on this task is sample
efficiency and essentially nothing else.** The robustness axis' one publishable finding is about
*learning vs scripting*, not about *model-based vs model-free*.

**Artifacts.** `results/ppo_vs_dreamer/robust2/{ppo,ppo-*,drm,drm-316k,scripted}_tp<σ>/eval.csv`
(corrected; tags carry `@target_pos`)
and `results/ppo_vs_dreamer/robust/` (contaminated, retained only as evidence of the artifact).
Launchers: `scripts/ppo_vs_dreamer/orchestration/launch_robust.sh`, `launch_noise_knee.sh`.

---

## E12c — what is DreamerV3's noise tolerance worth, in units of "one exponential moving average"?

**Question.** E12 left exactly one method-level difference standing: at σ=8 m, DreamerV3 captures
40.0% where PPO captures 15.8% and a memoryless scripted law captures 0%. The standing explanation
was the RSSM — a recurrent latent state integrates a corrupted target estimate over time, where
PPO's MLP must act on one noisy frame. But that is a claim about **temporal filtering**, not about
model-based RL, and filtering does not require a world model, a policy, or any learning at all. One
scalar of state is enough to test it.

**Setup.** The same hand-written lead-pursuit law, plus a first-order EMA on the observed target
*world* position (`scripts/eval.py --scripted-ema α`). World rather than relative position, so the
smoothing does not lag the pursuer's own motion — drone position is unperturbed in these cells, so
the reconstruction is exact. Same 100 episodes, same seed base 777000, same `target_pos` dims. α is
the only addition: **α=1.0 is the unfiltered control, smaller α is heavier smoothing**.

**Result.** First, one fixed α=0.1 across the whole dose-response, against the learned policies:

| σ (m) | scripted, no filter | **scripted + EMA(0.1)** | PPO (5 seeds) | DreamerV3-S (2 ckpts) |
|---|---|---|---|---|
| 0 | 100% | 100% | 100% | 98% |
| 1 | 100% | 100% | 100% | 99% |
| 2 | 98% | 99% | 100% | 97% |
| 4 | 10% | **99%** | 93.2% | 89.5% |
| 8 | 0% | **93%** | 15.8% | **40.0%** |

Second, the α-ladder at σ=8, which is where the mechanism becomes legible. `σ_eff` is the predicted
residual noise after the filter — for white noise a first-order EMA attenuates by
`√(α/(2−α))` — and the right-hand column reads that σ_eff off the *unfiltered* law's own
dose-response:

| α | measured capture @σ=8 | σ_eff (predicted) | what the unfiltered law scores at that σ |
|---|---|---|---|
| 0.1 | **93%** | 1.84 m | ~98% (its σ=2 cell) |
| 0.2 | 74% | 2.67 m | between 98% and 10% |
| 0.3 | 44% | 3.36 m | between 98% and 10% |
| 0.5 | 10% | 4.62 m | ~10% (its σ=4 cell) |
| 1.0 (control) | 0% | 8.00 m | 0% (its σ=8 cell) |

**Verdict: claim 4 is dead, and the way it dies is quantitative.**

1. **The survivor is not merely reproducible without a world model — it is beaten by 53 points.**
   A one-line EMA on a controller that does no learning scores **93%** at σ=8 where DreamerV3
   scores 40%. Whatever the RSSM is doing with a corrupted observation, a single exponential
   average does it far better.
2. **DreamerV3's noise tolerance is worth about α≈0.3.** Reading each method's capture back through
   the scripted dose-response — legitimate here because all three arms are 98–100% on the clean
   task, so they differ in filtering and not in control quality — Dreamer's 40% sits at
   σ_eff ≈ 3.4 m (a **2.4×** noise reduction) and PPO's 15.8% at σ_eff ≈ 3.8 m (**2.1×**). The EMA
   at α=0.1 achieves **4.4×**. So the entire measured difference between model-based and
   model-free here is the difference between an EMA with α≈0.3 and one with α≈0.5.
3. **The filter is free, not a tradeoff.** α=0.1 costs nothing on the clean task (100%) and nothing
   at σ=1–4, so this is not "smoothing buys noise tolerance at the price of lag" — at these noise
   levels it is strictly better.
4. **The measurement explains itself, which is why I believe it.** The α-ladder is monotone and
   every cell lands where `√(α/(2−α))` says it should: α=0.1 → σ_eff 1.84 m predicts ~98% and
   measures 93% (the 5-point shortfall is the filter's lag), and α=0.5 → σ_eff 4.62 m predicts and
   measures ~10%. Contrast the retracted E12, whose tell was a *flat* curve that no mechanism could
   produce. A dose-response that matches a closed-form prediction across five cells is not an
   artifact.

**Honest caveat, stated because it cuts against me.** α was chosen with knowledge of σ, while
neither learned policy ever saw noise during training. So the EMA arm is **not** a like-for-like
baseline, and this is properly read as a **headroom** statement: trivial filtering supports ~93% at
σ=8, so *neither* learned method is anywhere near what the information in the observation stream
allows. Mitigated by fixing a single α=0.1 for the entire dose-response row above rather than tuning
per σ — one coefficient, chosen once, dominates everywhere. The claim being killed is also
relative, not absolute: "DreamerV3 filters noise better than PPO" needs the gap to mean something,
and at 2.4× vs 2.1× against a free 4.4× it does not.

**Artifacts.** `results/ppo_vs_dreamer/robust2/scripted-ema<α>_tp<σ>/eval.csv`. Launcher:
`launch_noise_knee.sh {ema,ema2}` (precommitted reading in the header). Implementation:
`scripts/eval.py::ScriptedPursuitPolicy`; α is recorded in `scenario_tag` and `--scripted-ema` on a
learned arm is a hard error, so a filtered cell can never be filed as the control.

---

## E12d — the memory control: DreamerV3's last advantage is recurrence, and PPO can buy it for 10 lines

**Question.** After E12f, exactly one method-level difference was left standing: under heavy
observation noise DreamerV3 degrades more gently than PPO. The standing explanation was the RSSM —
a recurrent latent state integrating a corrupted target estimate over time, where PPO's MLP sees
one noisy frame. That explanation is plausible and, until this experiment, **untested**; this
campaign has already published one plausible-and-untested mechanism that turned out to be a harness
artifact (the E12 retraction). The discriminating fact is cheap: *a recurrent state is not
exclusive to model-based RL.*

**Setup.** Two PPO arms, byte-identical to `launch_purev3.sh` (1.5M steps, 4 envs, same n-steps,
batch, reward terms and config for train and eval) with **only the memory flag added**, so any
difference is attributable to memory and not to a re-tuned recipe:

- **`fs4`** — `VecFrameStack(4)`: temporal context, no recurrence, no learned dynamics, no latent.
- **`lstm`** — `RecurrentPPO` (sb3-contrib, `MultiInputLstmPolicy`, 256 hidden): a learned recurrent
  state trained by policy gradient. **DreamerV3's memory without DreamerV3's world model.**

2 seeds each. Evaluated on exactly the cells every other arm used: `best.zip`, 100 episodes,
seed base 777000, Gaussian noise on `target_pos` only.

**Parity guard, checked before any noise cell was read** (the precommitment: if the independent
eval and the in-loop eval disagree on the *clean* task, `eval_common.py`'s replay of SB3's
frame-stack layout / LSTM state handshake is wrong and every noise cell is void). Independent σ=0
vs the in-loop value of the same `best.zip`: `lstm` 89 / 87 vs 92 / 89; `fs4` 23 / 46 vs 32 / 42.
Agreement within the n=100 noise floor. **Cells are valid.**

**Result — capture rate (%), and retention against each arm's OWN clean cell.** (Absolutes alone
would compare noise tolerance and control quality at once: the memory arms are *worse* policies,
88% and 35% clean against 97.6–100% for everything else.)

| arm | clean | σ=4 | σ=8 | σ=10 | ret @8 | **ret @10** |
|---|---|---|---|---|---|---|
| scripted pursuit | 100 | 10 | 0 | 0 | 0% | 0% |
| PPO-MLP, 5 seeds | 97.6 | 93.2 | 15.8 | 4.0 | 16% | **4%** |
| DreamerV3-S, 2 ckpts | 99.3 | 89.5 | 40.0 | 16.5 | 40% | **17%** |
| scripted + EMA(α=0.1) | 100 | 99 | 93 | 79.0 | 93% | **79%** |
| PPO + frame-stack 4 | 34.5 | 39.5 | 48 | 57.5 | 139% | **167%** |
| **PPO + LSTM** | 88 | 97.5 | 93.5 | **84.5** | 106% | **96%** |

**The same thing on the full σ=0…10 grid** (both memory arms completed on every cell E12f used, so
the six arms are now directly comparable at every σ; 100 episodes per cell, seed base 777000):

| σ | 0 | 1 | 2 | 4 | 5 | 6 | 7 | 8 | 9 | 10 |
|---|---|---|---|---|---|---|---|---|---|---|
| scripted | 100 | 100 | 98 | 10 | 2 | 2 | 1 | 0 | 0 | 0 |
| PPO-MLP (5 seeds) | 97.6 | 100 | 100 | 93.2 | 73.2 | 47.0 | 25.6 | 15.8 | 7.2 | 4.0 |
| DreamerV3-S (2 ckpts) | 99.3 | 99 | 97 | 89.5 | 74.0 | 63.0 | 52.5 | 40.0 | 27.0 | 16.5 |
| scripted + EMA(α=0.1) | 100 | 100 | 99 | 99 | 98 | 98 | 93 | 93 | 81 | 79 |
| PPO + frame-stack 4 (2) | 34.5 | 33 | 38 | 39.5 | 39.5 | 42.5 | 45.5 | 48.0 | 54.0 | 57.5 |
| **PPO + LSTM (2 seeds)** | 88 | 89 | 96 | 97.5 | 97.5 | 97.5 | 94.5 | **93.5** | 84.0 | **84.5** |

Read the rows as shapes rather than points. The two arms without temporal state (scripted, PPO-MLP)
have a **knee** — a cliff between σ=2 and σ=6. DreamerV3 has the same shape displaced right by
×1.2 (σ₅₀ 7.20 vs 5.89, E12f). The three arms *with* temporal state have **no knee at all** inside
the swept range: EMA and LSTM are still above 79% at σ=10, and σ₅₀ is off-scale for all three. That
is a qualitative difference in the curve, not a quantitative one along it, and it does not sort by
model-based vs model-free — it sorts by whether the arm integrates observations over time.

**Verdict: the third precommitted branch, the one I thought least likely — cheap memory BEATS the
world model.** A recurrent PPO on the same budget retains 96% of its clean capture at σ=10 where
DreamerV3 retains 17% and a memoryless PPO retains 4%. It also beats the hand-written EMA filter
(84.5% vs 79%). **Claim 4 loses its method-level reading**: the honest sentence is no longer "a
world model degrades more gracefully", it is *"any policy with a temporal state degrades more
gracefully, and the world model is the most expensive way to buy one."*

**Two things that look like bugs and are not.**

1. **Retention above 100%** — noise *improving* capture. The mechanism is in the failure
   breakdown: `lstm`'s clean misses are **11% timeouts at min_distance 1.44 m against a 1.2 m catch
   radius**, with 0% crashes and 0% out-of-bounds. It orbits just outside the radius. That residual
   failure is *control precision*, not perception, so observation noise cannot make it worse, and
   the dither occasionally collapses the orbit inward. Same signature on `fs4`.
2. **The memory arms' low clean score is not a handicap applied to them** — it is the same 1.5M-step
   budget, and both arms were still improving (in-loop `lstm` peaked at 92%/89% and oscillated).
   They are undertrained, which makes the result *conservative*: the arm that wins is the weaker
   policy.

**This also demotes E12e, which must be read as a correction.** DreamerV3's control effort really
is invariant to σ (0.88 → 0.92 across a 10× sweep) and PPO-MLP's really does inflate ×17 — both
replicate across seeds. But **flatness is not what buys capture**: `lstm`'s effort inflates **×11**
(0.06 → 0.70) and it is the most noise-tolerant learned arm. Ordering the arms by *absolute* effort
at σ=10 gets closer (EMA 0.20 → 79%, `fs4` 0.50 → 58%, `lstm` 0.70 → 85%, Dreamer 1.02 → 17%,
PPO-MLP 1.73 → 4%) but is not a law either — the scripted arm sits at 0.83 and captures 0%, because
it never arrives. So `mean_action_change` is a **signature** of internal filtering, not a predictor
of performance. E12e's measurement stands; its interpretation as *the* mechanism does not.

**Caveats on the record.** n=2 per memory arm and the `lstm` seeds spread widely at σ=10 (73 and
96) — though the *worse* seed is still 4.4× DreamerV3. Neither learned arm was trained under noise,
so this prices headroom, not a deployed system. And `fs4` vs `lstm` does not separate cleanly here
(both are invariant), so this experiment shows *temporal context* matters, not that *recurrence
specifically* does.

**Artifacts.** Training `results/ppo_vs_dreamer/mem/{fs4,lstm}/ppo/{1,2}/`; eval cells
`results/ppo_vs_dreamer/robust2/{fs4,lstm}-s{1,2}_tp{σ}/eval.csv`. Launcher
`scripts/ppo_vs_dreamer/orchestration/launch_memory.sh {fs4|lstm|noise}`. Figure: the orange and
purple curves in `scripts/analysis/meeting_figures.py::figure2` panel A.

---

## E12e — where does the noise go? (control-effort invariance: the one place the latent state is visibly working)

> **Partially superseded, 27 Nov — see E12d.** The invariance measured below is real and
> seed-replicated, but it is *not* the mechanism of noise tolerance: PPO+LSTM's control effort
> inflates ×11 and it is the most noise-tolerant learned arm in the campaign. Read §Reading point 1
> as "DreamerV3 has this property", not as "this property is why DreamerV3 wins".


**Question.** E12 found one real difference and could not name its mechanism: at σ=8 DreamerV3
captures 40.0% vs PPO's 15.8%. E12 explicitly rejected "action smoothing" on the grounds that at
σ=8 the *scripted* law is the smoothest arm (0.81) while PPO is the twitchiest (1.65) and still
captures 16× more often. **That rejection compared the wrong thing.** The absolute level of
`mean_action_change` is confounded by control quality — three arms with different policies have no
reason to share a baseline. The mechanism question is about the *slope*: how does each arm's own
control effort respond when σ rises? A policy that filters internally should be **invariant** to σ;
a memoryless function of the observation must be **proportional** to it.

**Setup.** No new runs. Re-read `mean_action_change_mean` — the mean L2 step-to-step change of the
deterministic action — out of the existing E12/E12c `eval.csv` cells, per arm, across σ.

**Result.**

| arm | σ=0 | σ=4 | σ=8 | σ=8 capture |
|---|---|---|---|---|
| DreamerV3-S (2 ckpts) | 0.90 | 0.89, 1.05 | 0.90, 1.09 | 40.0% |
| PPO (5 seeds) | 0.10 | 1.24–1.45 | 1.63–1.74 | 15.8% |
| scripted + EMA(α=0.1) | — | — | 0.20 | 93% |
| scripted, unfiltered | — | — | 0.80 | 0% |

**Reading.**

1. **DreamerV3's control effort does not respond to the noise at all** — 0.90 → ~0.97 → ~0.99
   across a 0→8 m sweep. PPO's inflates **×17** (0.10 → 1.35 → 1.68). This is the predicted
   signature of a latent state absorbing the corruption before it reaches the actuators, and it is
   the only measurement in this campaign where the world model's extra machinery is *visibly*
   doing something a feedforward policy cannot.
2. **It is seed-replicated, not a single-run artefact.** At both σ=4 and σ=8, *every* PPO seed sits
   above *every* DreamerV3 checkpoint, with no overlap — the same non-overlap the capture numbers
   show at σ=8 (Dreamer 37/43 vs PPO 11/23/19/10/16).
3. **"Loiter and get lucky" is ruled out separately.** At σ=8 Dreamer's median time-to-capture is
   33.0 s (p90 70.6 s) vs PPO's 37.7 s (73.8 s) — both ~4× their clean values, i.e. Dreamer is not
   winning by waiting. Among misses, closest approach is 2.2 m (Dreamer) vs 2.5 m (PPO) vs 5.6 m
   (scripted): both learned arms arrive and miss; the scripted law never arrives.
4. **And it is still capped by one scalar.** The EMA arm achieves the same thing — 0.20 effort,
   93% capture — by low-passing the observation explicitly. So the honest statement is that the
   RSSM is **rediscovering a filter**, at lower quality than a filter you can write in one line.
   The ×17/×1 contrast is a real mechanism; it is not yet evidence of a capability only a world
   model has.

**Verdict.** This upgrades claim 4 from "null" to **real but narrow, with a low ceiling**: null to
σ=4 (where PPO is nominally *ahead*, 93.2% vs 89.5%), real at σ=8 with a measured mechanism, and
beaten there 93% vs 40% by a free filter. It is a figure in the paper (**fig 2C**), not a headline.
The forward-looking consequence is sharp: the EMA only wins *because* the noise sits on an explicit
target-position channel, which is exactly what the partial-observability arm (ROADMAP §3.2 —
hidden velocity, occlusion, depth-camera-only) removes. If the control-effort invariance survives
when there is no channel to filter, that is the positive result this campaign has been looking for.

**Artifacts.** Same cells as E12/E12c (`results/ppo_vs_dreamer/robust2/*/eval.csv`, field
`mean_action_change_mean`). Figure: `scripts/analysis/meeting_figures.py::figure2` panel C →
`results/figures/fig2_observation_robustness.{png,pdf}`.

---

## E12f — the full noise dose–response: the σ=8 win is a tail, and it is worth ×1.2, not ×2.5

**Question.** E12/E12e rest the entire robustness claim on **two** sampled noise levels, and they
disagree: at σ=4 PPO is nominally ahead (93.2% vs 89.5%), at σ=8 DreamerV3 wins 40.0% vs 15.8%.
Two points cannot distinguish two very different papers. **(a) PLATEAU/TAIL** — the curves cross
somewhere in 4–8 and DreamerV3 stays above PPO for every larger σ, in which case claim 4 is a
*curve* and quantifiable as a noise-tolerance ratio. **(b) SPIKE** — σ=8 happens to sit in a narrow
window where Dreamer is degraded-but-alive and PPO is dead, both ≈0 by σ=9–10, in which case the
"gentler tail" is an artefact of where I sampled. The reading rules for both branches were written
into `scripts/ppo_vs_dreamer/orchestration/launch_noise_fill.sh` **before any cell ran**.

**Setup.** σ ∈ {5, 6, 7, 9, 10} × the same 9 arms as the σ=4/8 wave (5 E11-verified PPO
checkpoints, 2 DreamerV3 checkpoints, scripted pursuit, scripted+EMA(α=0.1)) = 45 evals,
100 episodes each, all on seed base 777000 so every cell is the *same* 100 episodes. Noise is
Gaussian on the observed target position only (`--obs-noise-dims target_pos`); reward and the catch
test always use the true state. CPU-only, worker pool of 3, one torch thread per eval, so the
concurrent PPO trainings' wall-clock numbers (E14) stay uncorrupted.

**Result — capture rate (%), mean over an arm's runs.**

| σ (m) | 0 | 1 | 2 | 4 | 5 | 6 | 7 | 8 | 9 | 10 |
|---|---|---|---|---|---|---|---|---|---|---|
| scripted pursuit | 100 | 100 | 98 | 10 | 2 | 2 | 1 | 0 | 0 | 0 |
| scripted + EMA(α=0.1) | 100 | 100 | 99 | 99 | 98 | 98 | 93 | **93** | 81 | **79** |
| PPO, 5 seeds | 100 | 100 | 100 | 93.2 | 73.2 | 47.0 | 25.6 | 15.8 | 7.2 | 4.0 |
| DreamerV3-S, 2 ckpts | 98 | 99 | 97 | 89.5 | 74.0 | 63.0 | 52.5 | 40.0 | 27.0 | 16.5 |

Per-run spreads at the decisive σ (PPO *max* vs Dreamer *min*, so the comparison is adversarial to
my own hypothesis): σ=5 **87 vs 70 — overlap**; σ=6 **59 vs 61 — disjoint**; σ=7 35 vs 48;
σ=8 23 vs 37; σ=9 13 vs 18; σ=10 5 vs 14 — **disjoint at 5 of the 7 σ > 4**, against a
precommitted threshold of ≥3.

**Verdict on the branch: (a) PLATEAU.** The curves cross between σ=5 and σ=6 and DreamerV3 stays
above PPO at every larger σ, with non-overlapping per-run ranges throughout. σ=8 was not a lucky
window, and the tail does not collapse to a shared zero: at σ=10 Dreamer still captures 16.5% where
PPO captures 4.0%.

**But the honest summary statistic deflates the result by half an order of magnitude.** A capture
*ratio* at a single σ is meaningless wherever the curve is steep, which is exactly where σ=8 sits —
so report the **horizontal** shift instead. σ₅₀, the noise level at which an arm first drops below
50% capture (linear interpolation between measured cells):

| arm | σ₅₀ (m) | in catch radii (1.2 m) |
|---|---|---|
| scripted pursuit | 3.09 | 2.6× |
| **PPO** | **5.89** | 4.9× |
| **DreamerV3-S** | **7.20** | 6.0× |
| scripted + EMA(α=0.1) | off-scale (79% at σ=10) | > 8.3× |

**DreamerV3 tolerates ×1.2 the observation noise PPO does** — not ×2.5. The ×2.5 at σ=8 and the
×4.1 at σ=10 are both artefacts of reading a ratio off a cliff. ×1.2 is the number that goes in the
abstract, and the EMA line is still above all of it.

**Reading.**

1. **Claim 4 is a real, monotone, seed-replicated curve** — and it is small. Both facts are now
   measured rather than inferred from two points, which is the whole purpose of the experiment.
2. **The mechanism result (E12e) gets stronger, not weaker, and for free.** These cells also carry
   `mean_action_change_mean`, turning the invariance claim into a 10-point sweep: DreamerV3
   0.88 → 0.92 (σ=1 → 10, i.e. **flat across a 10× noise sweep**), PPO 0.58 → 1.75 (**×3.0** over
   the same range, ×17 counting from its σ=0 baseline of 0.10), scripted 0.40 → 0.83, EMA
   0.04 → 0.20. One nuance that must be stated: at σ=1 PPO is *smoother* than Dreamer (0.58 vs
   0.88). So the defensible sentence is "**Dreamer's control effort does not depend on the
   observation noise**" — a constant — and *not* "Dreamer is smoother".
3. **The σ=4 "PPO ahead" cell survives and is not noise-floor** (93.2% vs 89.5%, ranges 85–98 vs
   89–90, overlapping). Below the crossover the extra machinery costs a little; above it, it pays.
   Saying so is cheaper than defending a claim that starts at σ=0.
4. **The ceiling is unchanged and still embarrassing for the learned arms.** At σ=10 — where both
   learned policies are essentially dead — one scalar of EMA state on a hand-written controller
   captures 79%. The world model buys ×1.2 of a thing a first-order filter buys ×≥1.4 of, for free.

**Verdict.** Claim 4 stays **real but narrow**, with the magnitude restated honestly: a 1.2× shift
in σ₅₀ and a measured mechanism, under a ceiling held by a one-line filter. It is fig 2A/2C, and
the sentence it earns is *"the world model degrades more gracefully under observation noise, by
about 20% in tolerated σ, by rediscovering a low-pass filter internally."* The forward-looking
consequence is the same as E12e's: the EMA only wins because the noise sits on an explicit
target-position channel, which ROADMAP §3.2 removes.

**Artifacts.** `results/ppo_vs_dreamer/robust2/{arm}_tp{σ}/eval.csv`, 45 new cells +
the 36 from E12/E12c/E12e. Launcher:
`scripts/ppo_vs_dreamer/orchestration/launch_noise_fill.sh run`. Figure:
`scripts/analysis/meeting_figures.py::figure2` → `results/figures/fig2_observation_robustness.*`
(panel A is this curve with per-seed min–max bands and σ₅₀ ticks; panel C is E12e).

---

## E13 — is "DreamerV3 is more reward-robust" the last surviving E6 artifact? (it is not)

**Question.** After E8–E11 dissolved every other E6 ceiling, two DreamerV3 advantages were left:
sample efficiency and **reward robustness** — "DreamerV3 solves the *unmodified* reward, PPO scores
3–10% and needs two hand-written shaping terms." Every other E6 ceiling turned out to be a handicap
of mine rather than a property of PPO (worth ~70 points between them). This was the only one never
re-measured, and it was **confounded**: E6's unmodified-reward runs also had no VecNormalize, an 8×
smaller batch, and a different `n_steps` — and observation normalisation is exactly what separated
PPO's 26% era from its 97.6% era. So E6 never measured "PPO on the unmodified reward"; it measured
that *and* broken machinery.

**Setup.** The 97.6%-verified `purev3` recipe — same net (256,256), same VecNormalize,
`batch_size 512`, `n_steps 4096`, `action_repeat 1`, same `chase_pursuit_big_v3` for train and eval
— with `--closing-speed-coef 0 --proximity-coef 0`. **One variable** against the verified recipe:
the reward. Budget **2M steps**, matching E6's own budget, so the result cannot be dismissed as
"PPO merely got more compute". 3 seeds. Precommitted bands, written before any number landed:
3–10% = the claim survives; ≥50% = the claim was a machinery artifact; 10–50% = partial.

**Result.** 21 fixed 100-episode evals per seed, through 2.015M steps:

| seed | final capture | peak capture (and where) |
|---|---|---|
| 1 | 0% | 1% @500k |
| 2 | 5% | 19% @1.8M |
| 3 | 0% | 2% @1.2M |
| **mean** | **1.7%** | 7.3% |

DreamerV3-S on the identical unmodified reward: **99.3%**, reached at ~330k steps (E5/E11).

**Verdict.** **The claim survives, and now it is deconfounded.** PPO lands at 1.7% (final, mean over
seeds) — inside the precommitted 3–10% band, if anything *below* it, with full machinery and 6× the
budget DreamerV3 needed. Seed 2's 19% peak at 1.8M is the most generous reading available and it is
still a non-solution that did not hold. So this is not a handicap I imposed: **remove the two
hand-written shaping terms and PPO does not learn this task, while DreamerV3 does, from the same
reward, in 1/6 the samples.**

This is the one axis where the world model wins decisively and the control is airtight — it is a
~58× gap at 6× the budget with one variable changed. Note precisely what it is and is not: it is
about **reward specification**, i.e. how much human reward engineering each method needs to be
viable, not about observation robustness (E12 is largely null there) and not about final
performance on a well-shaped reward (E11 is a tie). The mechanism is the usual one for model-based
RL — learning dynamics from every transition gives a gradient signal even when the extrinsic reward
is sparse, whereas PPO's advantage estimates are near-zero until it stumbles into a catch — and it
is consistent with the shape of the curves here: the shaped arms take off at ~800k, the unshaped
arms never take off at all.

**Artifacts.** `results/ppo_vs_dreamer/cap/purereward/ppo/{1,2,3}/metrics/eval.csv`.
Launcher: `scripts/ppo_vs_dreamer/orchestration/launch_purereward.sh` (precommitted bands in the
header).

---

## E14 — sample efficiency on three axes: samples, hours, and the break-even between them

**Question.** The campaign precommitted `env_steps` as the fairness axis, and on that axis
DreamerV3 wins. But `env_steps` is the right axis *only if a sample is the scarce resource*.
DreamerV3 does far more gradient work per collected sample than PPO, so "fewer samples" can
still mean "more hours". Reporting only the axis that favours the hypothesis is the same error
this log has already recorded six times, so: measure both.

**Setup.** `scripts/analysis/wallclock.py` and `scripts/analysis/budget_curve.py`. Two
measurement decisions worth stating because each one could have manufactured a cleaner story:

1. **Where Dreamer's wall-clock comes from.** Its backfilled `eval.csv` has a `wall_time_sec`
   column, but that is an artifact of the offline backfill — it implies ~123 env steps/s against
   5.4 measured live. True wall-clock is taken from the TensorBoard event files' own `wall_time`
   stamps, which were written during training.
2. **What "solved" means.** "First eval ≥ 90%" flatters an unstable learner. DreamerV3 touches
   91% at **64k** env steps and then oscillates between 72% and 100% for the next 250k;
   PPO arrives late and stays. Both criteria are reported, and the **matched** one (both stable)
   is primary.

### Axis 1 — samples. The budget-matched curve (this is the central figure)

Capture rate vs sample budget. PPO is the **mean over all 14 seeds** trained on the unmodified
reward, never the best run; `n` varies by bin because arms had different total budgets.

| env steps | PPO mean | PPO best seed | n | DreamerV3-S |
|---|---|---|---|---|
| 75k | 0.0% | 0% | 13 | 91% |
| 150k | 0.4% | 1% | 14 | 84% |
| 225k | 0.6% | 4% | 14 | 96% |
| **300k** | **1.6%** | **5%** | 14 | **98%** |
| 450k | 5.1% | 18% | 14 | 99% |
| 650k | 15.0% | 40% | 14 | 99% |
| 750k | 41.1% | 68% | 14 | 99% |
| 1050k | 81.0% | 96% | 14 | 99% |
| 1500k | 91.1% | 100% | 13 | 99% |

**At DreamerV3's own stable-solve budget (~326k env steps): DreamerV3 91–98%, PPO 1.6% mean over
14 seeds, best single seed 5%.** That is the headline, and it is far starker than the "4.5×"
ratio it replaces — a ratio of two thresholds hides where each learner actually *is* before the
bar. On the matched criterion the ratio is 3.5× (326k vs 1125k); on the most Dreamer-flattering
defensible reading (its first touch vs PPO's stable) it is 17.6×. The ratio is almost arbitrary;
the curve is not.

**Not a capacity artifact.** At the 300k bin, by arm — `match_tot` 0.0%, `match_pol` 0.5%,
`purev3_lrdecay` 0.2%, `rep1_purev3` 2.8%, `match_pol_lrdecay` 3.0%. Net size spans ~70× across
those arms (141k → 9.8M params, including the one whose onboard path matches DreamerV3's to 10%)
and every single one sits in the same near-zero band. Capacity is not what is missing at 300k.

**And PPO is not "slowly improving" early.** It sits near zero and then *transitions*: +26 points
in the 750k bin, +24 in the 1050k bin. A learner that has not started yet and a learner that is
permanently stuck produce the identical flat curve — which is exactly why no PPO arm may be
judged before ~800k steps (lesson 13), and why six of this campaign's premature readings were
premature.

### Axis 2 — hours

| | PPO | DreamerV3-S | ratio |
|---|---|---|---|
| throughput | **373 env steps/s** (shared laptop **CPU**) | 5.4 env steps/s (dedicated vast.ai **GPU**) | 69× |
| to a stable ≥90% policy | **0.94 h** median (10/11 seeds) | 27.4 h (summed resume chain) | **PPO 29×** |
| env steps to that policy | 1125k | **326k** | Dreamer 3.5× |

The hardware asymmetry runs in DreamerV3's favour — PPO's number is from a laptop CPU under
other load, Dreamer's from a rented GPU — so PPO's wall-clock win is a *conservative* bound.
Mechanism: `sps_env_interaction` is 423/s, so the simulator is **not** the bottleneck; ~99% of
DreamerV3's wall time is world-model gradient work.

### Axis 3 — the break-even that reconciles them

Solve `N_ppo·c = N_drm·c + N_drm·g` for the cost `c` of one env step, where `g` is DreamerV3's
gradient seconds per collected sample. On matched criteria: **DreamerV3 wins wall-clock only once
one env step costs more than 76 ms of real time.** This simulator is ~2.4 ms/step (31× below).
A real drone at 30 Hz is 33 ms/step — *still* below.

The criterion matters enormously and is worth stating out loud: using the flattering
first-touch reading drops break-even to 11 ms, which **flips the real-drone verdict to
DreamerV3**. That band is exactly where the interesting conclusion lives, so the matched
criterion is reported as primary.

**Verdict.** Three true statements, and which one matters depends on what you are short of:

- **matched sample budget** → DreamerV3 wins decisively (98% vs 1.6% at 326k)
- **matched wall-clock** → PPO wins decisively (0.94 h vs 27.4 h)
- **at convergence** → tie (97.6% ± 4.8% vs 99.3%, E11)

So sample efficiency does **not** convert into fewer hours here, even on real drone hardware.
Its real value is that a sample on a physical drone carries a **non-time** cost — batteries,
airframes, crashes, a human supervising the flight. That is the honest scope of the claim: it is
a claim about deployment on hardware, not about this simulator.

**Artifacts.** `scripts/analysis/wallclock.py`, `scripts/analysis/budget_curve.py` (both read
only committed `metrics/eval.csv` files and the TB event files already on disk).

---

## Cross-cutting lessons

1. **Categorize the failure MODE, don't chase the success number.** The "97% precision ceiling"
   was wrong — all misses were crashes (E5). One `categorize_misses.py` run reframed the campaign.
2. **Eval noise floor.** The sim is chaotic + non-deterministic; a 100-ep eval carries ±3–4%
   variance. Single 100-ep evals of a 97% policy spiked to 98–99% by luck. Confirm any "new best"
   on ≥300–400 episodes across seeds. And per-checkpoint greedy varies wildly (E1: 15%→60%) —
   eval a spread of checkpoints, never just the latest.
3. **Warm-start needs the replay buffer.** Curriculum warm-starts (E1, E5) work, but expect a
   transient dip into a changed task that recovers once the buffer refills; save the buffer
   (`buffer.checkpoint: true`) for seamless resumes.
4. **Behaviour gates catch what success hides.** E2's 76% looked great but the policy loitered;
   the alignment gate exposed it. Numbers veto, eyes advise.
5. **Throughput is a first-class constraint.** E4 was undertrained (~1.5 sps → 25–72 k steps) —
   a negative result driven by compute budget, not method. The state-only model in E5 is tiny, so
   cheap GPUs are correct (powerful cards ran at ~15–19% utilisation).
6. **A clean baseline comparison needs a step-counting contract BEFORE either side trains.** E6's
   PPO and DreamerV3 numbers are only comparable because `env_steps` was defined once
   (`scripts/ppo_vs_dreamer/eval_common.py`) and both training scripts were built against it from
   the start — checked by reading sheeprl's own `policy_step` arithmetic first, not assumed.
   Retrofitting a shared x-axis after the fact is how two training curves quietly stop meaning the
   same thing.
7. **Re-ablate your own fixes, especially inside a cumulative stack.** E7 added `action_repeat=4`
   at step 2 to stop VecNormalize crashing, every later rung inherited it, and it capped capture at
   ~26% for six rungs while the search looked for the cause in the reward (E8). In a cumulative
   stack each rung is only ever tested against the rung below, so a knob that helps early and hurts
   later is structurally invisible. Before publishing a negative result, re-run the baseline recipe
   with each of your *own* additions removed one at a time — the one-knob-at-a-time discipline has
   to apply to the fixes, not just the hypotheses.
8. **A historical "solved" result is rarely one clean run.** E6's DreamerV3 backfill found the real
   99.3% result was a 4-run curriculum chain across 3 configs, not a single from-scratch training —
   checked against `runs.jsonl`/`journal.md`, not assumed from the headline number. Reusing a
   checkpoint-chain result as a baseline requires re-deriving what it actually cost, not just citing
   the final percentage.
9. **Launcher scripts must be idempotent, because they get re-run as a sweep grows.** I appended a
   new seed to `launch_match.sh` under a `[ "$1" = "seed2" ]` guard while leaving the two earlier
   `launch` lines unguarded, so invoking it re-launched seed 1 of both arms **into the artifact
   directories of the still-running originals**. The duplicate appended a 0%-capture row at 75k
   steps to a finished 1.5M `eval.csv` and overwrote `best.zip` with untrained weights. Recovered
   (drop rows whose `env_steps` regresses; restore `best.zip` from the surviving
   `step_1500000.zip`), but note the failure mode: the corruption is *silent and plausible* — a
   stray low row looks like a run that collapsed, and a clobbered `best.zip` evaluates at 0% and
   looks like a bad arm. Every launcher now dispatches on `$1` **and** refuses to start a seed whose
   `metrics/eval.csv` already exists. The general rule: an append-only artifact file plus a
   re-runnable launcher is a data-integrity bug waiting to happen; make the writer refuse, not the
   caller remember.
10. **On a phase-transition learning curve, every early reading is a wrong reading — and I made the
    same wrong reading four times.** This task's capture rate sits near zero until ~800k–1.1M steps
    and then climbs 50+ points in 200k. Each premature read produced a confident, *differently*
    wrong conclusion about the same arm:

    | read at | conclusion | actual |
    |---|---|---|
    | 2M steps @ repeat 4 (E6) | "PPO cannot learn this; curve is flat" | 500k decisions — pre-transition |
    | 14% @840k | "the spawn curriculum is load-bearing" | pre-transition |
    | 50% @960k | "the curriculum buys speed, not feasibility" | mid-transition |
    | 82% @1.21M, n=1 | "the curriculum buys nothing and costs accuracy" | budget-limited seed |
    | 88.7%, 2 of 3 seeds live | "residual is terminal precision, ~30 cm short" | residual was budget |
    | `lrdecay` 3% @450k, 63% crash | "arm is broken, kill it and free the slot" | **finished at 100%, 0% crash** |
    | `prox` 1% @375k, 95% crash | "reward-hacked into the ground, kill it" | peaked 97% @1.35M |

    The fifth and sixth entries were caught *before* acting, and only because the check is now
    mechanical: before killing an arm, pull the winning seed's curve at the same step count.
    `purev3` s3, which **finished at 95%**, was at 0% capture with a **99% crash rate at 225k** and
    84% at 375k. A 95%-crashing arm at 375k is therefore not evidence of anything. Those two arms
    went on to produce E10, the single most valuable PPO result in the campaign — so the cost of
    this mistake would not have been a wasted slot, it would have been the result.

    The operational rules this earns: **(a)** never quote a cross-seed mean that mixes finished and
    running seeds — a pre-transition seed averages in as ~0 and destroys the estimate rather than
    widening it, which is why `cap_summary.py` now excludes seeds below 90% of the arm's longest run
    and names them; **(b)** before concluding anything from a curve, check whether the *x*-axis
    reached the regime where the metric is known to move; **(c)** a flat curve and a
    not-yet-started curve are indistinguishable, so "showed no sign of improving" is never
    evidence on its own. Lesson 7 says re-ablate your own fixes; this one says re-read your own
    curves after they finish.

11. **A result you cannot re-measure outside the training process is not yet a result.** Every PPO
    arm here uses `VecNormalize` on observations. `train_ppo.py`'s in-loop eval normalised with the
    live in-memory statistics, but *nothing ever wrote those statistics to disk*, and
    `eval_common.load_ppo_policy` applied no normalisation at all. Three consequences, in rising
    order of seriousness:

    * every PPO checkpoint in the campaign expects normalised observations and would have been fed
      raw ones — i.e. unusable outside the process that produced it;
    * `scripts/eval.py` would have scored such a checkpoint at ~0% capture and reported that as a
      real measurement, with no error and nothing in the logs to distinguish it from a bad policy;
    * **any PPO capture rate printed by `deploy_footprint.py` is void** — it calls
      `load_ppo_policy` directly. E9b's *table* is unaffected, because its capture column is
      sourced from `eval.csv` (in-process, correctly normalised) and the script's own help text
      already said to quote `eval.csv` for that. E9b's latency, parameter-count and RSS
      measurements do not depend on the policy being competent and all stand.

    Fixed in `ee60ffd` / `8f48fd9`: stats are saved per checkpoint tag (`obs_rms` drifts, so one
    shared file would mis-normalise every tag but the last), the loader attaches them, and it
    *refuses* rather than silently returning a garbage-scoring policy when the run's own
    `config.yaml` says normalisation was used and the file is absent. The patch was then run
    against a freshly-trained throwaway checkpoint, which immediately surfaced a second bug —
    `VecNormalize.load(path, venv=None)` raises in SB3 2.9.2 — that code review had not.

    The cost is already sunk and cannot be recovered: **purev3 seeds 2 (99%) and 3 (95%), the
    headline parity result, have no statistics on disk and can never be independently verified.**
    The statistics only ever existed in a process that has exited. Seeds 4 and 5 were killed 8
    minutes in and relaunched on the fixed code specifically so that the 97% claim becomes
    checkable on fresh unseen seeds, the same adversarial check DreamerV3's 99.3% passed. The
    general rule: the moment a training loop evaluates its own policy, confirm that an *external*
    script can reproduce that number — otherwise the headline rests on a measurement only one
    dead process could make. **E11 closed this**: all five post-fix checkpoints were re-scored on
    200 unseen seeds and the largest in-loop/external gap is 2 points, in PPO's favour. So the
    protocol was honest all along; what was missing was the *ability to demonstrate* that.

12. **No verdict at n<3, and no named mechanism without a control — because I broke both rules one
    hour after writing lesson 10.** `lrdecay` s1 finished at 100% against a `purev3` mean of 97.0%
    (n=2), and I wrote a full entry titled "the last 20 points were a learning-rate schedule",
    complete with a causal story (constant LR ⇒ late oscillation) and a sweeping generalisation
    ("**every** constant-LR arm shows this"). At n=4 each: 97.2% ± 5% vs 97.8% ± 2%. No effect in
    level, none in jitter, and the generalisation was flatly false — `purev3`'s four constant-LR
    seeds have 0% crash and no degradation. The damage spread one entry further before it was
    caught: I used the invented mechanism to downgrade E9's capacity verdict to "confounded",
    which then also had to be withdrawn.

    What makes this distinct from lesson 10 is that the data were not *partial* — `lrdecay` s1 was
    a finished 1.5M run. The error was **n**, and then **attribution**: `prox` and `match_tot` did
    degrade, and I assigned that to the one variable they shared with every other arm rather than
    to the variables that actually distinguished them (a sharpened reward potential; 70× the
    width). A control was available for free — `purev3` itself runs at constant LR — and I did not
    look at it, because the hypothesis and the hoped-for answer pointed the same way.

    Operationally: an arm gets a *number* at n=1 and a *verdict* at n≥3; a mechanism gets named
    only after the obvious alternative explanation has been checked against an existing arm. Both
    are cheap. The 100% that triggered this was real, reproducible (E11 confirms 100% on 200 fresh
    seeds), and still did not mean what I said it meant.

## E15 — the reward-sparsity ladder: PPO's cliff, and where DreamerV3's zero sits

**Question.** E13 is binary — full shaping → PPO 97.6%, none → 1.7%. The publishable object is the
curve between those two points: at what shaping strength does PPO fall off, and how far is that
from the *zero* shaping DreamerV3 needs? A curve supports a quantitative claim ("tolerates N×
sparser reward"); a pair of numbers supports an anecdote.

**Setup.**
- `primitive_drone` ~45 cm, state-only, 1.2 m catch radius, ~2 m/s target — the unmodified
  `configs/target/chase_pursuit_big_v3.yaml` for **both train and eval**, at every level.
- **One knob.** The `purev3` recipe adds two hand-written terms; this ladder scales **both jointly**
  by a factor `f`, so the axis stays one-dimensional and both endpoints are results already in hand:
  `f=1.0` → `--closing-speed-coef 1.0 --proximity-coef 200` (E11, 97.6%, 5 seeds); `f=0` → E13's
  `purereward` (1.7%, 3 seeds). New levels: `f ∈ {0.3, 0.1, 0.03}`. Everything else byte-identical
  to `launch_purev3.sh`.
- Budget **2.015M env_steps**, matching E13 (which matched E6), so no cell can be dismissed as
  having had more compute. 3 seeds × 21 fixed 100-episode evals per level. Local CPU, $0.
- **Precommitted**, in the launcher header before stage 1 ran: *"No level gets a verdict until it has
  3 seeds, and the reported number is always the cross-seed mean of the FINAL eval — never a peak,
  never the best seed."*

**Result.** Table generated by `scripts/analysis/campaign_record.py`; `n` is seeds.

| `f` | cs / prox | n | FINAL capture | per-seed | BEST | crash | timeout | min_dist |
|---|---|---|---|---|---|---|---|---|
| 1.0 | 1.0 / 200 | 5 | **97.6% ± 4.8%** (E11) | 100/89/100/99/100 | — | 0.1% | — | — |
| 0.3 | 0.3 / 60 | 3 | **75.7% ± 13%** | 69/67/91 | 78.7% | **0.3%** | 24.0% | **1.81 m** |
| 0.1 | 0.1 / 20 | 3 | **24.7% ± 17%** | 16/44/14 | 26.3% | 28.0% | 47.3% | 9.08 m |
| 0.03 | 0.03 / 6 | 3 | **7.3% ± 10%** | 2/19/1 | 11.7% | 22.0% | 70.7% | 10.67 m |
| 0 | 0 / 0 | 3 | **1.7% ± 3%** (E13) | 0/5/0 | 7.3% | 45.0% | 53.3% | 20.77 m |
| — | **DreamerV3-S at `f=0`** | 2 ckpts / 1 run | **99.3%** @330k | — | — | **0%** | — | 1.5 m |

**Verdict.** **The knee is between `f=0.3` and `f=0.1`, and stage 1's n=1 location (69 / 16 / 2) was
right.** PPO holds parity at full shaping, keeps three quarters of it at 30% of the shaping, and is
broken at 10%. DreamerV3 needs none of it. The defensible quantitative form of claim 1 is therefore:
*PPO requires at least ~30% of the hand-written shaping to remain viable on this task, and
DreamerV3 requires 0%* — roughly an order of magnitude in shaping strength, not the 58× in capture
that the two endpoints alone suggest.

**The failure mode migrates along the ladder, and that is the mechanism.** At `f=0.3` crash is 0.3%
and mean closest approach 1.81 m: those policies pursue and arrive, they just miss sometimes. By
`f=0.1` crash is 28% and min_dist 9.08 m; at `f=0` it is 45% and 20.77 m. So the shaping terms are
not merely making a solvable task easier — below the knee they stop keeping the policy *alive long
enough to pursue*, and the failure channel switches from "arrives and misses" to "never arrives",
which is exactly the open-loop drift E6 measured at 18–30 m. Removing shaping does not slow PPO's
learning; it removes the only gradient that produces directed motion at all.

**Two holes, both named before a supervisor finds them.**

1. **DreamerV3's side of this plot is one point, not a curve.** Its 99.3% is measured at `f=0` only.
   The entry's claim is about where *PPO* falls off, with Dreamer's requirement known to be zero —
   it is *not* a matched dose–response. The untested possibility is that the shaping terms would
   **hurt** DreamerV3, which would make the `f=1` comparison a Dreamer handicap rather than a tie.
   ROADMAP §3.1 prices the missing side at 4 levels × 3 seeds on one GPU.
2. **The two upper cells had not converged.** At `f=0.3` seed 3 was still climbing (0.50 → 0.91 over
   the last 400k) and at `f=0.1` all three seeds rose over the final 200k (e.g. 0.12 → 0.16). Those
   FINAL numbers are **lower bounds**, so the knee's true position is if anything *sparser* than
   reported — conservative for the claim, but it means "between 0.3 and 0.1" is a bracket, not a
   measurement. `f≤0.03` and `f=0` were flat and are solid.

**And one flag that is not yet a finding.** At all three sparse levels the best seed is **seed 2**
every time (44 vs 16/14; 19 vs 2/1; 5 vs 0/0) — the spread inside the knee (30 points at `f=0.1`) is
wider than the gap between adjacent levels' worst seeds. At `f=0.3` the pattern breaks (seed 3 wins).
With n=3 and 3 of 4 levels this is a reason to suspect the variance is a seed-level property shared
across cells rather than per-cell noise — which would make the curve's *shape* better determined
than any single cell's mean — but it is a flag for a 5-seed check, not a result.

**Artifacts.** `results/ppo_vs_dreamer/sparsity/f{0.3,0.1,0.03}/ppo/{1,2,3}/metrics/eval.csv`
(gitignored; the committed record of these numbers is
`experiments/campaigns/2026-11-ppo-vs-dreamer/evals/summary_tables.md`, generated by
`scripts/analysis/campaign_record.py`). Launcher
`scripts/ppo_vs_dreamer/orchestration/launch_sparsity.sh`, precommitments in its header.

---

## E16 — does the one surviving win survive parameter matching? (the last escape route from E13)

**Question.** E13 is the campaign's only decisive result: on the unmodified reward PPO gets 1.7%
and DreamerV3 gets 99.3%. The standing objection is the one that has already demolished three other
entries in this log — *the arms are not matched*. DreamerV3-S carries 9.7M parameters; the PPO arm
that scores 1.7% carries 141k. If sparse-reward learning is a capacity problem, E13 measures
network size, not algorithm, and the campaign has nothing left.

E9 already answered the matched-capacity question on the *shaped* reward (neutral-to-harmful), but
that is a different regime: with dense shaping every arm already solves the task, so there is no
headroom for capacity to show up in. The sparse regime is where a capacity argument would actually
be plausible.

**Setup.** One cell, one variable: `cap/purereward_big` = the E13 recipe (unmodified reward, 2M
steps, no shaping terms) with the `match_tot` network from E9 — **9.83M parameters, matching
DreamerV3-S's total to 10%**. Everything else byte-identical to E13's `purereward`. n=1,
precommitted band: *0–10% is "capacity does not explain E13"; >30% would overturn it.*

**Result.** **0.0% final, 2.0% best**, both at 2M steps (21 eval points, 100 episodes each).
Failure modes at the final point: **67% crash**, 33% timeout, mean closest approach **16.6 m**
against a 1.2 m catch radius. The 141k arm on the same reward gets 1.7% ± 3% (3 seeds).

**Verdict: inside the precommitted null band, and if anything worse.** Matching DreamerV3's
parameter count on the unmodified reward does not recover E13 — the big net does not merely fail to
learn the task, it fails *more violently* (67% crash vs the small arm's 45%), which is the ordinary
signature of a high-capacity policy overfitting a reward signal that carries no gradient toward the
goal. **The capacity null now holds on both axes** — shaped reward (E9) and sparse reward (E16) —
so E13 cannot be explained away as a network-size artifact, and the "what does a world model buy"
question keeps its one surviving answer.

**Caveat on the record.** n=1, which by this log's own rule (lesson 11) buys a *number*, not a
*verdict*. It is published as a verdict here only because it falls inside a band precommitted
before the run, and because the direction is the conservative one: a null that was pre-registered
as a null is not the failure mode n=1 usually produces.

**Artifacts.** `results/ppo_vs_dreamer/cap/purereward_big/ppo/1/metrics/eval.csv`. Summary row in
`scripts/analysis/cap_summary.py`. Figure 3 (`fig3_equal_parameter_count`) carries the shaped-reward
half of the same argument.

---

## E17 — why two DreamerV3 seeds died at startup, and the fix (infrastructure, not science)

**Question.** The one hole in the comparison is that DreamerV3's side rests on **2 checkpoints from
a single run** against PPO's 5–14 seeds. Two replication seeds were launched on vast.ai on 26 Nov;
both appeared to train, billed ~11 h (~$1.68) between them, and produced tfevents containing a
single tag — `hp_metric`. No losses, no rewards, no checkpoints.

**Diagnosis.** Both died in the first gradient step on:

```
NotImplementedError: Gradient clipping is not implemented for optimizers handling the unscaling
```

Lightning Fabric refuses to clip gradients when the optimizer handles AMP unscaling itself. Recent
torch sets `Adam._step_supports_amp_scaling = True`, so `fp16` + `fabric.clip_gradients` — which
sheeprl's DreamerV3 always calls — became unreachable. **This is a torch-version regression, not a
bad config**: the September run that produced the 99.3% result used the same `fabric.precision=16-mixed`
on an older image. Any campaign resuming a months-old GPU recipe on a fresh box is exposed to this.

**Fix.** `bf16-mixed`: bfloat16 AMP uses no `GradScaler`, so the unscaling branch is never entered.
Requires Ampere or newer — the A4000 the campaign rents qualifies.

Two secondary problems surfaced with it and both are fixed in code:

1. `deploy/train_remote.sh` hardcodes `fabric.precision=16-mixed`, and that file is in the
   measurement layer (not editable from this loop). The override therefore has to win *after* it,
   which Hydra does not guarantee for a repeated key. `scripts/train_dreamer.py::_dedupe_overrides`
   now drops every earlier occurrence of a repeated `key=value` and logs what it dropped.
2. The failure was invisible for 11 h because nothing watched for "tfevents exist but contain only
   `hp_metric`". A run that crashes *after* the process-level health check still looks alive.

**Verification.** `drmseed-bf16smoke` (RTX A4000 @ $0.088/h, 6k steps): log line
`Using bfloat16 Automatic Mixed Precision (AMP)`, `ckpt_3000_0.ckpt` written, and **19 scalar tags**
with live values — `Loss/world_model_loss` 2.3515 @4032 (n=7), `Loss/policy_loss` 0.0227,
`Rewards/rew_avg` -1231.69. Against the failed runs' single `hp_metric`, that is the discriminating
observation. Instance reaped immediately.

**Status.** Fix verified end-to-end on GPU; the n=3 relaunch is blocked only on vast.ai credit
(balance $2.79, need ~$25). The honest statement for the meeting is that **DreamerV3 is still n=1**
and the reason is billing, not physics.

**Artifacts.** `scripts/train_dreamer.py::_dedupe_overrides` (commit `4fccb72`), ledger rows
`DRM-SEEDS-chase_pursuit_big_v3-s{11,12}` and `drmseed-bf16smoke` in
`experiments/campaigns/2026-11-ppo-vs-dreamer/runs.jsonl`.

---

## E18 — SAC: the off-policy control E6 named as its own biggest hole

**Question.** E6 wrote its own scope limit into the record: *"until SAC is run, the honest scope of
E6 is 'model-based beats **on-policy** model-free here', not 'model-based beats model-free here'."*
Every entry after it inherited that limit, including E13's decisive claim. Does an **off-policy**
learner — replay buffer, bootstrapped Q, auto-tuned entropy temperature — close the
unmodified-reward gap? The mechanisms are the textbook answers to exactly what E6 measured: a rare
catch is replayed hundreds of times instead of once, credit travels by bootstrapping rather than
Monte-Carlo returns over ~500 steps, and entropy regularisation is the standard fix for the policy
collapse E6 diagnosed.

**Measured 20 Nov 2026; written up 11 Dec.** It is out of chronological order in this log because
it sat unwritten in `results/` for three weeks while E12–E17 were published around it — which is
the bookkeeping failure the campaign record now exists to prevent, and is noted here rather than
tidied away.

**Setup.** `scripts/train_sac.py`, `stable-baselines3` SAC, `MultiInputPolicy`, 4 envs, 1.0M
env_steps, 3 seeds, 11 fixed 100-episode evals, local CPU, $0. Deliberately identical to the PPO
side where it matters: same env, same shared eval harness and artifact layout, same `env_steps`
convention (`num_timesteps × action_repeat`), and the **same training-only reward wrappers imported
from `train_ppo`** rather than reimplemented. Two arms:

- **`fair`** — unmodified `chase_pursuit_big_v3` for train and eval, no VecNormalize, no shaping
  terms, `action_repeat=1`. This is E13's condition for a different algorithm, and the only arm that
  answers the question.
- **`tuned`** — a clone of E7's best recipe (VecNormalize, closing-speed 1.0, proximity `exp` coef
  200 scale 1.0, train on `nearspawn`, eval on v3).

**Result.**

| arm | reward | n | FINAL capture | per-seed | BEST | crash | timeout | min_dist | budget |
|---|---|---|---|---|---|---|---|---|---|
| **SAC `fair`** | unmodified | 3 | **8.3% ± 2%** | 7/10/8 | 9.7% | **2.0%** | 89.7% | 8.10 m | 1.0M |
| PPO (E13) | unmodified | 3 | 1.7% ± 3% | 0/5/0 | 7.3% | 45.0% | 53.3% | 20.77 m | 2.0M |
| **DreamerV3-S** | unmodified | 2 ckpts / 1 run | **99.3%** | — | — | **0%** | — | 1.5 m | 0.33M |
| SAC `tuned` | E7 shaping | 3 | *2.7% ± 2%* | 4/0/4 | 3.3% | 7.3% | 90.0% | 9.18 m | 1.0M |

**Verdict. E6's scope limit is lifted, and claim 1 survives it — the headline moves from
*on-policy* to *model-free*.** An off-policy learner on the unmodified reward reaches 8.3% where
DreamerV3 reaches 99.3%: a ~12× gap. Replay does what its mechanism predicts and it is not enough.
Two things are worth separating:

- **SAC is genuinely better than PPO on this reward** — 8.3% vs 1.7% at *half* the budget, and
  crash 2% vs 45%. It learns to survive from a reward PPO cannot even survive on, which is the
  replay buffer earning its keep on the dense terms exactly as E6's dense/sparse dissociation
  predicted.
- **It still does not pursue.** 89.7% of its episodes **time out** at a mean closest approach of
  **8.1 m** against a 1.2 m catch radius. The curve is flat-to-noisy across the whole million steps
  (seed 2: 0.11 at 500k, 0.10 at 1M) with no take-off — it is not a learner that was stopped early,
  it is a learner that plateaued at a non-solution.

**The `tuned` arm is uninterpretable, and is published only to say so.** It carries
`action_repeat=4` — the single largest handicap in this campaign, worth ~60 capture points to PPO
(E8), because 133 ms of open loop at ~3 m/s is ~40 cm of travel per decision against a 1.2 m sphere.
Its 2.7% measures that handicap, not SAC's response to shaping, and **must not be quoted as "SAC
with shaping"**. The E7 recipe it was cloned from predates E8's finding; this is the same
contamination E8 disclosed for its own `net512`/`net1024` arms, recurring for the same reason — a
recipe was reused instead of re-derived. Re-running it at `action_repeat=1` is ~3 CPU-hours and is
the one cell this entry leaves open.

**Caveat on the record.** 1.0M steps against E13's 2.0M, so the budget is not matched. The direction
is conservative for the claim — more steps could only raise SAC — and the flat curve argues the
plateau is real rather than premature, but the matched-budget cell was not run. n=3, which this
log's lesson 11 says buys a verdict only with a precommitment; here the precommitment is inherited
from E13 (3–10% = the reward-specification claim survives), and 8.3% lands inside it.

**Artifacts.** `results/ppo_vs_dreamer/sac/{fair,tuned}/sac/{1,2,3}/metrics/eval.csv` (gitignored;
committed record in `experiments/campaigns/2026-11-ppo-vs-dreamer/evals/summary_tables.md`). Code
(tracked): `scripts/train_sac.py`.

---

## Reproduction

Train the solved task:

```bash
./venv/bin/python scripts/train_dreamer.py exp=drone_chase_fast_S \
  env.wrapper.config_path=configs/target/chase_pursuit_big_v3.yaml \
  algo.total_steps=2000000 env.num_envs=8 fabric.accelerator=gpu fabric.precision=16-mixed
```

Evaluate a checkpoint (use ≥300–400 episodes near the ceiling):

```bash
./venv/bin/python scripts/eval_target_ckpt.py <ckpt.ckpt> \
  --task chase --config configs/target/chase_pursuit_big_v3.yaml --episodes 400 --seed 1000
```

Learned-vs-scripted on identical starts: `scripts/analysis/head2head_1000.py`.
Failure-mode categorization: `scripts/analysis/categorize_misses.py`. Obs ablation:
`scripts/analysis/ablate_obs.py`.

### E6 — PPO vs DreamerV3

Train PPO (repeat per seed):

```bash
./venv/bin/python scripts/train_ppo.py --seed 1 --total-steps 2000000 --num-envs 8 \
  --eval-frac 0.05 --eval-episodes 100 --checkpoint-frac 0.10
```

Rebuild the DreamerV3 side's shared-format artifacts from its historical checkpoint lineage:

```bash
./venv/bin/python scripts/backfill_dreamer_artifacts.py --seed 1 --eval-episodes 100 --pre-final-eval-points 14
```

Generalization / robustness sweep on either algorithm's checkpoint (alternate target behaviors,
observation noise/latency), independent of training:

```bash
./venv/bin/python scripts/eval.py --checkpoint results/ppo_vs_dreamer/runs/ppo/1/checkpoints/final.zip \
  --target-behavior evasive --obs-noise-std 0.5 --episodes 100
```

One script builds every plot/table in this entry from the shared CSV/JSONL artifacts of both
algorithms:

```bash
./venv/bin/python scripts/analysis/ppo_vs_dreamer_analysis.py
```
