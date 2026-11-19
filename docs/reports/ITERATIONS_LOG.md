# Iterations Log — PPO vs DreamerV3 on the chase task

Chronological, terse record of **every attempt**, including the ones that failed and the ones
that refuted an earlier conclusion of mine. Complements `EXPERIMENTS.md`, which holds only
finished results in the fixed Question→Setup→Result→Verdict→Artifacts format; this file holds
the path taken to get there, because in this campaign most of the information is in what did
*not* work.

All runs: `DroneChaseEnv`, PyFlyt/PyBullet, state-only 15-dim obs, 3-dim velocity action.
All evaluation: the shared harness (`scripts/ppo_vs_dreamer/eval_common.py`), fixed 100-episode
set, seeds 100000–100099, deterministic policy, **always scored on the real task**
(`configs/target/chase_pursuit_big_v3.yaml`, catch radius 1.2 m) regardless of what the run was
trained on. `env_steps` = cumulative `env.step()` calls × parallel envs × action repeat, counted
identically to sheeprl's `policy_step`.

Reference points, fixed throughout:

| | capture | min_dist | action change/step | crash |
|---|---|---|---|---|
| DreamerV3 (best ckpt, backfilled) | **99–100%** | 1.5 m | **0.80** | 0.00 |
| Scripted lead-pursuit | ~99% | — | — | — |
| PPO baseline (3 seeds, 2M steps) | 3–10% | 10–22 m | 0.020–0.027 | 0.01–0.13 |

---

## Phase 1 — the fair comparison (E6 in EXPERIMENTS.md)

| # | What | Result | Verdict |
|---|---|---|---|
| 1 | Shared artifact schema + eval harness so one analysis script reads both algos | — | infrastructure |
| 2 | Verified sheeprl's own `policy_step` arithmetic before fixing the x-axis | — | **prevented a silent unit mismatch** |
| 3 | Scripted pursuit sanity on v3 | 100%, 1441 steps | task not broken |
| 4 | PPO, 3 seeds × 2,000,000 steps, SB3 `MultiInputPolicy` (140,807 params) | **3–10%** | vs Dreamer 99% |
| 5 | DreamerV3 backfill: re-evaluated its historical checkpoint lineage on the shared harness | 99% @ 334k cumulative | reproduced the historical 99.3% |

**Disclosed asymmetry:** Dreamer's result is a 4-run curriculum chain across 3 configs
(`chase_pursuit_big` → `_v2` → `_v3`), single seed, GPU; PPO is 3 fresh seeds, CPU, cold start on
v3. Head-to-head on identical 100 eval seeds: Dreamer 100/100, PPO 6/100, and all 6 of PPO's
catches were a subset of Dreamer's.

---

## Phase 2 — six hypotheses for the gap, all refuted

Each tested as a real experiment, not argued.

| # | Hypothesis | Test | Result | Verdict |
|---|---|---|---|---|
| 6 | PPO just needs more budget | 2M steps, curve shape | flat at the end, not plateauing-but-rising | **refuted** |
| 7 | PPO was cold-started into a harder config; Dreamer got v1 + warm starts | PPO from scratch on v1 (1200-step episodes, episode fits the rollout), 500k, scored on v3 | 0–2% on v3, **0–1% on v1 itself**, 1–2 catches in a whole run | **refuted** |
| 8 | The catch event is too rare | catch radius 1.2 → **5.0 m** (~72× the volume; more generous than E1's own 2.0–2.5 m curriculum), single-field diff verified through the `EnvConfig` dataclass | 0–3%, 1–3 catches — indistinguishable | **refuted** |
| 9 | Planning horizon mismatch — PPO ran SB3 default `gamma=0.99` (3.3 s) vs Dreamer's `0.997` (11.1 s); at a 525-step catch that is a **40× difference** in the discounted catch reward | `gamma=0.997`; then also `n_steps=2560` so a 2500-step episode fits one rollout | 0% @ 28.2 m; 1% @ 23.7 m | **refuted** — arithmetically real, empirically irrelevant while the policy never comes within reach |
| 10 | Not enough exploration pressure | `ent_coef=0.01` | action change unmoved (0.0012), capture 1% | **refuted** |
| 11 | Exploration is the wrong *kind* (temporally uncorrelated) | gSDE, `sde_sample_freq=4` | action change **0.067** (60×, the only intervention ever to move it) but **80% crashes**, min_dist unchanged, returns to −20,000 | **refuted in any useful sense** |

### The invariant that survived all six

`mean_action_change` (L2 change of the deterministic action between steps):

| | value |
|---|---|
| DreamerV3 | **0.80** at **0.00 crash rate** |
| PPO baseline 2M | 0.020–0.027 |
| PPO on v1 | 0.0024 |
| PPO, 5 m radius | 0.0011 |
| PPO, `gamma=0.997` | 0.0007 |
| PPO, gSDE | 0.067 — at 80% crashes |

PPO converges to a **near-constant action** — an open-loop straight-line drift, not a closed-loop
steering law. Dreamer sustains 12× gSDE's action variation with *zero* instability, so the
discriminating variable is not how much the command varies but **whether the variation is
purposeful**. Dreamer computes the steering law by differentiating imagined rollouts through a
learned model; PPO must find it by sampling, and in this env sampling yields either no motion
(white noise under PID damping) or uncontrolled motion (gSDE).

---

## Phase 3 — making PPO actually work (separately-labelled result)

Mandate: ≥30% capture; task/reward may change **as a labelled separate result**; the Phase-1 fair
comparison stays untouched. The closing-speed and proximity terms are applied to the **training
env only** — eval always scores the true task reward, so `eval.csv` stays comparable.

### Cumulative stack, 1M steps each

| # | Recipe (each adds one thing) | Task | capture | min_dist | crash |
|---|---|---|---|---|---|
| 12 | VecNormalize (obs + reward) | **unchanged** | 1% | 31 m | **97%** |
| 13 | + action repeat 4 (×2 seeds) | **unchanged** | 0% | 16–24 m | **0–7%** |
| 14 | + near spawn (15 m vs 55 m) | changed | 1% | 25 m | 9% |
| 15 | **+ closing-speed reward** `coef·dot(v, û_target)` (×2 seeds) | changed | **13–15%** | **4.6–6.3 m** | 0–6% |
| 16 | same recipe, **3M** steps (×2 seeds) | changed | 9–13% | 3.5–8.2 m | 0–15% |
| 17 | + catch radius 3 m in training | changed | **20% peak**, 7% final | 10.7 m | 16% |

**Readings.**
- VecNormalize + action repeat cured the *crashes* (97% → 0–7%) but taught nothing about catching.
  Standard hyperparameter hygiene was not the problem.
- Only **directly rewarding the steering law** worked. min_distance 30 m → 4.6 m; PPO genuinely
  pursues for the first time. This is the cleanest statement of the difference between the two
  algorithms available in this campaign: **a world model substitutes for hand-designed reward.**
- Tripling the budget to 3M did **not** help (9–13% vs 13–15% at 1M; seed 2 degraded 9% → 3%).
  What looked like a still-rising curve at 1M was a plateau around 10–15% with oscillation. Kills
  "it just needs more steps".
- The radius-3 curriculum gave the highest peak (20%) but 7% at the end — the policy oscillates
  rather than converging, the same "never trust the last checkpoint" pattern E1 recorded for
  Dreamer.
- Common pattern across all three: `min_distance` falls reliably to 3.5–8 m, `capture_rate` stalls.
  PPO learned to **home**, not to close the final 1.2 m on a 2 m/s target. Pushing harder on
  closing speed raises crashes (15–23%).

### Terminal-gradient hypothesis

Diagnosis: the env's `reward_shaping` is **linear** in distance (`drone_chase_env.py:193`,
coefficient 1.0 in every config we ever trained on), so 5 m → 1.2 m pays exactly as much as
50 m → 46.2 m. The final metres carry no extra gradient — precisely where every recipe stalls.

Three alternatives were considered. Gradient magnitudes, computed not assumed:

| d (m) | `exp(−d/1)`, c=50 | `−ln(d+0.5)`, α=25 | Gaussian `exp(−d²/2·2.5²)` |
|---|---|---|---|
| 50 | 0.000 | **0.495** | 0.000 |
| 10 | 0.002 | **2.381** | 0.027 |
| 3 | 2.489 | 7.143 | **11.682** ← peak |
| 1.2 | 15.060 | 14.706 | 8.555 ↓ |
| 0 | 50.000 | 50.000 | **0.000** ↓ |

- **Gaussian kernel: rejected.** Its derivative `−(d/σ²)exp(·)` **vanishes at d=0**, so it peaks at
  d=σ and leaves the final metres flat — the opposite of what the stall needs. Also, as a per-step
  bonus it needs `w·T_remaining < R_capture` → `w < 0.15`, and at w=0.15 hovering at 1.3 m for
  2500 steps earns 328 > 300, i.e. hovering wins. Negative margin.
- **`k(d_{t−1} − d_t)` progress shaping: already implemented** — it *is* `reward_shaping: 1.0`,
  active in all 20+ runs. Its linearity is the diagnosed problem, so it cannot be the fix.
- **Log-distance: best of the three**, and improved here by applying it as a **potential**
  (`r += γΦ(s′) − Φ(s)`) rather than a raw per-step penalty, which keeps Ng et al. (1999)
  policy-invariance *and* multi-scale gradient.

All proximity terms are implemented potential-based for exactly this reason: a flat proximity
bonus can be farmed by hovering; a potential telescopes and provably cannot.

### In flight (as of this entry)

| run | form | status |
|---|---|---|
| `p_c50_s3`, `p_c50_s1`, `p_c200_s3`, `p_c200_s1` | exp potential, 2×2 grid over coef × scale | 600–700k of 1M — best **11%** (c200_s1), others 3–4%, **crash 11–47%** |
| `log_a25_r3` | log potential + radius-3 curriculum | 100k of 1M — 0% on real v3, too early |

Early read on the grid: `c200_s1` reached 11% at 600k where the closing-speed baseline was at 0%,
so a steep narrow potential does accelerate catch onset (~2× in steps) — but crash rates rose to
39–47% on two arms, the same destabilisation mechanism as gSDE in milder form. Record still
**20%** (`e6_radius3`); 30% not yet reached.

---

## Standing lessons

1. **Measure before concluding.** Four of my own stated diagnoses were refuted by the next
   experiment: rare-event bootstrapping (killed by the radius ablation), discount horizon (killed
   by `gamma=0.997`), exploration correlation (killed by gSDE), and "4 parallel runs saturate the
   CPU" (killed by measuring 50% idle — load average counts IPC-blocked processes, which
   `SubprocVecEnv` produces constantly; the real constraint was RAM).
2. **Verify a config diff through the dataclass, not the YAML.** Every curriculum config here was
   checked field-by-field via `EnvConfig` to prove exactly one knob changed.
3. **Keep the shaping potential-based.** It is the difference between a term that cannot be farmed
   and one whose safe weight has a negative margin.
4. **Orchestration logs do not belong in `/tmp`.** macOS wipes it; one overnight log was lost that
   way. They now live under `results/ppo_vs_dreamer/orchestration/` and `.../logs/`.
5. **`pgrep -f <script>` matches the monitoring script itself**, because its own command line
   contains the pattern. Use `train_ppo[.]py` to avoid self-matching; a monitor that waits on its
   own existence never exits.

## Open

- Does the log potential beat the exp potential? (in flight)
- 30% still unreached; best is 20% and unstable.
- **SAC remains the single most valuable untested comparison.** It is off-policy (rare events get
  replayed rather than discarded) and learns a bootstrapped Q-function, i.e. a different
  credit-assignment mechanism rather than another knob on PPO. Until it is run, the honest scope
  of E6 is "model-based beats *on-policy* model-free here".
- The reward was co-evolved with DreamerV3 across E1–E5 (every term patches a specific Dreamer
  failure). PPO got that artifact with zero iterations of its own. The v1 ablation shows this is
  not decisive, but it remains a limit on generality.
