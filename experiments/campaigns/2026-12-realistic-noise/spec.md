# Campaign: realistic range-dependent sensor noise, and what a Kalman filter does to the result

Written 2026-12-03, **before any cell of this campaign was run.** Authorized by the human for this
session, who asked for exactly this experiment and left it to run unattended.

## Why

Every noise number in this project (E12, E12c, E12d, E12e, E12f) was measured with **additive
i.i.d. Gaussian noise of constant σ, isotropic in Cartesian coordinates, independent of range**.
No sensor behaves that way. A real relative-position estimate degrades with range, and it degrades
*anisotropically*: for vision the error along the line of sight grows ~R², while the cross-range
error grows ~R; for radar it is the other way round (range good, bearing ∝ R).

That matters for this task specifically, because **range is not a nuisance parameter here — it is
the state the policy is driving to zero.** Under constant σ the observation is equally corrupt at
38 m and at 1.2 m. Under a physical model the error is huge when the target is far (where precision
does not matter) and small when the pursuer is close (where the catch is decided). So the published
σ₅₀ curve may be measuring a regime that cannot happen on a real airframe.

Two questions, and both are answerable with evals alone — no training, no GPU, no spend:

1. **Does the claim-4 story survive a physically realistic noise model?** The published effect is a
   ×1.2 horizontal shift in σ₅₀ between DreamerV3 and PPO, with PPO+LSTM beating both (E12d/E12f).
   Under range-modulated anisotropic noise, is there any effect left to rank arms by?
2. **Does a Kalman filter erase whatever is left?** Nobody deploys a raw sensor into a controller.
   The real question a reviewer asks is not "which policy tolerates raw noise" but "once you put
   the filter every real system has in front of it, does the choice of policy still matter?" A KF
   is the honest zero-machinery control for a *deployed* interceptor, one step beyond E12c's EMA.

A clean null is a success here. "With a realistic sensor model and a standard filter, noise
robustness does not discriminate between these methods" is a publishable sentence and it retires
an axis the campaign has already spent four entries on.

## Ground rules

- Budget: **$0.** Every cell is a local CPU eval of an existing checkpoint. Nothing provisions an
  instance, so the external guard is not running and cannot be needed. `VAST_API_KEY` is present in
  `.env` but this campaign does not use it.
- Concurrency: ≤5 local eval processes (RAM-bound on the 14-core box).
- Task: `chase`, env config `configs/target/chase_pursuit_big_v3.yaml`, unchanged. Catch radius
  **1.2 m**, spawn ~38 m mean, `max_episode_steps` 2500 (83 s), 30 Hz.
- **No training. No env code changes.** `envs/` is untouched; all new code is new files under
  `scripts/` (see "Deviation" below).
- Evaluation: the shared harness (`scripts/ppo_vs_dreamer/eval_common.py`) — its outcome taxonomy
  and `capture_rate` denominator, unmodified, so these cells are comparable with every earlier
  entry. Deterministic/greedy policies throughout.
- Seed bank: **base 990000**, fresh — never used by any earlier campaign cell (E11 used 777000,
  the harness default is 100000, the robustness sweeps used those two). Same episode seeds across
  every arm and every noise model, so all cells share start geometry.
- Reporting: mean over seeds per arm, never the best cell. Noise floor is ±3–4% at 100 episodes.

## Noise models (precommitted parameterisation, sourced before the first run)

σ is in metres, R is the **true** range to the target, decomposed in the sensor frame: `los` along
the line of sight, `perp` across it. Noise is generated in that frame and rotated into Cartesian,
i.e. the covariance is diagonal-in-polar, not isotropic — which is the point.

| tag | σ_los(R) | σ_perp(R) | p | stands for |
|---|---|---|---|---|
| `clean` | 0 | 0 | — | baseline |
| `vision` | 0.02 + 0.004·R² | 0.005 + 0.0015·R | 2 | **headline.** Stereo/monocular: depth error ∝ R² (σ_Z = Z²σ_d/(fB)), bearing error ∝ R. Coefficients from a RealSense-class rig (f≈424 px, B=0.05 m, σ_d≈0.08 px) |
| `vision_good` | 0.02 + 0.0005·R² | 0.005 + 0.0015·R | 2 | a better rig (B = 0.30 m), to separate "the law" from "these coefficients" |
| `radar` | 0.05 | 0.0175·R | 0/1 | robustness check with the **opposite anisotropy**: range good (~5 cm, range-independent), bearing 1° |
| `iso` | 0.05 + 0.005·R | same | 1 | isotropic linear — the control that isolates *anisotropy* from *range-dependence* |
| `const8` | 8.0 | 8.0 | 0 | **the legacy bridge.** The published σ=8 cell from E12/E12f, re-run here so this campaign's numbers can be placed against the existing curve |

Sourcing: the R² depth law and the radar range/bearing figures are sourced (Intel RealSense tuning
BKM and subpixel white paper; TI mmWave range/angle accuracy documents; Ouster/Livox lidar specs;
u-blox ZED-F9P for RTK). The R² scaling of *radar angular* error with SNR is **not** sourced beyond
σ_θ ∝ 1/√SNR, so it is deliberately **excluded** from the models above rather than guessed into
them. Noise is zero-mean Gaussian per step, i.i.d. in time: documented stereo bias (~1–2%) and
temporal correlation exist but have no sourced correlation time, so they are **out of scope and
named as such** rather than invented. Perturbed dims are the target-position dims (9,10,11) only,
plus the target-velocity dims (12,13,14) in the separately-labelled `*_v` conditions — never `all`,
which is the retracted-E12 contamination. Every cell tag carries its model and its dims.

## The filter (the second half of the question)

`kf` = a constant-velocity Kalman filter on the target's **world** position, the standard
converted-measurement approach (CMKF) for a polar-diagonal, range-dependent measurement covariance:

- State `[p_w(3), v_w(3)]`, `dt` = 1/30 s. Process noise: white-noise-acceleration
  `Q = q·[[dt³/3·I, dt²/2·I], [dt²/2·I, dt·I]]`, `q = σ_a²` with **σ_a = 2.0 m/s²** (the target
  flies a waypoint route at ~2 m/s; 1–2 m/s² is the practitioner range for a small manoeuvring
  quad). Fixed for every cell — no per-cell tuning, by design.
- Measurement `z = p_meas`, `R = Rot·diag(σ_los², σ_perp², σ_perp²)·Rotᵀ` built from the cell's own
  σ(R) model evaluated **at the predicted range**, not the measured one: evaluating it at the
  measurement correlates R with the noise and biases the estimate (Lerro & Bar-Shalom). A deployed
  system knows its own sensor model, so handing the filter the σ(R) law is realistic, and it is
  stated here so nobody reads it as an oracle.
- The filter outputs **both** filtered relative position and filtered relative **velocity** — the
  second is why a filter is not merely a smoother here: velocity differenced from two noisy
  positions has σ ≈ √2·σ_p/dt, which at `vision` σ_los(20 m) ≈ 1.6 m is tens of m/s, i.e. useless.
- It runs on world target position reconstructed as `drone_pos + rel_pos`, exactly as E12c's EMA
  control does and for the same reason: the relative vector moves because the pursuer moves, so
  smoothing it directly would lag the pursuer's own motion. Drone position and velocity (dims 0:6)
  are unperturbed in every cell, which this campaign states as an assumption rather than hiding.

## Arms

| arm | checkpoint(s) | n | what it is |
|---|---|---|---|
| `dreamer` | `logs/runs/.../2026-09-07_18-58-57_..._1/version_0/checkpoint/ckpt_308000_0.ckpt` | **1** | DreamerV3-S, the world model |
| `ppo` | `results/ppo_vs_dreamer/cap/rep1_purev3/ppo/{4,5}/checkpoints/best.zip` | 2 | PPO-MLP 141k, memoryless, E11-verified parity |
| `lstm` | `results/ppo_vs_dreamer/mem/lstm/ppo/{1,2}/checkpoints/best.zip` | 2 | PPO + LSTM — cheap temporal state, the arm that won E12d |
| `scripted` | — | — | the hand-coded lead-pursuit law: zero machinery, zero memory |

**Known limitation, stated before the runs:** the DreamerV3 arm is n=1 and its checkpoint is
`ckpt_308000` from the v2-config lineage — the campaign's 99.3% `ckpt_332000` is not on this
machine (`resume_ckpts/` is gitignored and absent from this worktree). This is the same n=1 hole
`ROADMAP.md §1` already discloses, and it bounds every DreamerV3 row here the same way. PPO seeds 1–3
of `rep1_purev3` are **unusable** for external eval: they have no VecNormalize statistics on disk
(cross-cutting lesson 11), so only seeds 4 and 5 can be scored by an external script at all.

## Precommitted branches and their readings

Written now so a surprising result cannot be re-narrated afterwards. Decisive comparison: `vision`
(headline model) at 100 episodes, confirmed at 300 on the cells that decide a branch.

**Q1 — does realistic noise discriminate between arms?**

- **(a) NULL / "the physics is benign".** Every arm stays within ~5 points of its clean score under
  `vision`. Reading: the published noise ranking is an artefact of a non-physical noise model —
  constant σ corrupts the observation exactly where the task is decided, a real sensor does the
  opposite. Claim 4 then dies a fourth time, now on physical grounds, and the σ₅₀ curve is
  retired as a measurement of something that cannot occur on an airframe.
- **(b) ORDERING PRESERVED.** `vision` hurts, and the arms rank as E12d says (lstm ≥ dreamer > ppo
  > scripted). Reading: the effect is real under realistic sensing; E12d's conclusion (temporal
  state, not the world model) carries over and gets stronger for being physical.
- **(c) ORDERING INVERTS.** Some arm that did badly under constant σ does well here (most likely
  `ppo`, which has no state to be fooled by a far-range error it should ignore). Reading: the two
  noise models are measuring different competences, and any claim about "noise robustness" has to
  name its sensor model to mean anything.

**Q2 — does the filter erase it?**

- **(d) KF CLOSES THE GAP** (all arms within the eval noise floor of each other, and of clean).
  Reading: the strongest form of the campaign's methodological finding — the last thing the world
  model was supposed to buy is purchasable for ~60 lines of filter that every real system already
  has. This is the branch I expect, and it is pre-registered as such.
- **(e) KF HELPS EVERYONE EQUALLY, gap survives.** Reading: the gap is not a filtering gap. That
  would be the first positive evidence for a mechanism beyond filtering, and it is the only
  outcome here that would *revive* claim 4.
- **(f) KF HELPS THE WEAK ARMS MOST** (scripted/ppo recover, dreamer/lstm gain little). Reading:
  consistent with the arms that already have internal temporal state having nothing left to gain —
  i.e. they were already doing, worse, what the KF does well.
- **(g) KF HURTS** an arm relative to raw (possible: a filter adds lag, and these policies were
  trained on unfiltered observations — a distribution shift). Reading: must be reported as a
  limitation of evaluating trained-on-clean policies behind a filter they never saw, **not** as
  evidence about filtering. `clean+kf` control cells exist precisely to measure this lag cost.

## Gates (precommitted, not editable)

These are reporting gates, not pass/fail on a method — this campaign cannot "fail".

1. Every cell: ≥100 episodes, same seed bank (990000), same env config, outcome taxonomy from the
   shared harness. A cell that deviates is void.
2. No arm comparison is quoted from a single seed where 2 are available; `ppo` and `lstm` are
   reported as mean over their 2 seeds with both values shown.
3. The decisive branch choice (Q1/Q2) is confirmed at **300 episodes** on the cells that decide it,
   because a 100-episode difference below ~8 points is inside the noise floor and cannot select a
   branch.
4. `dreamer` rows are labelled **n=1** everywhere they appear.
5. `const8` must reproduce the published E12f σ=8 ordering within the noise floor. If it does not,
   something in this harness differs from the published one and **no other cell in this campaign
   may be interpreted** until that is explained. This is the campaign's own integrity check.
6. Behaviour evidence alongside the rate: `min_distance_mean` (arrives-and-misses vs never-arrives)
   and `mean_action_change` (closed-loop steering vs open-loop drift) are reported for every cell,
   per the diagnostic pair this campaign family uses.

## Deviation from the standard flow

The constitution requires a human checkpoint for changes under `scripts/`. The human explicitly
asked for this experiment, including the noise models and the Kalman filter, and left it running
unattended. The deviation is minimised and recorded: **all new code is in new files**
(`scripts/noise_models.py`, `scripts/kalman.py`, `scripts/eval_realistic_noise.py`), no existing
measurement code is edited, `envs/` and `tools/` are untouched, and the shared eval harness is
imported rather than reimplemented so the outcome definitions cannot drift. `tools/launch_run.py`
cannot register eval-only cells, so runs are registered directly through `tools/_state.py`.

## Non-goals

- No training, no retraining of any arm under noise. Every number here prices **headroom of
  policies trained clean**, not a deployed system — the same caveat E12d carries.
- No noise on the pursuer's own state (dims 0:6). A real IMU/GPS has error too; adding it would
  confound the measurement with a second, independent sensor model.
- No tuning of the KF per cell, per arm, or per noise model. One fixed σ_a for all.
- No modelling of bias, temporal correlation, dropout or heavy tails. Documented to exist, no
  sourced parameters, therefore out of scope and named rather than guessed.
