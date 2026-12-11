# Journal — chase through a pillar field

Format: one line per decision, with the evidence path.

## 2026-12-04 — obstacle generator built and audited; env untouched

- Audited the EXISTING obstacle generator (`_generate_obstacles`, identical in
  `drone_chase_env.py` and `drone_inspection_env.py`) and found it unusable:
  `z ~ U(1, dome/2)` floats cubes up to 250 m in a 500 m dome; no clearance from
  the pursuer spawn, the target's waypoints or its route; no mutual overlap
  check; no connectivity. At `chase_pursuit_big_v3` scale, 8 boxes of 1–3 m cover
  0.016% of the dome — a pursuer sweeping ~40 m meets one under 1% of the time.
  Evidence: `envs/tasks/drone_chase_env.py:294`.
- Every chase and target config in the repo sets `num_obstacles: 0`, so no
  historical result consumes obstacle RNG draws. The new generator therefore
  takes a dedicated stream and no past run's reproducibility is disturbed.
  Evidence: `grep num_obstacles configs/target/*.yaml`.
- Built `envs/obstacles/` (geometry + pillar generator) and
  `scripts/{test_obstacle_geometry,check_obstacles,plot_obstacle_field}.py`.
  L0 PASS, L1 PASS 9/9 gates, L2 PASS. **No file under `envs/tasks/`,
  `envs/backends/` or `envs/core/` was modified** — the generator is standalone
  and nothing imports it yet.
- FOUR measurement defects found in my own audit before any of its numbers were
  believed. Recorded because each would have silently validated a bad field:
  1. `path_clearance_p5` gated at >= 2.0 m could never pass: clearance along the
     A* shortest path is pinned to the inflation radius it ran with. Replaced
     with `corridor_radius`, a max-min (widest-path) search, verified against
     closed-room geometry with doorways of known width.
  2. `detour_median` of 1.068 was **pure grid artefact** — an 8-connected grid
     overestimates Euclidean length by up to 8.24% (octile metric), the same
     order as the effect. Normalising against the octile distance between the
     snapped endpoints drops the true median to 1.000.
  3. Normalising against a *separately computed* obstacle-free A* was still
     wrong: obstacles change the grid's bounding box and therefore its snapping,
     which produced detour ratios below 1.0 (seed 4). Only the analytic octile
     reference on the same grid cancels both biases.
  4. With the bias removed, detour ratio turned out to be the wrong difficulty
     metric entirely: on an 8-connected grid the free-space geodesic is
     degenerate, so an isolated pillar is routed around at zero cost. Bite is now
     gated on `los_blocked_frac` and detour is kept only as an anti-maze upper
     bound. A sparse pillar field can be genuinely hard while lengthening no path
     at all — the cost of failing to avoid is −1000, not three extra metres.
- F1 (no altitude ceiling: climb over everything) was **measured and refuted at
  this density**, not argued: overfly path ratio median 1.283 vs lateral 1.000,
  cheaper on 0.0% of seeds. It is retained as a gate because it becomes real as
  density rises — the gate itself is what will say when a ceiling term is needed.
- L2 caught two defects no metric did: (a) the target's route leaves an
  origin-centred field within seconds, so obstacles only mattered during the
  opening — fixed with route-corridor flanking; (b) route legs run 100–250 m
  while a ~17 s chase covers ~35 m, so flanking whole legs wasted most pillars —
  fixed with `route_span`.
- OPEN, unresolved, blocking the design: **F2 — `yaw_rate` is hardwired to 0.0**
  (`envs/backends/pyflyt_backend.py:230`) while the depth camera is rigidly
  attached to the airframe's +X axis (`get_depth_image`). The drone translates
  omnidirectionally in the ground frame but never rotates, so the camera points
  at a fixed world heading rather than where the drone is flying. At 90° FOV an
  obstacle on the flight path is in frame roughly a quarter of the time. Depth
  perception cannot support avoidance until this is addressed. Proposed as a
  `yaw_mode` knob (fixed | velocity | target) defaulting to `fixed` so no
  historical path changes, with L6 measuring which mode gets the obstacle into
  frame before it is unavoidable.
- HUMAN REVIEW NEEDED before L3: wiring this into `envs/` is a constitution §2
  change. Nothing launched, no budget authorized.

## 2026-12-04 (later) — architecture corrected to fully additive; L3 and L6 pass

- Review question "это ж будет абсолютно новое среду?" rejected the knobs-on-
  existing-files proposal in `proposed-env-diff.md`. Rebuilt as a new class at
  every layer — `ObstacleEnvConfig`, `PyFlytObstacleBackend`,
  `DroneObstacleChaseEnv` — with **zero modifications to any existing file**.
  Rationale and the three techniques that made it possible: `env-architecture.md`.
- L3 PASS (`scripts/check_obstacle_sim.py`, 12 episodes): no episode starts in
  collision; every pillar's real PyBullet AABB rests on the ground (worst
  |base z| = 0.000 m); extents match the generator; contacts are detected and
  correctly attributed — diving reports `ground`, flying into a pillar reports
  `pillar` on the first attempt.
- L6 preview PASS, and it settles F2 with a number: flying a constant heading,
  mean |yaw - course| is **90.0 deg with `yaw_mode: fixed`** (which reproduces
  the stock backend exactly) and **13.4 deg with `yaw_mode: velocity`**. A 90 deg
  FOV covers the flight path in the second case and not in the first. The depth
  camera choice is only coherent with `yaw_mode: velocity`.
- `configs/target/chase_pillars_l1.yaml` written: chase_pursuit_big_v3 verbatim
  plus the audited field, depth on, yaw_mode velocity, ceiling deliberately OFF
  because overfly_cheaper_frac measures 0.0% at this density.
- NOT done, and blocking any launch: L4 (target route integrity under a passive
  pursuer) and L5 (the scripted bracket). No sheeprl env/exp config written yet,
  so nothing is launchable. No budget authorized.

## 2026-12-04 (close) — L1 confirmed at 1000 seeds

- L1 PASS at 1000 seeds, 9/9 gates, 110 s: **zero hard-invariant violations
  across 20 000 placed pillars**. Sight-line to the target blocked on 57.3% of
  episodes; widest corridor p5 4.63 m and worst-case 3.72 m against a 0.45 m
  airframe; overflying the field cheaper than going around it on 0.0% of seeds
  (overfly path ratio median 1.341 vs lateral 1.000). Artifact:
  `evals/l1_audit_1000seeds.json`, contact sheet `evals/l2_contact_sheet.png`.
- Density sweep recorded a useful ceiling on the design: at `pillar_count: 30`
  with `route_fraction: 0.60` the generator needs 2949 attempts per episode and
  still places only 25 of 30 pillars — **92.5% of seeds short**. The
  `shortfall_seed_frac <= 0.05` gate fails that cell, which is the intended
  behaviour: an over-constrained field is reported, never silently thinned.
  The practical density ceiling for this clearance set is around
  `count 30 / route_fraction 0.35` (0% shortfall, 66% blocked sight-lines).
- Honest limit of the L1 audit, recorded so the table is not over-read:
  `los_blocked_frac` is measured on the INITIAL pursuit lane only, so it cannot
  see the value of route flanking, which acts during the chase. That is an L4/L5
  measurement, not an L1 one — `route_fraction` 0 vs 0.35 looks almost identical
  here and should not be concluded to be useless on that basis.

## 2026-12-04 (L4) — target controller defect found; route integrity now holds

- L4 FAILED on its first run: the target drone contacted a pillar in 1 of 4
  episodes, with flown clearance down to 0.28 m against the 3.00 m the L1
  invariant guarantees. Control error was eating 2.72 m of a 3.00 m corridor.
- Root cause is in the EXISTING, unmodified task.
  `DroneChaseEnv._target_command` caps the target's velocity with
  `np.clip(cmd, -cap, cap)`, which bounds each AXIS independently. With two or
  three axes saturated the commanded vector's magnitude reaches `cap*sqrt(3)`
  and its direction swings toward the diagonal instead of the waypoint, so the
  target flies a staircase rather than its planned route.
- Measured on the UNMODIFIED `DroneChaseEnv` and UNMODIFIED
  `chase_pursuit_big_v3.yaml`, 20 seeds: target speed **2.78 m/s mean, 2.91
  median, 3.43 m/s peak**, against the **2.00 m/s** that config's own comment
  documents and that AGENTS.md repeats ("achievable speeds ~5 m/s pursuer /
  ~2 m/s target"). Deviation from the planned leg: median 3.2 m, p95 9.6 m,
  max 12.9 m.
- What this does and does not touch. E5's 99.3% is a measured outcome on the
  real environment and stands. What is wrong is the stated *margin*: the config
  argues the pursuer is "~1.5x faster IN PRACTICE" at ~3.1 m/s against ~2.0;
  the real ratio is about 1.1, near parity. The solved task was HARDER than
  documented, not easier. The suitability figures quoted in the same comment
  ("cap 0.40 -> scripted 70%, cap 0.50 -> 25%") were measured, so they stand as
  measurements, but the speed reasoning attached to them does not.
  **AGENTS.md and chase_pursuit_big_v3.yaml both need correcting; that is a
  human edit and has not been made.**
- Fix for this campaign is additive and opt-in: `target_velocity_cap_mode`
  (`axis` = parent behaviour, the default; `magnitude` = scale the vector).
  `chase_pillars_l1.yaml` sets `magnitude`, because a route-clearance invariant
  defined against the planned polyline is meaningless if the target does not fly
  it. This is a deliberate difference from chase_pursuit_big_v3 and a confound
  against E5; it needs its own control arm alongside the yaw one.
- L4 PASS, 100 episodes x 900 steps: zero pillar contacts, zero ground
  contacts, flown clearance min 2.81 m against the planned 3.00 m — control
  error now eats 0.19 m instead of 2.72 m.
- LIMITATION of that run, recorded rather than glossed: `waypoints_reached` was
  0.0, so over 900 steps the target never reached a waypoint and **the corner
  transitions were never exercised** — which is exactly where overshoot is
  largest. A 40-episode run at the full 2500-step episode length is running to
  cover them.

## 2026-12-04 (L4 corners, L5) — the ladder is clear to GPU

- L4 corner run PASS, 40 episodes at the full 2500-step episode length:
  zero pillar contacts, zero ground contacts, flown clearance min 2.88 m
  against the planned 3.00 m. `waypoints_reached` 0.4 per episode, so corner
  transitions WERE exercised this time — but thinly, roughly 16 transitions
  across 40 episodes. Corners are covered, not stress-tested.
- L5 PASS, 200 episodes per arm, three arms differing only in field and
  controller:

  | arm | success | pillar crash | ground crash | catch |
  |---|---|---|---|---|
  | naive pursuit, no pillars | 95.0% | 0.0% | 5.0% | 443 steps |
  | naive pursuit, pillars | 41.0% | 56.0% | 3.0% | 403 steps |
  | crude avoider, pillars | 73.5% | 24.5% | 2.0% | 510 steps |

  Gates: naive drops **54.0 points** (>= 10), avoider holds **73.5%** (>= 60),
  avoidance recovers **32.5 points** over blind pursuit (>= 10). The field bites
  hard, and a deliberately dumb potential-field script can still fly it.
- The bracket fixes what a learned number will be allowed to mean. Written here
  BEFORE any training exists:
  - below 41% — worse than ignoring the obstacles entirely;
  - 41-73.5% — learned something, still beaten by a crude script;
  - 73.5-95% — beats the crude avoider; the interesting band;
  - about 95% — matches open-air pursuit despite the field.
- Note the avoider reads pillar geometry from an ORACLE and still crashes into
  a pillar on 24.5% of episodes. So the bar for the learned policy is not "beat
  a good controller" but "beat a bad controller that can see perfectly" — and
  the 21.5-point gap between the avoider and the no-pillar ceiling is the room
  the experiment is actually asking about.
- The 95% open-air reference is measured on THIS config (magnitude-capped
  target, yaw_mode velocity), not on chase_pursuit_big_v3, so it is the correct
  reference for this campaign and must not be compared directly with the 98.9%
  scripted figure from the E5 head-to-head.
- Ladder status: L0-L6 preview all PASS. Remaining before any launch is the
  human review of the new `envs/` code, the sheeprl env/exp configs, and budget
  authorization. Still nothing launched.

## 2026-12-04 (L6) — the camera delivers; one hypothesis died on the way

- Characterised the depth observation before trusting any extractor built on
  it, and found the camera sees the drone's own airframe. It sits at the body
  origin and `primitive_drone` spans ~45 cm, so its arms render at the 0.10 m
  near plane — 1.5% of pixels in two fixed blobs sitting across the horizon
  band where obstacles appear. With the 9 cm `cf2x` of the earlier vision work
  the body falls inside the near plane and is invisible (measured: min depth
  2.34 m, 0.0% of pixels under 0.5 m), which is why this never surfaced before.
  Decision: do NOT move the camera. Real drones do see their own props in a
  wide FOV, and moving it would be a deviation from the stock backend made for
  the convenience of my own extractor. Returns under 0.6 m are dropped instead
  and the self-occlusion is documented as a property of the observation.
- Also measured: the horizon moves by tens of rows as the airframe pitches to
  accelerate, so a fixed band of image rows is not a usable proxy for "ahead".
  `envs/obstacles/depth_sense.py` reconstructs every pixel into world space and
  filters by actual altitude instead. Validated against true pillar geometry on
  480 samples: median miss 0.49 m, 85.8% of reconstructed points within 1.5 m
  of a real pillar surface.
- L6 PASS, 200 episodes per arm. The camera carries the task:

  | arm | success | pillar crash |
  |---|---|---|
  | naive pursuit, no pillars | 95.0% | 0.0% |
  | naive pursuit, pillars | 41.0% | 56.0% |
  | oracle avoider (centre repulsion) | 73.5% | 24.5% |
  | oracle avoider (surface repulsion) | 71.0% | 26.5% |
  | DEPTH avoider | **81.0%** | **14.0%** |

  Sensing horizon: median 29.8 m, p90 42.4 m, against a 14 m controller
  reaction radius. The "is it seen in time" question closes with wide margin.
- The depth arm BEATING the oracle arm falsifies how this campaign framed the
  oracle: it was called the "perfect information upper bound" in spec.md and it
  is nothing of the sort — it is just another crude controller.
- A hypothesis for why was formed, TESTED, and REJECTED: that steering away
  from a box's centre rather than its nearest surface is the wrong geometry
  near a wide pillar's edge. The surface-repulsion arm scored 71.0%, i.e. no
  better than centre repulsion and within noise slightly worse. The explanation
  is wrong and is recorded as wrong.
  Remaining candidate, UNTESTED: the depth scan has 48 angular bins, so a wide
  near pillar contributes many bins and the aggregate push scales with its
  apparent angular size, whereas the oracle emits one vector per pillar however
  widely it blocks the path.
- Evidence caveat: 81.0% vs 73.5% on 200 episodes is about 2x the ±3-4% noise
  floor (gotcha 13). The second 5-arm run reproduced 81.0% EXACTLY, but on the
  same seed bank, so that is determinism and not a second sample. A run on a
  fresh seed bank (base 95000) is in flight before the gap is leaned on.
- Consequence for the campaign regardless of mechanism: the floor of the
  interpretation band is the BEST scripted arm, so it is 81%, not 73.5%. The
  band for DreamerV3 is 81-95%, narrower than spec.md states. Correcting the
  spec is a human edit between sessions (constitution §3) and has NOT been made.

## 2026-12-11 — plumbing verified, numbers made durable

- `2026-12-11T07:50:00Z` L7 / CPU SANITY PASS (the sheeprl smoke run launched 4 Dec finished; the session ended before its result was read). `exp=drone_obstacle_chase algo.total_steps=800 algo.learning_starts=200 env.num_envs=1`, run dir `logs/runs/dreamer_v3/DroneObstacleChase-sheeprl-v0/2026-12-04_21-08-39_..._42/version_0`. **20 scalar tags with live values** and two checkpoints on disk (`ckpt_400_0.ckpt`, `ckpt_800_0.ckpt`). The discriminating observation is E17's: a run that dies in the first gradient step writes tfevents containing only `hp_metric`, and this one carries `Loss/world_model_loss` 41.45, `Loss/observation_loss` 38.02 (so the depth CNN encoder/decoder is actually wired, not silently dropped), `Loss/policy_loss` 0.598, `State/kl` 4.27, `Rewards/rew_avg` -1249.4, `Params/replay_ratio` 0.751. Throughput `Time/sps_train` **0.36** and `sps_env_interaction` 258 -- i.e. the world-model gradient step is the bottleneck by ~700x, as expected on CPU and consistent with E14's measurement on the state-only model. **This verifies the factory, the Hydra config, the Dict-obs plumbing and the checkpoint path end to end. It is NOT evidence about learning** (constitution 1.7) and no number from it may be quoted.
- `2026-12-11T07:50:00Z` PINNED ENVIRONMENT for this campaign, measured not remembered. python 3.11.18, torch **2.5.1**, sheeprl 0.5.7, stable-baselines3 2.9.2, numpy 1.26.4, gymnasium 0.29.1, pybullet API 202010061, macOS 26.6 arm64 (local CPU). **NOTE FOR A HUMAN: spec.md Block 3 is still empty and I did not fill it** -- spec.md is human-amendable only (constitution 3.3), so these values are recorded here for a human to paste in. The reason Block 3 exists is E17: torch 2.5.1 is exactly the version on which `fabric.precision=16-mixed` dies with `NotImplementedError: Gradient clipping is not implemented for optimizers handling the unscaling`, so **any GPU run in this campaign must use `bf16-mixed`** (Ampere+). The CPU smoke above never touches that path.
- `2026-12-11T07:55:00Z` ARTIFACT LOST AND RE-RUN, disclosed rather than patched over. The 5-arm bracket confirmation on the independent seed bank (base 95000, 200 episodes/arm) ran on 4 Dec in a background job whose output went to the session scratchpad; the session ended, the scratchpad was cleared, and **its numbers were quoted to the human with no artifact behind them** (naive-no-pillars 95.5 / naive-pillars 43.5 / oracle 79.0 / oracle-surface 70.0 / depth 84.0). Those numbers are therefore L0 hearsay until regenerated. Re-launched today with `--json experiments/campaigns/2026-12-chase-obstacles/evals/l6_scripted_bracket_confirm_95000.json` so the artifact lands inside the campaign dir, which is tracked, instead of in a temp directory. Process lesson, already written down once in the realistic-noise journal and repeated by me today: a `nohup ... &` inside a managed background call gets its process group reaped -- the first re-launch attempt died instantly for exactly that reason.
- `2026-12-11T08:15:00Z` CONFIRMATION RE-RUN COMPLETE and it reproduces the lost run EXACTLY: naive/no-pillars **95.5%**, naive/pillars **43.5%** (pillar-crash 53.5%), oracle avoider **79.0%**, oracle-surface **70.0%**, DEPTH **84.0%** (pillar-crash 15.0%, sensing horizon median 30.4 m / p90 42.7 m). Same five numbers I quoted on 4 Dec, to the tenth of a point. That exactness is expected and is itself a check -- the arms are deterministic controllers on a fixed seed bank, so a mismatch would have meant the env changed under them. All four L5/L6 gates PASS (naive_drop 52 pts >= 10, avoid_success 0.79 >= 0.6, avoid_beats_naive 35.5 >= 10, depth_beats_naive 40.5 >= 10). Artifact: `evals/l6_scripted_bracket_confirm_95000.json`, 461 s local CPU, $0.
- `2026-12-11T08:15:00Z` READING, unchanged from 4 Dec and stated with its limit. The BRACKET is solid across two independent seed banks: the ceiling (95.0 / 95.5) and the blind arm (41.0 / 43.5) barely move, so "the field collapses blind pursuit from ~95% to ~42%" is a reliable statement about the task. The DEPTH-vs-ORACLE gap is NOT: the oracle arm itself moved 5.5 points between banks (73.5 -> 79.0), which is LARGER than the gap it is being compared against (5.0-7.5). Direction is consistent 2 of 2 banks, magnitude is not established at 200 episodes. Correct phrasing: depth is not worse than the oracle and probably slightly better, by an unmeasured amount. The surface-repulsion hypothesis stays rejected on both banks (71.0 / 70.0, i.e. below centre-repulsion both times).
- `2026-12-11T08:15:00Z` SPEC CONSEQUENCE for a human, not actioned by me: spec.md's interpretation band floor is written as 73.5% and should be the best scripted arm, which is now **81-84%** across two banks. That makes the window for DreamerV3 roughly **82-95%** -- narrower than the spec says. Criteria are human-amendable only (constitution 3.3) so the spec is untouched; this line is the record that it is wrong.
