# Obstacles + vision — an overnight "for luck" experiment

Separate branch (`obstacles-vision`), separate worktree, so the presentation
idea (state-only PPO-vs-DreamerV3) is never touched. Everything here is new.

## The question

The whole campaign is state-only: the policy is handed the target's exact
relative position, so there is nothing to *see*. This asks a narrow follow-up:
**if we add obstacles the policy must fly around, does a depth camera earn its
keep?**

## The task

`configs/target/chase_vision_obstacles.yaml` — the working chase task plus:

- **14 corridor pillars** (tall, grounded, 10–22 m) placed in a band alongside
  the target's route, over only the opening stretch the chase actually flies.
  The target is obstacle-blind (a P-controller to its next waypoint), so pillars
  are kept clear of its route; the corner-cutting pursuer meets them. Asymmetric
  by construction: obstacles hinder the chaser, not the chased.
- **Full target coordinates stay in the state** — the drone always knows *where*
  the target is. Pillars are **not** in the state. So the depth camera is the
  only way to perceive them.
- **Camera aimed at the target** (`camera_aim_target`), because mode-6 yaw is
  pinned near 0 and the body-forward camera would stare at world +x forever.
  A pillar between the drone and the target lands in frame.

## The two arms (same task, same reward, same recipe — one variable)

| arm | observation | can it see pillars? |
|---|---|---|
| **blind** | state only (15-dim) | no |
| **vision** | state + 64×64 depth (CNN) | yes |

Blind scripted pursuit on this task is the ceiling to beat, measured in
`calibrate_density.py`:

```
pillars  capture  crash  timeout
   0       95%      0%      5%
  14       70%     30%      0%     <- the task we train on
  25       45%     55%      0%
```

So there is a **30-point hole** (all crashes) for vision to recover. If vision
closes most of it, obstacles+vision is worth presenting; if blind ≈ vision, the
camera is not learning to avoid pillars on this budget and it is not.

## Files

- `validate_camera.py` — confirms pillars appear in the depth image (they do:
  see `results/camera_check_seed1.png`).
- `calibrate_density.py` — the density sweep above (`results/density_calibration.txt`).
- `run_overnight.sh` — trains blind×2 + vision×2 seeds, concurrent.
- `analyze.py` — FINAL eval per seed, mean over seeds, blind vs vision verdict.

## Result

### Round 1 (collision penalty -1000) — the task collapsed, not a clean test

FINAL eval, mean over 2 seeds each:

| arm | capture | crash | per-seed capture |
|---|---|---|---|
| scripted (blind) | 70% | 30% | hand-coded |
| **blind PPO** | 21% | 49% | 8% / 33% (seed 2 still climbing at the 1.2M cutoff) |
| **vision PPO** | 7% | 42% | 7% / 8% |

Both arms finished far **below** the scripted 70%, so this is not a verdict on
vision — it is a broken task. The `-1000` collision penalty makes one crash cost
~4–7 catches, so the rational policy hovers safely instead of chasing (CLAUDE.md
gotcha #1). The tell: the **vision** policy has the *lowest* crash rates (20–30%
through training) yet ~5% capture — the camera let it avoid pillars, and it used
that to collapse into passivity rather than to catch. Blind, unable to avoid
pillars, was forced to keep moving and accidentally learned some chasing.

### Round 2 (collision penalty -150) — the clean, fair test

FINAL eval, mean over 2 seeds each (`results/vision_vs_blind_v2.png`,
`results/curves_v2.png`):

| arm | capture | crash | per-seed capture |
|---|---|---|---|
| scripted (blind) | 70% | 30% | hand-coded |
| **blind PPO** | **72%** | 26% | 69% / 74% |
| **vision PPO** | **5%** | 41% | 2% / 7% |

The softer penalty fixed the **blind** arm: it climbs cleanly to 72%, right on
the scripted ceiling (curve: 0→26→44→64→72% over 1.5M). So the obstacle task is
learnable and the reward is now sane.

The **vision** arm (same reward, same recipe, + a 64×64 depth CNN) **never
leaves the floor** — 0–7% capture across both seeds for the entire 1.5M steps.
It is not a fluke of the final eval; the whole trajectory is flat.

**Verdict: no prok from PPO on a CPU night.** Adding the depth camera does not
help — it *prevents* learning. The blind state-only policy already solves the
task (72%); the vision policy, which must learn a convolutional encoder AND a
control policy jointly from reward alone, does not get off the ground in 1.5M
CPU steps. The camera is dead weight for model-free PPO here.

### Why this is still worth knowing (and where it points)

- The **task is sound**: blind proves it is winnable and learnable, and there is
  a real **26% crash hole** blind cannot close because it cannot see the pillars.
  That hole is exactly what a working visual policy would fill.
- PPO failing from pixels is the *expected* model-free weakness: it has no way to
  learn visual features except through the reward gradient, which is slow. A
  **world model** (DreamerV3) learns its visual encoder by reconstruction —
  self-supervised, no reward needed — then plans in latent space. This
  pixels-plus-sparse-reward regime is the one place the campaign's ROADMAP (§3.2)
  predicted a world model *should* beat PPO.
- So this night did not find a second thing to present. What it built is a clean
  **GPU experiment**: same task, same blind-PPO baseline at 72%, drop in
  DreamerV3-vision and see whether it closes the crash hole PPO-vision couldn't.
  That is the honest next step, not a slide for tomorrow.

Not chased further tonight: giving PPO-vision 5–10× more steps, a frame stack, or
a pretrained encoder might rescue it, but none of that fits a CPU night, and none
of it changes the headline — model-free PPO does not learn this from pixels
cheaply.

Reporting rule, same as the campaign: **mean over seeds, never a single best
run.** DreamerV3 (a world model that could in principle imagine the layout and
plan) needs a GPU and is out of scope for a CPU night — the PPO blind-vs-vision
gap is the thing this night can actually answer.
