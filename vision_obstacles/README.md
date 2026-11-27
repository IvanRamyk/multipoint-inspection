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

## Result (filled in the morning)

_pending — `analyze.py` writes the number and `results/vision_vs_blind.png`._

Reporting rule, same as the campaign: **mean over seeds, never a single best
run.** DreamerV3 (a world model that could in principle imagine the layout and
plan) needs a GPU and is out of scope for a CPU night — the PPO blind-vs-vision
gap is the thing this night can actually answer.
