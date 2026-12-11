# Environment architecture — as built

> Supersedes `proposed-env-diff.md`, which proposed adding knobs to four
> existing files. That proposal was wrong and the review question that killed it
> was simply "это ж будет абсолютно новое среду?" — yes, and it can be built
> without touching anything.

## The decision

`DroneChaseEnv`, `PyFlytBackend`, `PyFlytChaseBackend` and `EnvConfig` are the
code that produced E5 (~99.3% open-air chase). Adding obstacle knobs to them
would put the project's headline result's code path inside the blast radius of
every future obstacle experiment. Instead the obstacle task is a **new class at
every layer**, and the campaign is **100% additive**: `git status` shows only
new files, not one modified line in `envs/`.

| Layer | New class | Inherits | Existing file touched |
|---|---|---|---|
| config | `ObstacleEnvConfig` | `EnvConfig` | none |
| backend | `PyFlytObstacleBackend` | `PyFlytChaseBackend` | none |
| task | `DroneObstacleChaseEnv` | `DroneChaseEnv` | none |
| field | `envs/obstacles/` | — | none |

`EnvConfig.from_yaml` does `cls(**data)`, so it is inherited correctly and
loading the subclass from YAML yields the subclass. The sheeprl env YAML binds
`wrapper._target_` to any import path, so the factory also goes in a new module
rather than into `envs/sheeprl_wrapper.py`.

## The three techniques that kept it additive

1. **Empty-list delegation.** `PyFlytChaseBackend.reset` hardcodes cubic
   `half_extents` inside a long method. Rather than duplicate that method to
   change a box's proportions, the subclass calls it with an EMPTY obstacle
   list — so the parent still builds the Aviary, both drones and the route
   markers — then spawns the pillars itself and calls
   `register_all_new_bodies()` again. Verified in PyBullet: extents and ground
   contact both match the generator.
2. **Property instead of a dataclass field.** `crash_cause` lives on the
   backend as `last_crash_cause`, not as a new field on `DroneState` — that
   dataclass is shared with the AirSim backend and every existing task. The
   base collision check already tests `planeId` and each obstacle id separately
   before collapsing them to one boolean, so the distinction was free.
3. **Hook override, not reimplementation.** `_generate_obstacles`, `step` and
   `_build_info` are overridden; `step` calls `super().step()` and only adds the
   ceiling term afterwards, so the parent's reward stays the single definition
   of the chase reward and cannot drift.

## The cost, stated plainly

Inheritance couples this task to `DroneChaseEnv`'s internals. If someone later
changes the parent's `step` or its reset ordering, this env silently inherits
it. That is a real risk and it is the price of not touching the parent at all.
It is the better trade here because the parent is a *finished, published* task
that nobody should be editing anyway — the coupling only bites if the thing we
are protecting gets modified, in which case we would want to know.

Two specific ordering assumptions the subclass relies on, worth a test if the
parent is ever edited:

- the parent's `reset` samples `self._plan` BEFORE calling
  `_generate_obstacles`, which the invariants are defined against;
- the parent's `step` calls `_build_info` after the state read, so
  `last_crash_cause` is current when info is built.

## Verification status

| L | What | Result |
|---|---|---|
| L0 | geometry predicates vs hand-computed answers | PASS, 26 checks |
| L1 | 1000-seed invariant + distribution audit | PASS, 9/9 gates |
| L2 | contact sheet | PASS (found 2 defects no metric did) |
| L3 | PyBullet: grounding, extents, clean spawn, crash attribution | **PASS** |
| L6 | camera pointing per `yaw_mode` | **PASS** — fixed 90.0 deg off course, velocity 13.4 deg |
| L4 | target route integrity, 200 passive episodes | not run |
| L5 | scripted bracket (naive must drop, avoidance-aware must hold) | not run |
| — | GPU | not authorized |

L5 remains the gate that decides whether this is a task at all.

## Still open

- `configs/sheeprl/env/drone_obstacle_chase.yaml` and the exp config are not
  written yet, nor the factory module. Nothing can be launched without them,
  which is deliberate while L4/L5 are outstanding.
- The pursuer spawns at `base_position = (0, 0, 1)`, BELOW its own 2.0 m
  `pursuer_ground_margin`. Measured incidentally: a full-speed horizontal
  command from spawn tilts the airframe into the ground in ~1.8 s. The trained
  open-air policy evidently climbs out of this immediately (E5 reports zero
  crashes), so it is not a defect, but with pillars near the spawn it deserves
  a look before L5.
