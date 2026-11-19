# Recovered: `envs/ego/` (egocentric chase variants)

Reconstructed from orphaned Python 3.11 bytecode. The source files were **never committed**
and no longer exist on disk; only `__pycache__` survived, in the
`hardcore-fermat-2af0a4` worktree. Last executed 2026-09-13..17. The companion campaigns
`2026-09-chase-polar` and `2026-09-chase-ego` (incl. their PINNED checkpoints) are also gone.

Docstrings and symbol names are byte-exact (they are stored as constants); function BODIES
are not recovered — only their structure and the names they reference.


---

## `__init__.py`

```
Egocentric-observation task variants.

Self-contained: nothing outside this package is modified, so the world-frame
envs and every result measured on them are untouched. Importing this package
registers the Gymnasium ids below (sheeprl itself instantiates
``env.wrapper._target_`` directly and does not need them).
```

**Symbols:**

- `__getattr__()`

**Observation / key string constants:**

- `Egocentric-observation task variants.

Self-contained: nothing outside this package is modified, so the world-frame
envs`
- `DroneChaseEgo-sheeprl-v0`
- `envs.ego.sheeprl_wrapper:make_drone_chase_ego_env`
- `configs/target/chase.yaml`
- `DroneChaseEgoEnv`

---

## `drone_chase_ego_env.py`

```
Egocentric-observation variant of :class:`~envs.tasks.drone_chase_env.DroneChaseEnv`.

Same task, same physics, same reward — *only the observation is
reparameterised*. Everything the policy reads is expressed relative to the
drone: translated (the drone is the origin), rotated into its yaw frame, and
additionally given as spherical (polar) coordinates.

Why: in the world-frame version the policy has to learn the map
``(absolute position, absolute target position) -> direction to fly``, and it
has to relearn it for every corner of a 500 m dome. Egocentrically the same
behaviour is one fixed map, ``bearing -> action``, which is what a pursuit law
actually is. The polar block hands the network the two quantities that pursuit
is written in — range and bearing — instead of making it infer them from a
Cartesian difference.

State layout (20,), float32::

    [ 0: 3]  target relative position, yaw frame (forward, left, up), meters
    [ 3: 8]  polar: r, sin(azimuth), cos(azimuth), sin(elevation), cos(elevation)
    [ 8:11]  own velocity, yaw frame, m/s
    [11:14]  target velocity, yaw frame, m/s
    [14:17]  wind, yaw frame
    [17]     own altitude z, world frame, meters
    [18:20]  sin(yaw), cos(yaw)

Two entries are deliberately *not* egocentric. Altitude stays absolute because
the ground is an absolute hazard — a collision terminates the episode, and the
drone cannot judge its clearance from a relative quantity. ``sin/cos yaw`` is
kept because the action is still a **world-frame** velocity (mode 6 —
see :meth:`envs.backends.pyflyt_backend.PyFlytBackend.apply_action`), so the
policy needs its heading to map an egocentric bearing onto a world-frame
command. Absolute x/y are dropped: they say where in the dome the drone is,
which the pursuit task does not depend on (and the dome is not a hard boundary
anyway).

Note that with the current action space the drone never yaws — mode 6 always
commands ``yaw_rate = 0``, so measured yaw stays within ~2° of zero for a whole
episode. The yaw rotation is therefore close to the identity *today*, and the
real gain here is the polar block. The rotation is written properly so that the
observation stays correct if yaw control is ever added.

Action: (3,) desired velocity in [-1, 1], world frame — unchanged, so runs on
this env are comparable to the world-frame chase runs.
```

**Symbols:**

- `DroneChaseEgoEnv()` — DroneChaseEgoEnv
  - `__init__()`
  - `_build_obs()`
  - `decode_pursuit_vectors()` — Recover ``(target_rel, target_vel)`` in the WORLD frame from a state.
            The action space is world-frame, so any scripted policy has to undo the
            egocentric rotation before it commands a velocity. This is the inverse
            of what :meth:`_build_obs` applied, so it is the one place that knowledge
            of the layout lives.

**Observation / key string constants:**

- `Egocentric-observation variant of :class:`~envs.tasks.drone_chase_env.DroneChaseEnv`.

Same task, same physics, same rew`
- `DroneChaseEgoEnv`

---

## `drone_chase_polar_env.py`

```
World-frame chase with a polar block — the control for the ego experiment.

`DroneChaseEgoEnv` changed two things at once: it rotated every vector into the
drone's yaw frame *and* it added range/bearing features. Measurement on
2026-09-17 showed the rotation is not the no-op the design assumed — sustained
commands with a climb component swing yaw by ~54° over an episode, while the
action space stays world-frame — so a negative ego result cannot distinguish
"polar features do not help" from "the frame mismatch hurt".

This env isolates the polar half. The state is the **unmodified 15-dim
world-frame layout** of :class:`DroneChaseEnv` with the 5 polar dims appended,
computed in the world frame. Nothing rotates, so there is no frame mismatch by
construction.

State layout (20,), float32::

    [ 0: 3]  drone position, world          — identical to DroneChaseEnv
    [ 3: 6]  drone velocity, world          — identical
    [ 6: 9]  wind, world                    — identical
    [ 9:12]  target relative position, world— identical
    [12:15]  target velocity, world         — identical
    [15:20]  polar of the relative position, world frame:
             r, sin(azimuth), cos(azimuth), sin(elevation), cos(elevation)

The three-way comparison this buys, all on `chase_pursuit_d100_v2`:

* vs the world-frame arm (15 dims) — the only difference is the polar block.
* vs the ego arm (20 dims) — both carry polar, so the only difference is the
  frame rotation.

Keeping the first 15 dims byte-for-byte identical to the world-frame layout is
deliberate: every existing tool that reads `state[9:12]` / `state[12:15]` to
recover the pursuit vectors — the scripted baseline above all — keeps working
without a single change to the measurement layer.

Action: (3,) desired velocity in [-1, 1], world frame — unchanged.
```

**Symbols:**

- `DroneChasePolarEnv()` — DroneChasePolarEnv
  - `__init__()`
  - `_build_obs()`
  - `decode_pursuit_vectors()` — Target relative position and velocity, world frame — a plain slice.
            No inverse rotation to apply: this env never rotated anything. Present so
            the same scripted-baseline call site works across all three variants.

**Observation / key string constants:**

- `World-frame chase with a polar block — the control for the ego experiment.

`DroneChaseEgoEnv` changed two things at onc`
- `DroneChasePolarEnv`

---

## `frames.py`

```
Frame conversions for the egocentric observation.

Pure numpy helpers, no simulator dependency, so they can be unit-checked on
their own. Conventions:

* World frame is PyBullet's: x/y horizontal, z up.
* The **yaw frame** (a.k.a. heading or body-flat frame) shares the world's z
  axis but has its x axis along the drone's nose: ``x = forward``,
  ``y = left``, ``z = up``. It is the world frame rotated by ``-yaw`` about z.
  Roll and pitch are deliberately excluded — on a velocity-controlled QuadX
  they are control transients of ±10°, so folding them into the observation
  would add attitude noise to every bearing the policy reads.
* Spherical (polar) coordinates are taken **in the yaw frame**: azimuth is the
  bearing off the nose (positive to the left), elevation is the angle above the
  horizontal plane. Elevation is yaw-invariant; azimuth is not, which is the
  point — it tells the policy where the target sits relative to its heading.
```

**Symbols:**

- `yaw_sin_cos()` — Return ``(sin yaw, cos yaw)`` for a PyBullet quaternion ``(x, y, z, w)``.
      Going through sin/cos rather than the yaw angle itself keeps everything
      downstream free of the ±pi wraparound.
- `to_yaw_frame()` — Rotate a world-frame vector into the drone's yaw frame (``R_z(-yaw) v``).
- `from_yaw_frame()` — Rotate a yaw-frame vector back into the world frame (``R_z(+yaw) v``).
- `polar_features()` — Spherical encoding ``[r, sin az, cos az, sin el, cos el]`` of a vector.
      The angles are returned as sin/cos pairs rather than radians so that a
      target crossing directly behind the drone (azimuth ±pi) is a continuous
      move in observation space instead of a jump across the whole range.
      Args:
          vec: (3,) vector, expected in the yaw frame.
      Returns:
          (5,) float32. For a degenerate (near-zero) vector the angles collapse
          to zero, i.e. ``[0, 0, 1, 0, 1]``.

**Observation / key string constants:**

- `Frame conversions for the egocentric observation.

Pure numpy helpers, no simulator dependency, so they can be unit-chec`
- `sin_yaw`
- `cos_yaw`

---

## `scripted.py`

```
Scripted lead-pursuit policy for the egocentric chase env.

Same control law and same gains as ``tools/run_baselines.py`` /
``scripts/eval_target.py``, reading the egocentric state layout instead of the
world-frame one. Keeping it identical is the point: if this catches the target
on a config at roughly the rate the world-frame baseline does, the egocentric
observation is a faithful reparameterisation and not a new (easier or harder)
task. If it does not, the env is broken, not the RL.
```

**Symbols:**

- `pursuit_action()` — Proportional lead pursuit — fly at the target, aiming slightly ahead.
      The clip matters: commanding near-max velocity on every axis at once
      destabilises PyFlyt's velocity controller, so this stays in the well-behaved
      regime (~2.5 m/s), which is still faster than the target.

**Observation / key string constants:**

- `Scripted lead-pursuit policy for the egocentric chase env.

Same control law and same gains as ``tools/run_baselines.py``
- `obs`

---

## Why this matters now (2026-11)

The current PPO campaign (`experiments/campaigns/2026-11-ppo-vs-dreamer`) has an open hypothesis
**H4: observation representation**. This recovered package *is* that hypothesis, already designed
and partially measured — and the design note is more careful than my own H4 sketch was: it
separates the **rotation** (yaw frame) from the **polar block** (range + bearing), and
`drone_chase_polar_env.py` exists precisely as the control that isolates the polar half.

### A documented-knowledge conflict, resolved by measurement

Three claims existed about how much the drone's yaw actually moves:

| source | method | claim |
|---|---|---|
| memory note `project-yaw-pinned-mode6` | 200 random-action steps | yaw within **~2°** → "egocentric obs is nearly a no-op" |
| recovered `drone_chase_ego_env` (2026-09-13) | — | "measured yaw stays within ~2° of zero for a whole episode" |
| recovered `drone_chase_polar_env` (2026-09-17, later) | sustained commands with a climb component | yaw swings **~54°** → the earlier assumption was wrong |

Re-measured 2026-11-19 on `chase_pursuit_big_v3.yaml` (`primitive_drone`), random actions,
reading `backend.get_drone_state().orientation`:

| steps | yaw range | abs max |
|---|---|---|
| 200 | 14.7° | 11.1° |
| 400 | 32.1° | 28.4° |
| 600 | 41.3° | 37.7° |
| 2500 (full episode) | **41.5°** | 37.8° |

Scripted lead-pursuit over its 403-step episode: 39.9° range.

**Conclusion: the ~2° figure does not reproduce on this task, and the "no-op" conclusion drawn
from it does not hold.** Yaw drift is episode-length dependent — it accumulates to ~41° by ~600
steps and then plateaus — so a 200-step probe understates it, and this task runs 2500-step
episodes. The memory note's practical advice ("verify with a 200-step random rollout before
assuming otherwise") is itself the trap: 200 steps is too short a window for this env.

This makes the egocentric reparameterisation **more** promising than the memory implies, not less,
for both algorithms — and especially for PPO, whose documented failure mode is collapsing to an
open-loop near-constant action instead of learning a closed-loop bearing→action law. A polar
observation hands the network range and bearing directly, which is the form a pursuit law is
written in.

### What is NOT recovered

Function bodies. Rebuilding would mean re-implementing `to_yaw_frame`, `from_yaw_frame`,
`polar_features`, `_build_obs`, `decode_pursuit_vectors` and `pursuit_action` from the layout
above — a few hours, not a redesign, since the docstrings specify the layout exactly and
`decode_pursuit_vectors` is documented as the exact inverse of `_build_obs`.
