> **SUPERSEDED — do not build from this.** This proposed adding knobs to four
> existing files, including `drone_chase_env.py` and `pyflyt_backend.py` — the
> code that produced E5. It was rejected in review in favour of a fully
> additive design. See `env-architecture.md` for what was actually built.
> Kept only as the record of a decision that was made and then reversed.

# Proposed `envs/` diff — NOT APPLIED

Constitution §2: changes under `envs/` need a human checkpoint. This is the diff
and the rationale. Nothing here has been written to `envs/tasks/`,
`envs/backends/` or `envs/core/`.

Design rule throughout: **every default reproduces today's behaviour exactly.**
A historical config loads and runs byte-identically; the new behaviour is opt-in
per YAML key. That is what keeps E5's 99.3% comparable afterwards.

---

## 1. `envs/core/config.py` — new knobs, all defaulting to current behaviour

```python
# Obstacle field style. "legacy" keeps the uniform floating cubes that every
# existing config generates (all of them set num_obstacles: 0, so this is a
# no-op in practice); "pillar" uses envs.obstacles with hard invariants.
obstacle_style: str = "legacy"
pillar_count: int = 20
pillar_field_radius: float = 80.0
pillar_width_range: Tuple[float, float] = (2.0, 6.0)
pillar_height_range: Tuple[float, float] = (14.0, 22.0)
pillar_lane_fraction: float = 0.45
pillar_lane_band: float = 4.0
pillar_route_fraction: float = 0.35
pillar_route_band: float = 9.0
pillar_route_span: float = 90.0
pillar_clear_spawn: float = 6.0
pillar_clear_waypoint: float = 4.0
pillar_clear_route: float = 3.0
pillar_clear_pillar: float = 4.0

# Camera pointing. "fixed" is today's behaviour (yaw_rate hardwired to 0, so the
# airframe holds its spawn heading and the body-mounted camera stares at a fixed
# world direction). "velocity" yaws the nose toward the commanded velocity, the
# standard course-hold mode on real airframes, which is what makes a forward
# depth camera informative at all. "target" points it at the target.
yaw_mode: str = "fixed"
yaw_rate_gain: float = 2.0
yaw_rate_max: float = 2.0

# Dense altitude ceiling, the mirror of pursuer_ground_penalty. 0 disables, which
# is today's behaviour. Needed only when the pillar field gets dense enough that
# climbing over everything beats going around — check_obstacles.py's
# overfly_cheaper_frac gate is what says when that happens.
flight_ceiling: float = 0.0
ceiling_penalty: float = 0.0
```

`from_yaml` also needs the two new tuple keys coerced from lists, alongside the
existing `base_position` / `obstacle_size_range` handling.

## 2. `envs/backends/pyflyt_backend.py` + `pyflyt_chase_backend.py` — non-cubic boxes

Both backends currently hardcode cubes:

```python
half_extents=[obs["size"] / 2.0] * 3,
```

A pillar is not a cube and must stand on the ground. Accept either spec:

```python
half_extents = obs.get("half_extents") or [obs["size"] / 2.0] * 3
oid = self._spawn_box(position=obs["position"], half_extents=half_extents, color=...)
```

`Pillar.to_backend_box()` already emits `position` at `height/2` with matching
half-extents, so the base rests on z=0. Covered by an L0 test.

## 3. `envs/backends/pyflyt_backend.py` — `apply_action`, the F2 fix

Today, line ~230:

```python
self._aviary.set_setpoint(0, np.array([vx, vy, 0.0, vz]))   # yaw_rate == 0, always
```

The drone translates in the ground frame but never rotates, while
`get_depth_image` builds its view matrix from `rot @ [1,0,0]` — the body +X axis.
So the camera points wherever the drone spawned facing, not where it is going.
With a 90° FOV, an obstacle on the flight path is in frame roughly a quarter of
the time, and depth cannot support avoidance.

```python
yaw_rate = 0.0
if self._yaw_mode == "velocity":
    speed = float(np.hypot(vx, vy))
    if speed > _YAW_MIN_SPEED:          # don't chase heading noise at a hover
        desired = float(np.arctan2(vy, vx))
        err = (desired - self._current_yaw() + np.pi) % (2 * np.pi) - np.pi
        yaw_rate = float(np.clip(self._yaw_gain * err, -self._yaw_max, self._yaw_max))
elif self._yaw_mode == "target":
    ...                                  # same, bearing to target instead
self._aviary.set_setpoint(0, np.array([vx, vy, yaw_rate, vz]))
```

Note this changes the dynamics, not just the camera: yawing costs control
authority. Hence the precommitted control arm in spec.md — open-air chase
retrained with `yaw_mode: velocity` and no pillars, so an obstacle result can
never be credited to the yaw change.

## 4. `envs/tasks/drone_chase_env.py` — generation and the ceiling term

`_generate_obstacles` dispatches on style. Critically it takes a **dedicated RNG
stream**, not `self.np_random`:

```python
def _generate_obstacles(self, rng, waypoints, spawn, seed):
    if self.config.obstacle_style != "pillar":
        return self._generate_obstacles_legacy(rng)
    # Dedicated stream: drawing from the episode RNG would shift every later
    # draw (backend seed, wind), so obstacle-free baselines would stop
    # reproducing. Every existing config sets num_obstacles: 0 and consumes no
    # draws today, and that clean slate is worth keeping.
    obs_rng = np.random.default_rng(np.random.SeedSequence([int(seed), 0xB57AC1E]))
    field = generate_pillar_field(waypoints, spawn, self._pillar_cfg(), obs_rng)
    self._field = field          # kept for info/analysis, never for the reward
    return field.to_backend_boxes()
```

and in `step`, mirroring the ground penalty that fixed the crash problem in E5:

```python
if self.config.ceiling_penalty > 0.0 and self.config.flight_ceiling > 0.0:
    alt = float(drone.position[2])
    if alt > self.config.flight_ceiling:
        reward -= self.config.ceiling_penalty * (alt - self.config.flight_ceiling)
```

`_build_info` gains `crash_cause` ∈ {ground, pillar, none}, which the artifact
contract now requires — "crashes went down" must never again be reportable
without saying into what. The backend already knows which body was contacted;
it currently collapses that to a boolean.

## 5. `configs/target/chase_pillars_l1.yaml` — deliberately NOT created yet

Creating a config is allowed unattended, but `EnvConfig.from_yaml` does
`cls(**data)` and would raise `TypeError` on these keys until change 1 lands. It
goes in with the diff.

Starting point, from the L1 audit (9/9 gates, 1000 seeds):

```yaml
# chase_pursuit_big_v3 plus a pillar field. Depth camera back ON.
obstacle_style: pillar
pillar_count: 20
observe_depth: true
yaw_mode: velocity
num_obstacles: 0          # legacy generator stays off
```

---

## What review should push back on

1. **`yaw_mode` changes the dynamics of a solved task.** It is the right fix for
   a body-mounted camera, but it is a real confound and it is why the control arm
   exists. An alternative that avoids it entirely — a gimballed camera, or
   rangefinder rays instead of depth — was considered and set aside when depth
   was chosen; that choice is reversible and cheap to revisit now, expensive later.
2. **`exp=drone_chase_fast_S` no longer applies.** Depth restores the CNN encoder
   and image reconstruction; expect the ~50 MB state-only checkpoints to become
   ~105 MB and training to slow substantially. The S-model-on-cheap-GPU recipe
   from E5 does not carry over unexamined.
3. **Pillar heights 14–22 m sit entirely above the target's 3–8 m band.** That is
   deliberate (no free overflight) but it means the depth camera, pointed at a
   target 3–8 m up, sees pillar walls constantly. Whether that drowns the target
   in the image is an L6 question, not an assumption.
