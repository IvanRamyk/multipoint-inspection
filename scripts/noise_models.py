#!/usr/bin/env python3
"""Physically-motivated, range-dependent, anisotropic observation noise.

WHY THIS FILE EXISTS. Every noise number in this project (E12, E12c, E12d,
E12e, E12f) was measured with additive i.i.d. Gaussian noise of CONSTANT sigma,
isotropic in Cartesian coordinates, independent of range. No sensor behaves
that way, and on this task the difference is not cosmetic: range is the very
quantity the policy drives to zero. Constant sigma corrupts the observation
exactly as much at 38 m (where precision is irrelevant) as at 1.2 m (where the
catch is decided); a real sensor does the opposite.

THE PHYSICS, in the sensor frame (`los` = along the line of sight, `perp` =
across it). Both axes matter because real sensors are strongly ANISOTROPIC, and
in opposite directions depending on the sensor:

  * Stereo / monocular vision. Depth from disparity gives
    sigma_Z = Z^2 * sigma_d / (f * B), i.e. QUADRATIC in range (Intel RealSense
    tuning BKM; the subpixel white paper gives sigma_d ~ 0.08 px). For a
    D435-class rig, f ~ 424 px and B = 0.05 m, so f*B = 21.2 px*m and
    sigma_los ~ 0.004 * R^2. Cross-range is just the pinhole projection of
    pixel noise: sigma_perp = (R / f) * sigma_px, i.e. LINEAR in range. So the
    along/across ratio grows from ~9 at 5 m to ~100 at 40 m.
  * mmWave radar. Range accuracy is essentially range-independent (a few cm,
    TI mmWave docs), while bearing error is an angle: sigma_perp = R * sigma_th
    with sigma_th ~ 1 deg near boresight. The OPPOSITE anisotropy to vision,
    which is why it is the robustness check and not a second headline.
  * Lidar, UWB, RTK GNSS are all much better than either over 1-60 m and would
    make the task trivially unaffected; they are not modelled here.

WHAT IS DELIBERATELY NOT MODELLED, and why. Radar angular accuracy also scales
as 1/sqrt(SNR), and SNR falls as R^-4 for a point target, which would make
sigma_th grow as R^2 and cross-range error as R^3. The 1/sqrt(SNR) part is
sourced; the step to R^2 is an inference from the radar equation that no source
was found to state directly, and it only holds between a short-range
quantization floor and a long-range detection threshold. It is therefore left
OUT rather than guessed in. Same for documented-but-unparameterised effects:
stereo range BIAS (~1-2% overestimation), temporal correlation of
block-matching / detector jitter (no sourced correlation time), and heavy tails
from missed or false detections. They exist; inventing coefficients for them
would put unsourced numbers in a headline table.

Noise here is therefore zero-mean, Gaussian, i.i.d. in time, anisotropic in the
sensor frame, and range-dependent. That is the honest subset.

VELOCITY. With `perturb_velocity=True` the relative-velocity dims are corrupted
too, derived from the SAME sensor: a system that does not filter must difference
two noisy positions over a short window, giving sigma_v = sqrt(2) * sigma_p / tau.
At the vision model's sigma_los(20 m) ~ 1.6 m and tau = 0.2 s that is ~11 m/s on
a 2 m/s target -- which is not a pessimistic choice, it is what differencing
actually costs, and it is the single strongest argument for the Kalman filter in
scripts/kalman.py. Those cells are labelled `_v` and reported separately,
because mixing them into the position-only grid would confound this campaign's
comparison with every earlier noise entry.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import gymnasium as gym
import numpy as np

# Observation layout of the 15-dim chase `state` vector (see AGENTS.md):
# [pos(3), vel(3), wind(3), target_rel(3), target_vel(3)]
IDX_POS = slice(0, 3)
IDX_VEL = slice(3, 6)
IDX_TARGET_REL = slice(9, 12)
IDX_TARGET_VEL = slice(12, 15)

# Never let a covariance collapse to exactly zero: the Kalman update needs an
# invertible R even in the clean-control cells.
_SIGMA_FLOOR = 1e-3


@dataclass(frozen=True)
class NoiseModel:
    """sigma_los(R) = a0 + a1*R + a2*R^2 ; sigma_perp(R) = b0 + b1*R + b2*R^2.

    Both in metres, R in metres. `name` goes into the cell tag -- an axis that
    is not in the tag cannot be told apart from a different axis later, which is
    exactly how the retracted E12 cells became unidentifiable.
    """

    name: str
    a0: float = 0.0
    a1: float = 0.0
    a2: float = 0.0
    b0: float = 0.0
    b1: float = 0.0
    b2: float = 0.0
    note: str = ""

    def sigma(self, r: float) -> tuple[float, float]:
        los = self.a0 + self.a1 * r + self.a2 * r * r
        perp = self.b0 + self.b1 * r + self.b2 * r * r
        return max(los, _SIGMA_FLOOR), max(perp, _SIGMA_FLOOR)

    @property
    def is_clean(self) -> bool:
        return all(c == 0.0 for c in (self.a0, self.a1, self.a2, self.b0, self.b1, self.b2))

    def describe(self) -> dict:
        return {
            "name": self.name,
            "sigma_los": f"{self.a0} + {self.a1}*R + {self.a2}*R^2",
            "sigma_perp": f"{self.b0} + {self.b1}*R + {self.b2}*R^2",
            "sigma_at_5m": [round(v, 4) for v in self.sigma(5.0)],
            "sigma_at_20m": [round(v, 4) for v in self.sigma(20.0)],
            "sigma_at_40m": [round(v, 4) for v in self.sigma(40.0)],
            "note": self.note,
        }


# The precommitted set (experiments/campaigns/2026-12-realistic-noise/spec.md).
MODELS: dict[str, NoiseModel] = {
    "clean": NoiseModel("clean", note="baseline, no perturbation"),
    # HEADLINE. RealSense-D435-class stereo: f~424 px, B=0.05 m, sigma_d~0.08 px
    # -> a2 = sigma_d/(f*B) = 0.0038 /m; cross-range at sigma_px=0.5 px.
    "vision": NoiseModel("vision", a0=0.02, a2=0.004, b0=0.005, b1=0.0015,
                         note="stereo/monocular vision: depth error ~R^2, bearing ~R"),
    # The same LAW with a better rig (B=0.30 m, f=700 px): separates "quadratic
    # in range" from "these particular coefficients".
    "vision_good": NoiseModel("vision_good", a0=0.02, a2=0.0005, b0=0.005, b1=0.0015,
                              note="wide-baseline stereo, same R^2 law, 8x smaller coefficient"),
    # STRESS LEVEL. The same R^2 law with a coefficient 8x worse than the
    # D435-class rig -- i.e. a deliberately bad sensor, beyond anything in the
    # datasheets. Its purpose is the dose-response: `vision_good` (B=0.30 m),
    # `vision` (B=0.05 m) and `vision_x8` span ~1.8 decades of the PHYSICAL
    # coefficient sigma_d/(f*B), so the result is a curve in a quantity an
    # engineer can buy, not a curve in an abstract sigma. Needed because the
    # realistic levels turned out to be benign, and a null is weaker than a
    # curve that shows where the null ends.
    "vision_x8": NoiseModel("vision_x8", a0=0.02, a2=0.032, b0=0.005, b1=0.012,
                            note="same R^2 law, 8x worse coefficient than a D435-class rig"),
    # The same law pushed to where ACQUISITION must fail: sigma_los(20 m) = 102 m,
    # i.e. the target's reported position is meaningless at spawn range. Its
    # purpose is to find the end of the null, and to show WHICH phase breaks: a
    # quadratic law still reports centimetres at contact, so it should produce
    # timeouts (lost the target) rather than near-misses (arrived and missed).
    "vision_x64": NoiseModel("vision_x64", a0=0.02, a2=0.256, b0=0.005, b1=0.096,
                             note="R^2 law at 64x the D435 coefficient: acquisition-breaking"),
    # THE MECHANISM CONTROL, and the sharpest cell in the campaign. A CONSTANT
    # 1.2 m error -- exactly one catch radius, range-independent. Its mean error
    # over an episode is far SMALLER than `vision`'s (which reaches 1.6 m at
    # 20 m and 6.4 m at 40 m), so if const1_2 hurts while vision does not, the
    # damage cannot be a function of error magnitude: it is a function of
    # whether any error survives at contact. A quadratic law has sigma -> a0 as
    # R -> 0 by construction, so it CANNOT corrupt the terminal phase. That is
    # the whole explanation of this campaign's null, stated as a testable cell.
    "const1_2": NoiseModel("const1_2", a0=1.2, b0=1.2,
                           note="constant isotropic 1 catch radius: smaller MEAN error than "
                                "vision, but present at contact"),
    # ROBUSTNESS CHECK, opposite anisotropy: range good and flat, bearing 1 deg.
    "radar": NoiseModel("radar", a0=0.05, b1=math.radians(1.0),
                        note="mmWave radar: flat range error, bearing error 1 deg -> perp ~R"),
    # CONTROL: range-dependent but isotropic, to isolate anisotropy from range.
    "iso": NoiseModel("iso", a0=0.05, a1=0.005, b0=0.05, b1=0.005,
                      note="isotropic linear control: range-dependent, no anisotropy"),
    # LEGACY BRIDGE: the published sigma=8 cell (E12/E12f), isotropic and
    # range-independent. Reproducing its ordering is this campaign's integrity
    # check; if it does not reproduce, nothing else here may be interpreted.
    "const8": NoiseModel("const8", a0=8.0, b0=8.0,
                         note="legacy E12/E12f sigma=8 constant isotropic, for comparability"),
    "const4": NoiseModel("const4", a0=4.0, b0=4.0, note="legacy E12 sigma=4"),
}


def orthonormal_basis(u: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Two unit vectors spanning the plane perpendicular to the unit vector u."""
    helper = np.array([0.0, 0.0, 1.0]) if abs(u[2]) < 0.9 else np.array([1.0, 0.0, 0.0])
    e1 = np.cross(u, helper)
    n1 = np.linalg.norm(e1)
    if n1 < 1e-9:  # pathological, but never silently produce a zero vector
        helper = np.array([0.0, 1.0, 0.0])
        e1 = np.cross(u, helper)
        n1 = np.linalg.norm(e1)
    e1 = e1 / n1
    e2 = np.cross(u, e1)
    return e1, e2 / max(np.linalg.norm(e2), 1e-12)


class RangeNoiseEnv(gym.Wrapper):
    """Range-dependent anisotropic sensor noise on the target observation.

    Noise is generated in the sensor frame around the TRUE line of sight and
    rotated into Cartesian, i.e. the measurement covariance is diagonal in polar
    coordinates, not isotropic in Cartesian. Using the true geometry to GENERATE
    the error is correct -- physics knows the real range even though the policy
    does not.

    Only the target dims are touched (9:12, and 12:15 under
    `perturb_velocity`). The pursuer's own state (0:6) is never perturbed, which
    is an explicit assumption of the campaign rather than an oversight, and dims
    6:9 (wind) are never touched because they are identically zero on this
    config -- perturbing them is what produced the retracted E12.

    Unknown attributes pass through to the wrapped env, so eval_common's
    run_episode / collect_trajectory work unmodified.
    """

    def __init__(self, env: gym.Env, model: NoiseModel, rng: np.random.Generator,
                 perturb_velocity: bool = False, vel_window_s: float = 0.2) -> None:
        super().__init__(env)
        self.model = model
        self._rng = rng
        self.perturb_velocity = perturb_velocity
        self.vel_window_s = float(vel_window_s)
        self.true_ranges: list[float] = []
        self.applied_sigma: list[tuple[float, float]] = []

    def _perturb(self, obs: dict) -> dict:
        if self.model.is_clean:
            return obs
        obs = dict(obs)
        state = np.asarray(obs["state"], dtype=np.float64).copy()
        rel = state[IDX_TARGET_REL]
        r = float(np.linalg.norm(rel))
        self.true_ranges.append(r)
        if r < 1e-6:
            return {**obs, "state": state.astype(np.float32)}
        u = rel / r
        e1, e2 = orthonormal_basis(u)
        s_los, s_perp = self.model.sigma(r)
        self.applied_sigma.append((s_los, s_perp))
        n = self._rng.normal(size=3)
        state[IDX_TARGET_REL] = rel + s_los * n[0] * u + s_perp * n[1] * e1 + s_perp * n[2] * e2
        if self.perturb_velocity:
            # Velocity from differencing two noisy positions over vel_window_s:
            # sigma_v = sqrt(2) * sigma_p / tau, in the same anisotropic frame.
            scale = math.sqrt(2.0) / self.vel_window_s
            m = self._rng.normal(size=3)
            state[IDX_TARGET_VEL] = (
                state[IDX_TARGET_VEL]
                + scale * (s_los * m[0] * u + s_perp * m[1] * e1 + s_perp * m[2] * e2)
            )
        return {**obs, "state": state.astype(np.float32)}

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        self.true_ranges.clear()
        self.applied_sigma.clear()
        return self._perturb(obs), info

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        return self._perturb(obs), reward, terminated, truncated, info
