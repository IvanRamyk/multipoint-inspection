#!/usr/bin/env python3
"""A converted-measurement Kalman filter on the target's world position.

WHY THIS IS THE RIGHT CONTROL. The campaign has asked four times what a world
model buys under observation noise, and three answers have already been bought
back by something cheaper: a one-scalar EMA (E12c), a frame stack, and an LSTM
on the identical budget (E12d). All three are still LEARNING-flavoured controls.
This is the engineering one: nobody deploys a raw sensor into a controller. A
real interceptor runs a Kalman filter, so the question a reviewer actually asks
is not "which policy tolerates raw noise" but "once the filter every real system
has is in front of it, does the choice of policy still matter at all?"

THE FILTER. Constant-velocity (white-noise acceleration) model on the target's
world position:

    x = [p_w(3), v_w(3)],  dt = 1/30 s
    F = [[I, dt*I], [0, I]]
    Q = q * [[dt^3/3 * I, dt^2/2 * I], [dt^2/2 * I, dt * I]],  q = sigma_a^2

sigma_a = 2.0 m/s^2 by default: the target flies a 2-opt waypoint route at
~2 m/s, and 1-2 m/s^2 is the practitioner range for a small manoeuvring quad
(the Singer-model literature's own defaults, tau = 20 s and sigma_m = 1 m/s^2,
are for aircraft, not quadrotors). One fixed value for every cell, every arm and
every noise model -- the filter is a control, so tuning it per cell would make
it an arm.

RANGE-DEPENDENT MEASUREMENT COVARIANCE. The sensor's error is diagonal in POLAR
coordinates and depends on range, so the Cartesian covariance is

    R_cart = Rot * diag(sigma_los^2, sigma_perp^2, sigma_perp^2) * Rot^T

built from the cell's own sigma(R) law. This is the standard converted-
measurement approach (CMKF; Lerro & Bar-Shalom 1993, debiased and unbiased
variants after it) rather than an EKF in polar coordinates, whose Jacobian
linearisation degrades exactly where the cross-range error is large relative to
range.

THE PITFALL IT AVOIDS. The obvious implementation evaluates sigma(R) at the
MEASURED range, which correlates the covariance with the very noise realisation
it is supposed to weight, and biases the estimate. This filter evaluates it at
the PREDICTED range instead, and only falls back to the measurement on the first
step of an episode, when no prediction exists yet.

WHAT IT IS GIVEN, stated plainly: the filter knows its own sensor's sigma(R)
law. A deployed system does (it is the calibration), so this is realistic rather
than oracular -- but it is an assumption, and a policy comparison that rests on
it should say so. What the filter is NOT given is the true target position, the
true range, the target's motion law, or the waypoint route.

WHY IT FILTERS WORLD POSITION, not the relative vector the observation carries:
the relative vector moves because the PURSUER moves, so smoothing it directly
would lag the pursuer's own motion and handicap the filter for a reason that has
nothing to do with sensing. World target = drone_pos + rel_pos is recoverable
because the pursuer's own state is unperturbed in these cells -- the same
construction, and the same justification, as E12c's EMA control.

VELOCITY IS THE REAL POINT. Differencing two noisy positions gives
sigma_v = sqrt(2)*sigma_p/tau: at the vision model's 1.6 m at 20 m that is tens
of m/s on a 2 m/s target. A filter does not merely smooth the position channel,
it is the only way the velocity channel carries information at all, which is why
the `_v` cells exist.
"""

from __future__ import annotations

import gymnasium as gym
import numpy as np

from noise_models import (
    IDX_POS,
    IDX_TARGET_REL,
    IDX_TARGET_VEL,
    IDX_VEL,
    NoiseModel,
    orthonormal_basis,
)


class ConvertedMeasurementKF:
    """CV Kalman filter with a polar-diagonal, range-dependent measurement covariance."""

    def __init__(self, model: NoiseModel, dt: float, sigma_a: float = 2.0,
                 init_vel_sigma: float = 5.0) -> None:
        self.model = model
        self.dt = float(dt)
        self.sigma_a = float(sigma_a)
        self.init_vel_sigma = float(init_vel_sigma)
        self.x: np.ndarray | None = None
        self.P: np.ndarray | None = None
        self._F = np.eye(6)
        self._F[0:3, 3:6] = np.eye(3) * self.dt
        q = self.sigma_a ** 2
        dt = self.dt
        self._Q = q * np.block([
            [np.eye(3) * dt ** 3 / 3.0, np.eye(3) * dt ** 2 / 2.0],
            [np.eye(3) * dt ** 2 / 2.0, np.eye(3) * dt],
        ])
        self._H = np.zeros((3, 6))
        self._H[:, 0:3] = np.eye(3)

    def reset(self) -> None:
        self.x = None
        self.P = None

    def _R_cart(self, rel: np.ndarray) -> np.ndarray:
        """Measurement covariance in Cartesian, from the polar-diagonal sensor model."""
        r = float(np.linalg.norm(rel))
        s_los, s_perp = self.model.sigma(max(r, 1e-6))
        if r < 1e-6:
            return np.eye(3) * s_perp ** 2
        u = rel / r
        e1, e2 = orthonormal_basis(u)
        rot = np.stack([u, e1, e2], axis=1)           # columns = sensor-frame axes
        d = np.diag([s_los ** 2, s_perp ** 2, s_perp ** 2])
        return rot @ d @ rot.T

    def update(self, z_world: np.ndarray, drone_pos: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Feed one measured world target position; return (position, velocity) estimates."""
        if self.x is None:
            # First step of the episode: no prediction exists, so the covariance
            # has to be evaluated at the measurement. Velocity is unknown, so it
            # starts at zero with a wide prior rather than at a guess.
            rel_meas = z_world - drone_pos
            self.x = np.concatenate([z_world, np.zeros(3)])
            self.P = np.block([
                [self._R_cart(rel_meas), np.zeros((3, 3))],
                [np.zeros((3, 3)), np.eye(3) * self.init_vel_sigma ** 2],
            ])
            return self.x[0:3].copy(), self.x[3:6].copy()

        # Predict
        x_pred = self._F @ self.x
        P_pred = self._F @ self.P @ self._F.T + self._Q

        # Covariance at the PREDICTED range, not the measured one (the CMKF bias
        # pitfall: sigma(R_measured) is correlated with the noise it weights).
        rel_pred = x_pred[0:3] - drone_pos
        R = self._R_cart(rel_pred)

        # Update
        y = z_world - self._H @ x_pred
        S = self._H @ P_pred @ self._H.T + R
        K = P_pred @ self._H.T @ np.linalg.inv(S)
        self.x = x_pred + K @ y
        I_KH = np.eye(6) - K @ self._H
        self.P = I_KH @ P_pred @ I_KH.T + K @ R @ K.T   # Joseph form: stays PSD
        return self.x[0:3].copy(), self.x[3:6].copy()


class KalmanFilterEnv(gym.Wrapper):
    """Replaces the target observation with the filter's estimate.

    Wraps a (possibly noisy) env and rewrites dim 9:12 of `state` with the
    filtered target position, and dims 12:15 with the filtered target velocity
    ONLY when that channel is itself corrupted (`write_velocity`). Passing a
    clean channel through untouched is not a detail: the env supplies the TRUE
    target velocity in the position-only cells, so overwriting it with an
    estimate can only degrade the input and would conflate "filtering the noisy
    position" with "replacing a clean channel by a worse one". The filter
    replaces what is noisy and passes through what is not, which is also what a
    real system does.

    NOTE on frames: dims 12:15 carry the target's WORLD velocity, so the
    filter's world-frame estimate is written in directly.

    Note what this cannot fix and what the `clean+kf` control cells measure: the
    policies were trained on UNFILTERED observations, so any filter lag is a
    distribution shift they never saw. A filter that costs capture on the clean
    task is measuring that lag, not sensing.
    """

    def __init__(self, env: gym.Env, model: NoiseModel, dt: float,
                 sigma_a: float = 2.0, write_velocity: bool = False) -> None:
        super().__init__(env)
        self.kf = ConvertedMeasurementKF(model, dt=dt, sigma_a=sigma_a)
        self.write_velocity = bool(write_velocity)
        self.innovations: list[float] = []

    def _filter(self, obs: dict) -> dict:
        state = np.asarray(obs["state"], dtype=np.float64).copy()
        drone_pos = state[IDX_POS].copy()
        z_world = drone_pos + state[IDX_TARGET_REL]
        p_hat, v_hat = self.kf.update(z_world, drone_pos)
        self.innovations.append(float(np.linalg.norm(z_world - p_hat)))
        state[IDX_TARGET_REL] = p_hat - drone_pos
        if self.write_velocity:
            # dims 12:15 are the target's WORLD velocity, not the relative one
            # (envs/tasks/drone_chase_env.py::_build_obs concatenates
            # `target_vel` directly), so the filter's world-frame estimate goes
            # in as-is. Writing a relative velocity here instead shifts the
            # channel by the pursuer's own 3-5 m/s and collapses capture - which
            # is precisely what the first version of this file did.
            state[IDX_TARGET_VEL] = v_hat
        return {**dict(obs), "state": state.astype(np.float32)}

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        self.kf.reset()
        self.innovations.clear()
        return self._filter(obs), info

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        return self._filter(obs), reward, terminated, truncated, info
