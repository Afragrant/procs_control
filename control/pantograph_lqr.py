from __future__ import annotations

import numpy as np
from scipy.linalg import solve_discrete_are
from scipy.signal import cont2discrete

from env.procs_core import (
    DT_BASE,
    KS,
    estimated_contact_force,
    pantograph_params,
    target_contact_force,
)

_POSITION_PROCESS_STD_M = 1e-5
_VELOCITY_PROCESS_STD_M_S = 1e-4
_FORCE_MEASURE_STD_N = 4.0


def pantograph_contact_model(pantograph: int):
    m1, m2, m3, k1, k2, k3, c1, c2, c3 = pantograph_params(int(pantograph))
    mass = np.diag([m1, m2, m3]).astype(float)
    mass_inv = np.linalg.inv(mass)
    damping = np.array(
        [
            [c1, -c1, 0.0],
            [-c1, c1 + c2, -c2],
            [0.0, -c2, c2 + c3],
        ],
        dtype=float,
    )
    stiffness = np.array(
        [
            [k1 + KS, -k1, 0.0],
            [-k1, k1 + k2, -k2],
            [0.0, -k2, k2 + k3],
        ],
        dtype=float,
    )
    state_matrix = np.zeros((6, 6))
    state_matrix[:3, 3:] = np.eye(3)
    state_matrix[3:, :3] = -mass_inv @ stiffness
    state_matrix[3:, 3:] = -mass_inv @ damping
    input_vector = np.zeros(6)
    input_vector[3:] = mass_inv @ np.array([0.0, 0.0, 1.0])
    force_row = np.zeros(6)
    force_row[0] = KS
    return float(m1), float(k1), float(c1), state_matrix, input_vector, force_row


def discrete_lqi_gain(
    state_matrix: np.ndarray,
    input_vector: np.ndarray,
    force_row: np.ndarray,
    q_force: float,
    q_integral: float,
    r_control: float,
    dt: float,
) -> np.ndarray:
    augmented = np.zeros((7, 7))
    augmented[:6, :6] = state_matrix
    augmented[6, :6] = force_row
    control = np.zeros((7, 1))
    control[:6, 0] = input_vector
    force_selector = np.zeros(7)
    force_selector[:6] = force_row
    cost = q_force * np.outer(force_selector, force_selector)
    cost[6, 6] += q_integral
    effort = np.array([[r_control]])

    discrete_a, discrete_b, _, _, _ = cont2discrete(
        (augmented, control, np.zeros((1, 7)), np.zeros((1, 1))),
        dt,
        method="zoh",
    )
    discrete_a = np.asarray(discrete_a, dtype=float)
    discrete_b = np.asarray(discrete_b, dtype=float).reshape(7, 1)
    riccati = solve_discrete_are(discrete_a, discrete_b, cost, effort)
    gain = np.linalg.solve(
        effort + discrete_b.T @ riccati @ discrete_b,
        discrete_b.T @ riccati @ discrete_a,
    ).reshape(-1)
    closed_loop = discrete_a - discrete_b @ gain.reshape(1, -1)
    spectral_radius = float(np.max(np.abs(np.linalg.eigvals(closed_loop))))
    if not np.isfinite(gain).all() or spectral_radius >= 1.0:
        raise RuntimeError(
            f"discrete LQI is not stabilizing, spectral radius {spectral_radius}"
        )
    return gain


class PantographLQR:
    def __init__(
        self,
        *,
        pantograph: int = 1,
        action_max: float = 100.0,
        dt: float = DT_BASE,
        q_force: float = 1.0,
        q_integral: float = 0.5,
        r_control: float = 2.0,
    ):
        self.action_max = action_max
        self.dt = dt
        self.pantograph = int(pantograph)
        _m1, _, _, state_matrix, input_vector, self._force_row = (
            pantograph_contact_model(pantograph)
        )
        self.gain = discrete_lqi_gain(
            state_matrix,
            input_vector,
            self._force_row,
            q_force,
            q_integral,
            r_control,
            self.dt,
        )
        discrete_a, discrete_b, _, _, _ = cont2discrete(
            (
                state_matrix,
                input_vector.reshape(6, 1),
                np.zeros((1, 6)),
                np.zeros((1, 1)),
            ),
            self.dt,
            method="zoh",
        )
        self._discrete_a = np.asarray(discrete_a, dtype=float)
        self._discrete_b = np.asarray(discrete_b, dtype=float).reshape(6)
        position_var = _POSITION_PROCESS_STD_M**2
        velocity_var = _VELOCITY_PROCESS_STD_M_S**2
        self._process_noise = np.diag(
            [
                position_var,
                position_var,
                position_var,
                velocity_var,
                velocity_var,
                velocity_var,
            ]
        )
        self._measure_var = _FORCE_MEASURE_STD_N**2
        self.reset_state()

    def reset_state(self) -> None:
        self._state = np.zeros(6)
        self._covariance = np.eye(6) * 1e-8
        self._integral = 0.0
        self._applied_force = 0.0

    def _latest_frame(self, observation: np.ndarray) -> np.ndarray:
        obs = np.asarray(observation, dtype=np.float64)
        if obs.ndim == 2:
            obs = obs[-1]
        obs = obs.reshape(-1)
        return obs

    def _update_filter(self, force_error: float) -> None:
        self._state = (
            self._discrete_a @ self._state + self._discrete_b * self._applied_force
        )
        self._covariance = (
            self._discrete_a @ self._covariance @ self._discrete_a.T
            + self._process_noise
        )
        predicted = float(self._force_row @ self._state)
        innovation_var = float(
            self._force_row @ self._covariance @ self._force_row + self._measure_var
        )
        kalman = (self._covariance @ self._force_row) / innovation_var
        self._state = self._state + kalman * (force_error - predicted)
        residual = np.eye(6) - np.outer(kalman, self._force_row)
        self._covariance = (
            residual @ self._covariance @ residual.T
            + self._measure_var * np.outer(kalman, kalman)
        )
        self._covariance = 0.5 * (self._covariance + self._covariance.T)

    def __call__(self, observation: np.ndarray) -> np.ndarray:
        a1, a2, _a3, y13, speed_mps, _previous = map(
            float, self._latest_frame(observation)
        )
        hat_fc = estimated_contact_force(a1, a2, y13, self.pantograph)
        error = target_contact_force(speed_mps * 3.6) - hat_fc
        self._update_filter(hat_fc)
        force = float(-(self.gain[:6] @ self._state + self.gain[6] * self._integral))
        action = float(np.clip(force / self.action_max, -1.0, 1.0))
        if abs(action) < 1.0:
            self._integral -= error * self.dt
        self._applied_force = action * self.action_max
        return np.array([action], dtype=np.float32)
