"""三质量受电弓的离散 LQI。接触力测量不进控制器。

下框架主动力到接触力的相位在跨距频率（约 7–10 Hz）接近 −180°。
反馈若追这段，会把波动放大。送进 LQR 的是弓头运动估计力的低通，
积分通道保住均值，状态反馈只处理这个通带里的误差。
"""

from __future__ import annotations

import math

import numpy as np
from scipy.linalg import solve_discrete_are
from scipy.signal import cont2discrete

from control.estimated_force_pid import estimate_contact_force, lowpass_alpha
from env.procs_core import KS, pantograph_params, target_contact_force

# 每步过程噪声。位置噪声远小于接触刚度对应的力误差，避免把跨距运动当成穿透。
_POSITION_PROCESS_STD_M = 1e-5
_VELOCITY_PROCESS_STD_M_S = 1e-4
# 估计力相对模型输出的标准差。弓头平衡是近似，不是接触力传感器。
_FORCE_MEASURE_STD_N = 4.0


def _positive(name: str, value: float) -> float:
    number = float(value)
    if not math.isfinite(number) or number <= 0.0:
        raise ValueError(f'{name} must be finite and positive, got {value!r}')
    return number


def pantograph_contact_model(pantograph: int, pantograph_param_scale: dict[str, float] | None):
    """受电弓加接触刚度后的连续状态空间。状态 [y1, y2, y3, v1, v2, v3]，输入是下框架力。"""
    m1, m2, m3, k1, k2, k3, c1, c2, c3 = pantograph_params(int(pantograph), pantograph_param_scale)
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
    # 模型里接触线位移取平衡点。力偏差就是 KS * y1，和弓头力平衡一致。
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
    """增广积分后的离散 LQR 增益。控制律是 u = -gain @ [x, ξ]，ξ 积分力误差。"""
    q_force = _positive('q_force', q_force)
    q_integral = _positive('q_integral', q_integral)
    r_control = _positive('r_control', r_control)
    dt = _positive('dt', dt)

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
        method='zoh',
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
        raise RuntimeError(f'discrete LQI is not stabilizing, spectral radius {spectral_radius}')
    return gain


class PantographLQR:
    """估计力的离散 LQI。主动力加在下框架上，归一化到 [-1, 1]。

    观测只用 y1、v1、a1 和车速。上框架用低通代替，估计力再低通后才进入卡尔曼滤波和积分。
    输出饱和时停止积分。
    """

    def __init__(
        self,
        *,
        pantograph: int = 1,
        pantograph_param_scale: dict[str, float] | None = None,
        action_max: float = 100.0,
        control_freq: float = 100.0,
        observer_hz: float = 2.0,
        feedback_hz: float = 2.5,
        q_force: float = 1.0,
        q_integral: float = 0.5,
        r_control: float = 2.0,
    ):
        self.action_max = _positive('action_max', action_max)
        self.dt = 1.0 / _positive('control_freq', control_freq)
        self._observer_alpha = lowpass_alpha(observer_hz, self.dt)
        self._feedback_alpha = lowpass_alpha(feedback_hz, self.dt)
        self.m1, self.k1, self.c1, state_matrix, input_vector, self._force_row = pantograph_contact_model(
            pantograph, pantograph_param_scale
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
            (state_matrix, input_vector.reshape(6, 1), np.zeros((1, 6)), np.zeros((1, 1))),
            self.dt,
            method='zoh',
        )
        self._discrete_a = np.asarray(discrete_a, dtype=float)
        self._discrete_b = np.asarray(discrete_b, dtype=float).reshape(6)
        position_var = _POSITION_PROCESS_STD_M**2
        velocity_var = _VELOCITY_PROCESS_STD_M_S**2
        self._process_noise = np.diag(
            [position_var, position_var, position_var, velocity_var, velocity_var, velocity_var]
        )
        self._measure_var = _FORCE_MEASURE_STD_N**2
        self.reset_state()

    def reset_state(self) -> None:
        self._y_slow: float | None = None
        self._v_slow: float | None = None
        self._force_slow: float | None = None
        self._state = np.zeros(6)
        self._covariance = np.eye(6) * 1e-8
        self._integral = 0.0
        self._applied_force = 0.0

    def _latest_frame(self, observation: np.ndarray) -> np.ndarray:
        obs = np.asarray(observation, dtype=np.float64)
        if obs.ndim == 2:
            obs = obs[-1]
        obs = obs.reshape(-1)
        if obs.size < 4 or not np.isfinite(obs[:4]).all():
            raise ValueError(f'observation must start with finite y1, v1, a1, v_train, got {observation!r}')
        return obs

    def _update_filter(self, force_error: float) -> None:
        self._state = self._discrete_a @ self._state + self._discrete_b * self._applied_force
        self._covariance = self._discrete_a @ self._covariance @ self._discrete_a.T + self._process_noise
        predicted = float(self._force_row @ self._state)
        innovation_var = float(self._force_row @ self._covariance @ self._force_row + self._measure_var)
        kalman = (self._covariance @ self._force_row) / innovation_var
        self._state = self._state + kalman * (force_error - predicted)
        residual = np.eye(6) - np.outer(kalman, self._force_row)
        self._covariance = residual @ self._covariance @ residual.T + self._measure_var * np.outer(kalman, kalman)
        self._covariance = 0.5 * (self._covariance + self._covariance.T)

    def __call__(self, observation: np.ndarray) -> np.ndarray:
        y1, v1, a1, speed_mps = map(float, self._latest_frame(observation)[:4])
        if self._y_slow is None or self._v_slow is None or self._force_slow is None:
            self._y_slow = y1
            self._v_slow = v1
            self._force_slow = 0.0
            self._applied_force = 0.0
            return np.zeros(1, dtype=np.float32)

        self._y_slow += self._observer_alpha * (y1 - self._y_slow)
        self._v_slow += self._observer_alpha * (v1 - self._v_slow)
        target = target_contact_force(speed_mps * 3.6)
        estimated = estimate_contact_force(y1, v1, a1, self._y_slow, self._v_slow, target, self.m1, self.k1, self.c1)
        raw_error = estimated - target
        self._force_slow += self._feedback_alpha * (raw_error - self._force_slow)
        self._update_filter(self._force_slow)
        force = float(-(self.gain[:6] @ self._state + self.gain[6] * self._integral))
        action = float(np.clip(force / self.action_max, -1.0, 1.0))
        if abs(action) < 1.0:
            self._integral += self._force_slow * self.dt
        self._applied_force = action * self.action_max
        return np.array([action], dtype=np.float32)
