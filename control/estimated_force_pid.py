"""用弓头运动估计接触力，再做限幅 PID。接触力本身不进控制器。"""

from __future__ import annotations

import math

import numpy as np

from env.procs_core import pantograph_params, target_contact_force


def _positive(name: str, value: float) -> float:
    number = float(value)
    if not math.isfinite(number) or number <= 0.0:
        raise ValueError(f'{name} must be finite and positive, got {value!r}')
    return number


def _nonnegative(name: str, value: float) -> float:
    number = float(value)
    if not math.isfinite(number) or number < 0.0:
        raise ValueError(f'{name} must be finite and non-negative, got {value!r}')
    return number


def lowpass_alpha(cutoff_hz: float, dt: float) -> float:
    """一阶低通的离散系数。cutoff_hz 是 -3 dB 频率。"""
    cutoff_hz = _positive('cutoff_hz', cutoff_hz)
    dt = _positive('dt', dt)
    return 1.0 - math.exp(-2.0 * math.pi * cutoff_hz * dt)


def estimate_contact_force(
    y1: float,
    v1: float,
    a1: float,
    y1_slow: float,
    v1_slow: float,
    target_force: float,
    m1: float,
    k1: float,
    c1: float,
) -> float:
    """由弓头 y1、v1、a1 估计接触力。

    弓头方程（向上为正）是 m1 a1 = -k1 (y1 - y2) - c1 (v1 - v2) - Fc。
    上框架测不到。慢变部分看成弓头自己的低通，静拉伸是 F*/k1：
    y2 ≈ y1_slow + F*/k1，v2 ≈ v1_slow。
    """
    return (
        float(target_force)
        - float(k1) * (float(y1) - float(y1_slow))
        - float(c1) * (float(v1) - float(v1_slow))
        - float(m1) * float(a1)
    )


class EstimatedForcePID:
    """估计力的 PID。主动力加在下框架上，归一化到 [-1, 1]。

    反馈用估计力的低通，避免把弓头加速度的高频噪声送进下框架。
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
        feedback_hz: float = 2.0,
        kp: float = 0.1,
        ki: float = 0.05,
        kd: float = 0.0,
    ):
        self.action_max = _positive('action_max', action_max)
        self.dt = 1.0 / _positive('control_freq', control_freq)
        self.kp = _nonnegative('kp', kp)
        self.ki = _nonnegative('ki', ki)
        self.kd = _nonnegative('kd', kd)
        self._observer_alpha = lowpass_alpha(observer_hz, self.dt)
        self._feedback_alpha = lowpass_alpha(feedback_hz, self.dt)
        m1, _, _, k1, _, _, c1, _, _ = pantograph_params(int(pantograph), pantograph_param_scale)
        self.m1 = float(m1)
        self.k1 = float(k1)
        self.c1 = float(c1)
        self.reset_state()

    def reset_state(self) -> None:
        self._y_slow: float | None = None
        self._v_slow: float | None = None
        self._force_slow: float | None = None
        self._integral = 0.0

    def _latest_frame(self, observation: np.ndarray) -> np.ndarray:
        obs = np.asarray(observation, dtype=np.float64)
        if obs.ndim == 2:
            obs = obs[-1]
        obs = obs.reshape(-1)
        if obs.size < 4 or not np.isfinite(obs[:4]).all():
            raise ValueError(f'observation must start with finite y1, v1, a1, v_train, got {observation!r}')
        return obs

    def __call__(self, observation: np.ndarray) -> np.ndarray:
        y1, v1, a1, speed_mps = map(float, self._latest_frame(observation)[:4])
        if self._y_slow is None or self._v_slow is None:
            self._y_slow = y1
            self._v_slow = v1
        else:
            self._y_slow += self._observer_alpha * (y1 - self._y_slow)
            self._v_slow += self._observer_alpha * (v1 - self._v_slow)
        target = target_contact_force(speed_mps * 3.6)
        estimated = estimate_contact_force(y1, v1, a1, self._y_slow, self._v_slow, target, self.m1, self.k1, self.c1)
        if self._force_slow is None:
            self._force_slow = estimated
            derivative = 0.0
        else:
            updated = self._force_slow + self._feedback_alpha * (estimated - self._force_slow)
            derivative = (updated - self._force_slow) / self.dt
            self._force_slow = updated
        error = target - self._force_slow
        force = self.kp * error + self.ki * self._integral - self.kd * derivative
        action = float(np.clip(force / self.action_max, -1.0, 1.0))
        if abs(action) < 1.0:
            self._integral += error * self.dt
        return np.array([action], dtype=np.float32)
