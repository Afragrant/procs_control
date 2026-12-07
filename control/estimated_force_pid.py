from __future__ import annotations

import numpy as np

from env.procs_core import DT_BASE, estimated_contact_force, target_contact_force


class EstimatedForcePID:
    def __init__(
        self,
        pantograph: int = 1,
        action_max: float = 100.0,
        dt: float = DT_BASE,
        kp: float = 0.1,
        ki: float = 0.05,
        kd: float = 0.0,
    ):
        self.action_max = action_max
        self.dt = dt
        self.kp = kp
        self.ki = ki
        self.kd = kd
        self.pantograph = int(pantograph)
        self.reset_state()

    def reset_state(self) -> None:
        self._measured_prev: float | None = None
        self._integral = 0.0

    def _latest_frame(self, observation: np.ndarray) -> np.ndarray:
        obs = np.asarray(observation, dtype=np.float64)
        if obs.ndim == 2:
            obs = obs[-1]
        obs = obs.reshape(-1)
        return obs

    def __call__(self, observation: np.ndarray) -> np.ndarray:
        a1, a2, _a3, y13, speed_mps, _previous = self._latest_frame(observation)
        hat_fc = estimated_contact_force(a1, a2, y13, self.pantograph)
        if self._measured_prev is None:
            derivative = 0.0
        else:
            derivative = (hat_fc - self._measured_prev) / self.dt
        self._measured_prev = hat_fc
        error = target_contact_force(float(speed_mps) * 3.6) - hat_fc
        force = self.kp * error + self.ki * self._integral - self.kd * derivative
        action = float(np.clip(force / self.action_max, -1.0, 1.0))
        if abs(force) < self.action_max or force * error < 0.0:
            self._integral += error * self.dt
        return np.array([action], dtype=np.float32)
