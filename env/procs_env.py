from typing import Any

import gymnasium as gym
import numpy as np

from .procs_core import (
    DT_BASE,
    N_SKIP_SPANS,
    WEAR_AMPLITUDE,
    WEAR_WAVELENGTH,
    ProcsCore,
    actuator_force,
    target_contact_force,
)

# 弓头、上框架、下框架加速度，弓头−下框架位移，车速，上一步控制力
OBSERVATION_DIM = 6

DIVERGENCE_PENALTY = 1500.0
FORCE_LIMIT_N_AT_OR_BELOW_200 = 300.0
FORCE_LIMIT_N_ABOVE_200 = 350.0


def force_limit_penalty(force_n: float, speed_kmh: float) -> float:
    """速度不超过 200 km/h 时，接触力超过 300 N 罚 (fc-300)^2；更快时超过 350 N 罚 (fc-350)^2。"""
    limit = (
        FORCE_LIMIT_N_AT_OR_BELOW_200
        if float(speed_kmh) <= 200.0
        else FORCE_LIMIT_N_ABOVE_200
    )
    excess = float(force_n) - limit
    return excess * excess if excess > 0.0 else 0.0


class ProcsEnv(gym.Env):
    def __init__(
        self,
        pantograph: int = 1,
        rigid_overhead_contact_system: int = 1,
        NM: int = 200,
        N_spans: int = 30,
        dt_base: float = DT_BASE,
        speed_kmh: float = 200.0,
        speed_range_kmh: tuple[float, float] | None = None,
        irregularity: bool = False,
        wear_amplitude: float = WEAR_AMPLITUDE,
        wear_wavelength: float = WEAR_WAVELENGTH,
        actuator_delta: float = 1.0,
        actuator_bias: float = 0.0,
        skip_spans: int = N_SKIP_SPANS,
        action_max: float = 100.0,
        action_rate_weight: float = 0.01,
        action_penalty_weight: float = 0.01,
        max_newton_iter: int = 10,
        record_eval_trajectory: bool = False,
        history_length: int = 0,
    ):
        super().__init__()

        self.pantograph = pantograph
        self.rigid_overhead_contact_system = rigid_overhead_contact_system
        self.NM = NM
        self.N_spans = N_spans
        self.dt_base = dt_base
        self.speed_kmh = speed_kmh
        self.speed_range_kmh = speed_range_kmh
        self.irregularity = bool(irregularity)
        self.wear_amplitude = float(wear_amplitude)
        self.wear_wavelength = float(wear_wavelength)
        self.actuator_delta = float(actuator_delta)
        self.actuator_bias = float(actuator_bias)
        self.skip_spans = skip_spans
        self.action_max = float(action_max)
        self.action_rate_weight = float(action_rate_weight)
        self.action_penalty_weight = float(action_penalty_weight)
        self.max_newton_iter = max_newton_iter
        self.record_eval_trajectory = bool(record_eval_trajectory)
        self.history_length = parse_history_length(history_length, default=0)

        frame_low = np.array(
            [-500.0, -500.0, -500.0, -1.0, 0.0, -self.action_max], dtype=np.float32
        )
        frame_high = np.array(
            [500.0, 500.0, 500.0, 1.0, 120.0, self.action_max], dtype=np.float32
        )
        if self.history_length:
            obs_low = np.tile(frame_low, (self.history_length, 1))
            obs_high = np.tile(frame_high, (self.history_length, 1))
        else:
            obs_low, obs_high = frame_low, frame_high
        self.observation_space = gym.spaces.Box(obs_low, obs_high, dtype=np.float32)

        # 动作空间：归一化后 [-1, 1]，映射为 ±action_max N，本步直接施加。
        self.action_space = gym.spaces.Box(-1.0, 1.0, shape=(1,), dtype=np.float32)

        self._core: ProcsCore | None = None
        self._previous_action = 0.0
        self.filter_warmup_time_s = np.empty(0, dtype=np.float64)
        self.filter_warmup_force_n = np.empty(0, dtype=np.float64)
        self._history = (
            np.zeros((self.history_length, OBSERVATION_DIM), dtype=np.float32)
            if self.history_length
            else None
        )

    def _sample_speed(self) -> float:
        if self.speed_range_kmh is None:
            return float(self.speed_kmh)
        lo, hi = self.speed_range_kmh
        return float(self.np_random.uniform(lo, hi))

    def _observation(self) -> np.ndarray:
        if self._core is None:
            raise RuntimeError("observation requested before reset()")
        plant = self._core.current_observation().astype(np.float32)
        return np.concatenate(
            (plant, np.array([self._previous_action], dtype=np.float32))
        )

    def _publish(self, frame: np.ndarray) -> np.ndarray:
        history = self._history
        if history is None:
            return frame
        history = np.roll(history, -1, axis=0)
        history[-1] = frame
        self._history = history
        return history.copy()

    def _install_history(self, frames: list[np.ndarray]) -> np.ndarray:
        history = self._history
        if history is None:
            return self._observation()
        stacked = np.empty_like(history)
        if not frames:
            stacked[:] = self._observation()
        else:
            tail = frames[-stacked.shape[0] :]
            pad = stacked.shape[0] - len(tail)
            if pad:
                stacked[:pad] = tail[0]
            stacked[pad:] = np.stack(tail)
        self._history = stacked
        return stacked.copy()

    def _burn_to_window(self) -> list[np.ndarray]:
        self.filter_warmup_time_s = np.empty(0, dtype=np.float64)
        self.filter_warmup_force_n = np.empty(0, dtype=np.float64)
        core = self._core
        if core is None:
            raise RuntimeError("burn requested before the simulator exists")
        burn = core.k_start - 1
        if burn <= 0:
            return []
        if self._history is None:
            hist = core.advance(burn, 0.0)
            if self.record_eval_trajectory:
                self.filter_warmup_time_s = hist["time_s"]
                self.filter_warmup_force_n = hist["contact_force"]
            return []
        keep = min(self.history_length, burn)
        head = burn - keep
        frames: list[np.ndarray] = []
        times: list[np.ndarray] = []
        forces: list[np.ndarray] = []
        if head:
            hist = core.advance(head, 0.0)
            if self.record_eval_trajectory:
                times.append(hist["time_s"])
                forces.append(hist["contact_force"])
        for _ in range(keep):
            hist = core.advance(1, 0.0)
            if self.record_eval_trajectory:
                times.append(hist["time_s"])
                forces.append(hist["contact_force"])
            frames.append(self._observation())
        if times:
            self.filter_warmup_time_s = np.concatenate(times)
            self.filter_warmup_force_n = np.concatenate(forces)
        return frames

    def reset(
        self, *, seed: int | None = None, options: dict[str, Any] | None = None
    ) -> tuple[np.ndarray, dict]:
        super().reset(seed=seed)
        speed = self._sample_speed()

        if self._core is None:
            self._core = ProcsCore(
                rigid_overhead_contact_system=self.rigid_overhead_contact_system,
                pantograph=self.pantograph,
                speed_kmh=speed,
                NM=self.NM,
                N_spans=self.N_spans,
                dt_base=self.dt_base,
                irregularity=self.irregularity,
                wear_amplitude=self.wear_amplitude,
                wear_wavelength=self.wear_wavelength,
                max_newton_iter=self.max_newton_iter,
                skip_spans=self.skip_spans,
            )
        else:
            self._core.reset(speed_kmh=speed, wear_amplitude=self.wear_amplitude)

        self._previous_action = 0.0
        obs = self._install_history(self._burn_to_window())
        remaining = self._core.k_end - self._core.k
        info = {
            "F0_N": float(self._core.F0),
            "speed_kmh": float(self._core.speed_kmh),
            "target_Fc_N": target_contact_force(self._core.speed_kmh),
            "n_control_steps": remaining,
        }
        return obs, info

    def step(self, action: np.ndarray) -> tuple[np.ndarray, float, bool, bool, dict]:
        if self._core is None:
            raise RuntimeError("step() called before reset()")

        action = np.asarray(action, dtype=np.float32)
        normalized_action = float(np.clip(action.reshape(-1)[0], -1.0, 1.0))
        f3 = normalized_action * self.action_max
        u = actuator_force(f3, self.actuator_delta, self.actuator_bias)

        try:
            hist = self._core.advance(1, u)
        except (FloatingPointError, ValueError):
            return self._divergence_step(f3)

        if hist["n_actual"] == 0:
            # 这一步没有推进仿真，观测仍对应当前状态和产生它的动作
            if self._history is not None:
                return self._history.copy(), 0.0, False, True, {}
            return self._observation(), 0.0, False, True, {}

        force_n = float(hist["contact_force"][0])
        signed_n = float(hist["contact_force_signed"][0])
        if not (
            np.isfinite(force_n)
            and np.isfinite(self._core.current_observation()).all()
        ):
            return self._divergence_step(f3)

        # reward function
        target_force = target_contact_force(self._core.speed_kmh)
        force_mse = (force_n - target_force) ** 2
        loss_penalty = min(signed_n, 0.0) ** 2
        limit_penalty = force_limit_penalty(force_n, self._core.speed_kmh)
        action_penalty = self.action_penalty_weight * (
            (self.action_max * normalized_action) ** 2
        )
        action_delta = f3 - self._previous_action
        action_rate_penalty = self.action_rate_weight * (action_delta**2)

        reward = -(
            force_mse
            + loss_penalty
            + limit_penalty
            + action_penalty
            + action_rate_penalty
        )

        self._previous_action = f3
        obs = self._publish(self._observation())

        terminated = False
        truncated = self._core.done()

        info = {
            "force_mse": force_mse,
            "force_limit_penalty": limit_penalty,
            "action_penalty": action_penalty,
            "action_rate_penalty": action_rate_penalty,
        }
        if self.record_eval_trajectory:
            info["trajectory_time_s"] = hist["time_s"]
            info["trajectory_position_m"] = hist["position_m"]
            info["trajectory_contact_force_N"] = hist["contact_force"].astype(
                np.float64, copy=False
            )
            info["trajectory_control_force_N"] = np.array([u], dtype=np.float64)
        return obs, float(reward), terminated, truncated, info

    def _divergence_step(self, f3: float):
        self._previous_action = f3
        frame = self._observation()
        if not np.isfinite(frame).all():
            frame = np.zeros_like(frame)
        obs = self._publish(frame)
        return (
            obs,
            -DIVERGENCE_PENALTY,
            True,
            False,
            {"diverged": True, "reason": "contact_nonconvergence"},
        )

    def close(self) -> None:
        return None


def parse_history_length(value, *, default: int = 0) -> int:
    if value is None:
        return default
    return int(value)
