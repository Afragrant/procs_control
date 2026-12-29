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

# 接触迭代失败时终止并给出的惩罚。须大于当前奖励下打满动作跑完整段的代价。
DIVERGENCE_PENALTY = 5000.0
FORCE_LIMIT_N_AT_OR_BELOW_200 = 300.0
FORCE_LIMIT_N_ABOVE_200 = 350.0
DEFAULT_ACTION_WEIGHT = 0.1
# 低于目标的相对误差权重大于高于目标的权重，避免靠降低平均接触力减小绝对波动。
DEFAULT_FORCE_BELOW_WEIGHT = 1.7
DEFAULT_FORCE_ABOVE_WEIGHT = 1.0
# 与 MuJoCo 一样：物理积分步长和策略控制步长分开。
DEFAULT_FRAME_SKIP = 1


def force_limit_n(speed_kmh: float) -> float:
    return (
        FORCE_LIMIT_N_AT_OR_BELOW_200
        if float(speed_kmh) <= 200.0
        else FORCE_LIMIT_N_ABOVE_200
    )


def force_limit_penalty(
    force_n: float | np.ndarray, speed_kmh: float
) -> float | np.ndarray:
    """速度不超过 200 km/h 时上限 300 N，更快时上限 350 N；超限罚相对超出量的平方。"""
    limit = force_limit_n(speed_kmh)
    force = np.asarray(force_n, dtype=np.float64)
    penalty = np.square(np.maximum(force - limit, 0.0) / limit)
    if penalty.ndim == 0:
        return float(penalty)
    return penalty


def contact_tracking_penalty(
    force_n: float | np.ndarray,
    target_force: float,
    *,
    force_below_weight: float = DEFAULT_FORCE_BELOW_WEIGHT,
    force_above_weight: float = DEFAULT_FORCE_ABOVE_WEIGHT,
) -> float | np.ndarray:
    """相对目标接触力的平方误差。低于目标乘 force_below_weight，高于目标乘 force_above_weight。"""
    relative = (np.asarray(force_n, dtype=np.float64) - float(target_force)) / float(
        target_force
    )
    penalty = float(force_below_weight) * np.square(np.minimum(relative, 0.0))
    penalty = penalty + float(force_above_weight) * np.square(np.maximum(relative, 0.0))
    if np.ndim(penalty) == 0:
        return float(penalty)
    return penalty


def parse_frame_skip(value, *, default: int = DEFAULT_FRAME_SKIP) -> int:
    if value is None:
        return default
    frame_skip = int(value)
    return frame_skip


def control_dt(env_kwargs: dict | None = None, *, dt_base: float = DT_BASE) -> float:
    kwargs = env_kwargs or {}
    physics_dt = float(kwargs.get("dt_base", dt_base))
    frame_skip = parse_frame_skip(kwargs.get("frame_skip"), default=DEFAULT_FRAME_SKIP)
    return physics_dt * frame_skip


class ProcsEnv(gym.Env):
    def __init__(
        self,
        pantograph: int = 1,
        rigid_overhead_contact_system: int = 1,
        NM: int = 200,
        N_spans: int = 30,
        dt_base: float = DT_BASE,
        frame_skip: int = DEFAULT_FRAME_SKIP,
        speed_kmh: float = 200.0,
        speed_range_kmh: tuple[float, float] | None = None,
        irregularity: bool = False,
        wear_amplitude: float = WEAR_AMPLITUDE,
        wear_wavelength: float = WEAR_WAVELENGTH,
        actuator_delta: float = 1.0,
        actuator_bias: float = 0.0,
        skip_spans: int = N_SKIP_SPANS,
        action_max: float = 100.0,
        force_below_weight: float = DEFAULT_FORCE_BELOW_WEIGHT,
        force_above_weight: float = DEFAULT_FORCE_ABOVE_WEIGHT,
        action_rate_weight: float = DEFAULT_ACTION_WEIGHT,
        action_penalty_weight: float = DEFAULT_ACTION_WEIGHT,
        max_newton_iter: int = 10,
        record_eval_trajectory: bool = False,
        history_length: int = 0,
    ):
        super().__init__()

        self.pantograph = pantograph
        self.rigid_overhead_contact_system = rigid_overhead_contact_system
        self.NM = NM
        self.N_spans = N_spans
        self.dt_base = float(dt_base)
        if not np.isfinite(self.dt_base) or self.dt_base <= 0.0:
            raise ValueError(f"dt_base must be positive and finite, got {dt_base!r}")
        self.frame_skip = parse_frame_skip(frame_skip)
        self.speed_kmh = speed_kmh
        self.speed_range_kmh = speed_range_kmh
        self.irregularity = bool(irregularity)
        self.wear_amplitude = float(wear_amplitude)
        self.wear_wavelength = float(wear_wavelength)
        self.actuator_delta = float(actuator_delta)
        self.actuator_bias = float(actuator_bias)
        self.skip_spans = skip_spans
        self.action_max = float(action_max)
        self.force_below_weight = float(force_below_weight)
        self.force_above_weight = float(force_above_weight)
        self.action_rate_weight = float(action_rate_weight)
        self.action_penalty_weight = float(action_penalty_weight)
        self.max_newton_iter = max_newton_iter
        self.record_eval_trajectory = bool(record_eval_trajectory)
        self.history_length = parse_history_length(history_length, default=0)
        self.metadata = {
            "render_modes": [],
            "render_fps": int(np.round(1.0 / self.dt)),
        }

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

        # 动作空间：归一化后 [-1, 1]，映射为 ±action_max N，本控制步内保持不变。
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

    @property
    def dt(self) -> float:
        return self.frame_skip * self.dt_base

    def _sample_speed(self) -> float:
        if self.speed_range_kmh is None:
            return float(self.speed_kmh)
        lo, hi = self.speed_range_kmh
        return float(self.np_random.uniform(lo, hi))

    def _get_obs(self) -> np.ndarray:
        if self._core is None:
            raise RuntimeError("observation requested before reset()")
        plant = self._core.current_observation().astype(np.float32)
        return np.concatenate(
            (plant, np.array([self._previous_action], dtype=np.float32))
        )

    def _observation(self) -> np.ndarray:
        return self._get_obs()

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
            return self._get_obs()
        stacked = np.empty_like(history)
        if not frames:
            stacked[:] = self._get_obs()
        else:
            tail = frames[-stacked.shape[0] :]
            pad = stacked.shape[0] - len(tail)
            if pad:
                stacked[:pad] = tail[0]
            stacked[pad:] = np.stack(tail)
        self._history = stacked
        return stacked.copy()

    def _append_warmup(
        self, hist: dict, times: list[np.ndarray], forces: list[np.ndarray]
    ) -> None:
        if not self.record_eval_trajectory:
            return
        times.append(hist["time_s"])
        forces.append(hist["contact_force"])

    def _burn_to_window(self) -> list[np.ndarray]:
        self.filter_warmup_time_s = np.empty(0, dtype=np.float64)
        self.filter_warmup_force_n = np.empty(0, dtype=np.float64)
        core = self._core
        if core is None:
            raise RuntimeError("burn requested before the simulator exists")
        burn = core.k_start - 1
        if burn <= 0:
            return []
        times: list[np.ndarray] = []
        forces: list[np.ndarray] = []
        if self._history is None:
            hist = core.advance(burn, 0.0)
            self._append_warmup(hist, times, forces)
            if times:
                self.filter_warmup_time_s = np.concatenate(times)
                self.filter_warmup_force_n = np.concatenate(forces)
            return []

        # 历史窗按控制步取样：每个控制步推进 frame_skip 个积分步。
        keep_physics = min(burn, self.history_length * self.frame_skip)
        head = burn - keep_physics
        frames: list[np.ndarray] = []
        if head:
            hist = core.advance(head, 0.0)
            self._append_warmup(hist, times, forces)
        remaining = keep_physics
        while remaining:
            n_frames = min(self.frame_skip, remaining)
            hist = core.advance(n_frames, 0.0)
            self._append_warmup(hist, times, forces)
            remaining -= n_frames
            frames.append(self._get_obs())
        if times:
            self.filter_warmup_time_s = np.concatenate(times)
            self.filter_warmup_force_n = np.concatenate(forces)
        return frames

    def do_simulation(self, ctrl: float, n_frames: int) -> dict:
        if self._core is None:
            raise RuntimeError("simulation step requested before reset()")
        return self._core.advance(int(n_frames), float(ctrl))

    def _n_control_steps_remaining(self) -> int:
        if self._core is None:
            return 0
        remaining = int(self._core.k_end - self._core.k)
        if remaining <= 0:
            return 0
        return int(np.ceil(remaining / self.frame_skip))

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
        info = {
            "F0_N": float(self._core.F0),
            "speed_kmh": float(self._core.speed_kmh),
            "target_Fc_N": target_contact_force(self._core.speed_kmh),
            "n_control_steps": self._n_control_steps_remaining(),
            "dt": float(self.dt),
            "dt_base": float(self.dt_base),
            "frame_skip": int(self.frame_skip),
        }
        return obs, info

    def _contact_costs(
        self, force_n: np.ndarray, signed_n: np.ndarray
    ) -> tuple[float, float, float]:
        if self._core is None:
            raise RuntimeError("contact costs requested before reset()")
        force = np.asarray(force_n, dtype=np.float64).reshape(-1)
        signed = np.asarray(signed_n, dtype=np.float64).reshape(-1)
        target_force = target_contact_force(self._core.speed_kmh)
        force_mse = float(
            np.sum(
                contact_tracking_penalty(
                    force,
                    target_force,
                    force_below_weight=self.force_below_weight,
                    force_above_weight=self.force_above_weight,
                )
            )
        )
        loss_penalty = float(np.sum((np.minimum(signed, 0.0) / target_force) ** 2))
        limit_penalty = float(np.sum(force_limit_penalty(force, self._core.speed_kmh)))
        return force_mse, loss_penalty, limit_penalty

    def control_cost(self, normalized_action: float) -> float:
        return self.action_penalty_weight * (float(normalized_action) ** 2)

    def _previous_normalized_action(self) -> float:
        if self.action_max == 0.0:
            return 0.0
        return float(self._previous_action) / self.action_max

    def _get_rew(
        self,
        force_n: np.ndarray,
        signed_n: np.ndarray,
        normalized_action: float,
    ) -> tuple[float, dict[str, float]]:
        force_mse, loss_penalty, limit_penalty = self._contact_costs(force_n, signed_n)
        action_penalty = self.control_cost(normalized_action)
        action_delta = float(normalized_action) - self._previous_normalized_action()
        action_rate_penalty = self.action_rate_weight * (action_delta**2)

        reward_force = -force_mse
        reward_loss = -loss_penalty
        reward_limit = -limit_penalty
        reward_ctrl = -action_penalty
        reward_rate = -action_rate_penalty
        reward = reward_force + reward_loss + reward_limit + reward_ctrl + reward_rate

        reward_info = {
            "force_mse": force_mse,
            "force_loss_penalty": loss_penalty,
            "force_limit_penalty": limit_penalty,
            "action_penalty": action_penalty,
            "action_rate_penalty": action_rate_penalty,
            "reward_force": reward_force,
            "reward_loss": reward_loss,
            "reward_limit": reward_limit,
            "reward_ctrl": reward_ctrl,
            "reward_rate": reward_rate,
        }
        return float(reward), reward_info

    def step(self, action: np.ndarray) -> tuple[np.ndarray, float, bool, bool, dict]:
        if self._core is None:
            raise RuntimeError("step() called before reset()")

        action = np.asarray(action, dtype=np.float32)
        normalized_action = float(np.clip(action.reshape(-1)[0], -1.0, 1.0))
        f3 = normalized_action * self.action_max
        u = actuator_force(f3, self.actuator_delta, self.actuator_bias)

        remaining = int(self._core.k_end - self._core.k)
        n_frames = min(self.frame_skip, max(remaining, 0))
        try:
            hist = self.do_simulation(u, n_frames)
        except (FloatingPointError, ValueError):
            return self._divergence_step(f3)

        if hist["n_actual"] == 0:
            # 这一步没有推进仿真，观测仍对应当前状态和产生它的动作
            if self._history is not None:
                return self._history.copy(), 0.0, False, True, {}
            return self._get_obs(), 0.0, False, True, {}

        force_n = np.asarray(hist["contact_force"], dtype=np.float64)
        signed_n = np.asarray(hist["contact_force_signed"], dtype=np.float64)
        if not (
            np.isfinite(force_n).all()
            and np.isfinite(signed_n).all()
            and np.isfinite(self._core.current_observation()).all()
        ):
            return self._divergence_step(f3)

        reward, reward_info = self._get_rew(
            force_n,
            signed_n,
            normalized_action,
        )

        self._previous_action = f3
        obs = self._publish(self._get_obs())

        terminated = False
        truncated = self._core.done()

        info = {
            **reward_info,
            "dt": float(self.dt),
            "n_frames": int(hist["n_actual"]),
        }
        if self.record_eval_trajectory:
            n_actual = int(hist["n_actual"])
            info["trajectory_time_s"] = hist["time_s"]
            info["trajectory_position_m"] = hist["position_m"]
            info["trajectory_contact_force_N"] = force_n.astype(np.float64, copy=False)
            info["trajectory_control_force_N"] = np.full(n_actual, u, dtype=np.float64)
        return obs, float(reward), terminated, truncated, info

    def _divergence_step(self, f3: float):
        self._previous_action = f3
        frame = self._get_obs()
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
