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
# 训练奖励整体缩小，五项相对权重不变。info 里的力/动作代价仍是未缩放的牛顿平方。
REWARD_SCALE = 1.0e-3
FORCE_LIMIT_N_AT_OR_BELOW_200 = 300.0
FORCE_LIMIT_N_ABOVE_200 = 350.0
# 与 MuJoCo 一样：物理积分步长和策略控制步长分开。
DEFAULT_FRAME_SKIP = 1


def force_limit_penalty(force_n: float, speed_kmh: float) -> float:
    """速度不超过 200 km/h 时，接触力超过 300 N 罚 (fc-300)^2；更快时超过 350 N 罚 (fc-350)^2。"""
    limit = (
        FORCE_LIMIT_N_AT_OR_BELOW_200
        if float(speed_kmh) <= 200.0
        else FORCE_LIMIT_N_ABOVE_200
    )
    excess = float(force_n) - limit
    return excess * excess if excess > 0.0 else 0.0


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
    metadata: dict[str, Any] = {"render_modes": []}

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
        self.action_rate_weight = float(action_rate_weight)
        self.action_penalty_weight = float(action_penalty_weight)
        self.max_newton_iter = max_newton_iter
        self.record_eval_trajectory = bool(record_eval_trajectory)
        self.history_length = parse_history_length(history_length, default=0)
        self.metadata = {
            **self.metadata,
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
        """保持控制力 ``ctrl``，推进 ``n_frames`` 个物理积分步。"""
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
        self, force_n: float, signed_n: float
    ) -> tuple[float, float, float]:
        """用控制步结束时的瞬时接触力，与 MuJoCo 读取步末状态一致。"""
        target_force = target_contact_force(self._core.speed_kmh)
        force_mse = (float(force_n) - target_force) ** 2
        loss_penalty = min(float(signed_n), 0.0) ** 2
        limit_penalty = force_limit_penalty(float(force_n), self._core.speed_kmh)
        return force_mse, loss_penalty, limit_penalty

    def control_cost(self, normalized_action: float) -> float:
        """动作幅度代价。MuJoCo 用 ``||action||^2``；这里仍按物理控制力平方计。"""
        return self.action_penalty_weight * (
            (self.action_max * float(normalized_action)) ** 2
        )

    def _get_rew(
        self,
        force_n: float,
        signed_n: float,
        normalized_action: float,
        f3: float,
    ) -> tuple[float, dict[str, float]]:
        force_mse, loss_penalty, limit_penalty = self._contact_costs(force_n, signed_n)
        action_penalty = self.control_cost(normalized_action)
        action_delta = float(f3) - self._previous_action
        action_rate_penalty = self.action_rate_weight * (action_delta**2)

        reward_force = -REWARD_SCALE * force_mse
        reward_loss = -REWARD_SCALE * loss_penalty
        reward_limit = -REWARD_SCALE * limit_penalty
        reward_ctrl = -REWARD_SCALE * action_penalty
        reward_rate = -REWARD_SCALE * action_rate_penalty
        reward = reward_force + reward_loss + reward_limit + reward_ctrl + reward_rate

        reward_info = {
            "force_mse": force_mse,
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
            float(force_n[-1]),
            float(signed_n[-1]),
            normalized_action,
            f3,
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
            -REWARD_SCALE * DIVERGENCE_PENALTY,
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
