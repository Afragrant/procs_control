from __future__ import annotations

import argparse
import csv
import math
import os
from contextlib import ExitStack
from datetime import datetime
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.font_manager import FontProperties

from env.procs_env import ProcsEnv, parse_history_length
from utils.env_utils import (
    DEFAULT_CUTOFF_HZ,
    contact_force_psd,
    contact_force_spf_metrics,
    filtered_contact_force_window,
)

_CJK = FontProperties(family="Noto Sans CJK SC", size=10)

FINAL_MODEL_NAME = "final_train_model.pth"
BEST_MODEL_DIR = "best"
BEST_ANY_MODEL_DIR = "best_any"
BEST_MODEL_NAME = "best_model.pth"
EVAL_SPEEDS_KMH = (180.0, 200.0, 220.0)
EVAL_SEED = 1
PERIODIC_EVAL_SEEDS = (1, 101, 202)

TRAJECTORY_FIELDS = (
    "speed_kmh",
    "policy",
    "sample_index",
    "time_s",
    "position_m",
    "contact_force_N",
    "control_force_N",
    "target_force_N",
)
PSD_FIELDS = (
    "speed_kmh",
    "policy",
    "freq_Hz",
    "spatial_frequency_1_per_m",
    "psd_N2_Hz",
    "psd_N2_per_m",
)

POLICY_PLOT_STYLES = {
    "mlp_sac": {"label": "MLP-SAC", "color": "C0"},
    "sac": {"label": "SAC", "color": "C3"},
    "pid": {"label": "PID", "color": "C4"},
    "lqr": {"label": "LQR", "color": "C6"},
    "lstm_sac": {"label": "LSTM-SAC", "color": "C1"},
    "recurrent_sac": {"label": "Recurrent-SAC", "color": "C5"},
    "zero_control": {"label": "zero control", "color": "C2"},
}


def compute_contact_force_sample_stats(
    contact_force: np.ndarray,
) -> dict[str, float | int]:
    fc = np.asarray(contact_force, dtype=np.float64)
    if fc.size == 0:
        return {
            "fc_mean_N": float("nan"),
            "n_samples": 0,
        }
    return {
        "fc_mean_N": float(fc.mean()),
        "n_samples": int(fc.size),
    }


def _append_trajectory_samples(step_info: dict, trajectory: dict[str, list]) -> int:
    contact_force = step_info.get("trajectory_contact_force_N")
    if contact_force is None:
        return 0
    n_samples = int(np.asarray(contact_force).size)
    if n_samples == 0:
        return 0
    trajectory["time_s"].extend(
        np.asarray(step_info["trajectory_time_s"], dtype=np.float64).tolist()
    )
    trajectory["position_m"].extend(
        np.asarray(step_info["trajectory_position_m"], dtype=np.float64).tolist()
    )
    trajectory["contact_force_N"].extend(
        np.asarray(contact_force, dtype=np.float64).tolist()
    )
    trajectory["control_force_N"].extend(
        np.asarray(step_info["trajectory_control_force_N"], dtype=np.float64).tolist()
    )
    return n_samples


def validate_sac_test_model(command: str, model: str | None) -> None:
    if command == "eval" and not model:
        raise ValueError("eval requires --model <checkpoint>")


def validate_lstm_sac_test_model(
    command: str, model: str | None, *, label: str = "lstm-sac"
) -> None:
    if command == "eval" and not model:
        raise ValueError(f"eval requires --model <{label}-checkpoint>")


# 保证训练真的能更新一次网络
def validate_sac_training_steps(
    command: str,
    running_steps: int,
    parallels: int,
    *,
    start_training: int = 0,
    training_frequency: int = 1,
) -> None:
    if command == "eval":
        return
    interval = math.lcm(parallels, training_frequency)
    first_update_step = (start_training // interval + 1) * interval


def validate_device(device) -> None:
    requested = torch.device(str(device))
    if requested.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(f"{requested} was requested, but CUDA is not available")


def print_device(agent) -> None:
    param_device = next(agent.policy.parameters()).device
    print(f"CUDA available: {torch.cuda.is_available()}")
    print(f"config.device: {agent.config.device}")
    print(f"policy device: {param_device}")
    print("environment workers: CPU (NumPy/SciPy)")


def assert_spaces(envs, *, obs_shape: tuple[int, ...]) -> None:
    actual_obs = tuple(envs.observation_spec_unbatched["observation"].shape)
    act_shape = tuple(envs.action_spec_unbatched.shape)
    print(f"vec env observation_spec.shape={actual_obs} action_spec.shape={act_shape}")
    if actual_obs != obs_shape or act_shape != (1,):
        raise RuntimeError(
            f"expected obs {obs_shape} and action (1,), got {actual_obs} and {act_shape}"
        )


def configure_speed_run(config, speed: float | None = None) -> tuple[dict, str]:
    env_kwargs = dict(getattr(config, "env_kwargs", {}) or {})
    if speed is not None:
        env_kwargs.update(speed_kmh=float(speed), speed_range_kmh=None)

    speed_range = env_kwargs.get("speed_range_kmh")
    if speed_range is None:
        train_speed = float(env_kwargs.get("speed_kmh", 250.0))
        if not math.isfinite(train_speed) or train_speed <= 0:
            raise ValueError(
                f"speed must be a positive finite number, got {train_speed}"
            )
        env_kwargs["speed_kmh"] = train_speed
        speed_dir = f"{train_speed:g}kmh"
    else:
        if len(speed_range) != 2:
            raise ValueError(
                f"speed_range_kmh must contain two values, got {speed_range!r}"
            )
        low, high = map(float, speed_range)
        if (
            not all(math.isfinite(value) and value > 0 for value in (low, high))
            or low > high
        ):
            raise ValueError(f"invalid speed_range_kmh: {speed_range!r}")
        env_kwargs["speed_range_kmh"] = [low, high]
        speed_dir = f"{low:g}-{high:g}kmh"

    config.env_kwargs = env_kwargs
    config.log_dir = str(Path(config.log_dir) / speed_dir)
    config.model_dir = str(Path(config.model_dir) / speed_dir)
    return env_kwargs, speed_dir


def add_robustness_arguments(parser: argparse.ArgumentParser) -> None:
    """接触线不平顺和作动器衰减。不传则沿用配置，训练默认是理想线路、作动器不衰减。"""
    parser.add_argument(
        "--irregularity",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="接触线不平顺开关。只传 --wear-amplitude 时也会打开。",
    )
    parser.add_argument(
        "--WEAR_AMPLITUDE",
        "--wear-amplitude",
        dest="wear_amplitude",
        type=float,
        default=None,
        help="不平顺幅值 A_w，单位 m。0.5/1/2 mm 写成 0.0005、0.001、0.002。",
    )
    parser.add_argument(
        "--WEAR_WAVELENGTH",
        "--wear-wavelength",
        dest="wear_wavelength",
        type=float,
        default=None,
        help="不平顺波长 λ_w，单位 m。三组实验都是 0.6。",
    )
    parser.add_argument(
        "--actuator-delta",
        type=float,
        default=None,
        help="作动器效能 δ，实际力 u=δ*f3+v。1 表示不衰减。实验用 0.8 和 0.5。",
    )
    parser.add_argument(
        "--actuator-bias",
        type=float,
        default=None,
        help="附加偏差 v，单位 N。实际力 u=δ*f3+v。可以为负，0 表示没有偏差。",
    )
    parser.add_argument(
        "--pantograph",
        type=int,
        default=None,
        help="受电弓型号。1 DSA380，2 DSA250，3 TSG18F。不传则沿用配置；配置未写时环境默认 1。",
    )
    parser.add_argument(
        "--catenary",
        type=int,
        default=None,
        help="刚性接触网型号 1–3。1 跨距 8 m，2 跨距 8.5 m，3 跨距 8 m。默认 3。",
    )


def configure_irregularity(
    env_kwargs: dict,
    *,
    irregularity: bool | None = None,
    wear_amplitude: float | None = None,
    wear_wavelength: float | None = None,
) -> dict:
    kwargs = dict(env_kwargs)
    if wear_amplitude is not None:
        kwargs["wear_amplitude"] = float(wear_amplitude)
    if wear_wavelength is not None:
        kwargs["wear_wavelength"] = float(wear_wavelength)
    if irregularity is not None:
        kwargs["irregularity"] = irregularity
    elif wear_amplitude is not None:
        kwargs["irregularity"] = True
    return kwargs


def configure_actuator(
    env_kwargs: dict,
    *,
    actuator_delta: float | None = None,
    actuator_bias: float | None = None,
) -> dict:
    kwargs = dict(env_kwargs)
    if actuator_delta is not None:
        kwargs["actuator_delta"] = float(actuator_delta)
    if actuator_bias is not None:
        kwargs["actuator_bias"] = float(actuator_bias)
    return kwargs


DEFAULT_PANTOGRAPH = 1
DEFAULT_CATENARY = 1


def configure_plant(
    env_kwargs: dict,
    *,
    pantograph: int | None = None,
    catenary: int | None = None,
) -> dict:
    """受电弓型号。1 DSA380，2 DSA250，3 TSG18F。不传则沿用配置；配置未写时环境默认 1。

    接触网型号只接受 1、2、3；不传则沿用配置，配置未写时环境默认 1。
    """
    kwargs = dict(env_kwargs)
    if pantograph is not None:
        kwargs["pantograph"] = pantograph
    if catenary is not None:
        kwargs["rigid_overhead_contact_system"] = catenary
    if "pantograph" in kwargs:
        value = kwargs["pantograph"]
        if type(value) is not int or value not in (1, 2, 3):
            raise ValueError(
                f"pantograph must be an integer from 1 to 3, got {value!r}"
            )
    if "rigid_overhead_contact_system" in kwargs:
        value = kwargs["rigid_overhead_contact_system"]
        if type(value) is not int or value not in (1, 2, 3):
            raise ValueError(f"catenary must be 1, 2, or 3, got {value!r}")
    return kwargs


def zero_obs(obs_shape: tuple[int, ...]) -> np.ndarray:
    return np.zeros((1, *obs_shape), dtype=np.float32)


def _eval_filter_warmup(env) -> tuple[np.ndarray, np.ndarray]:
    """进稳定段之前的接触力。统计不用它，只用来给 20 Hz 滤波提供记忆。"""
    base = getattr(env, "unwrapped", env)
    time_s = getattr(base, "filter_warmup_time_s", None)
    force_n = getattr(base, "filter_warmup_force_n", None)
    if time_s is None or force_n is None:
        empty = np.empty(0, dtype=np.float64)
        return empty, empty
    return np.asarray(time_s, dtype=np.float64), np.asarray(force_n, dtype=np.float64)


def _eval_span_m(env) -> float:
    """评估环境的跨距。FrameStack 时走 unwrapped。"""
    base = getattr(env, "unwrapped", env)
    core = getattr(base, "_core", None)
    if (
        core is not None
        and np.isfinite(getattr(core, "L", np.nan))
        and float(core.L) > 0.0
    ):
        return float(core.L)
    raise RuntimeError(
        "eval span length is unavailable; reset the environment before run_episode"
    )


def finite_action_check(agent) -> None:
    obs_shape = agent.obs_shape
    obs = zero_obs(obs_shape)
    a1 = agent.get_actions(obs, test_mode=True)["actions"]
    a2 = agent.get_actions(obs, test_mode=True)["actions"]
    if not np.isfinite(a1).all():
        raise RuntimeError(f"non-finite deterministic action: {a1}")
    if not np.array_equal(a1, a2):
        raise RuntimeError("deterministic actions differ for the same observation")
    print(f"deterministic action check ok (obs={obs_shape}): {a1.reshape(-1)}")


def make_eval_env(
    env_kwargs: dict,
    *,
    history_length: int | None = None,
    record_eval_trajectory: bool = True,
):
    kwargs = {k: v for k, v in env_kwargs.items() if k != "history_length"}
    if history_length is None:
        # 未显式传参时回退到 env_kwargs，避免调用点漏传导致观测维度不匹配
        history_length = parse_history_length(
            env_kwargs.get("history_length"), default=0
        )
    else:
        history_length = parse_history_length(history_length, default=0)
    return ProcsEnv(
        **kwargs,
        history_length=history_length,
        record_eval_trajectory=record_eval_trajectory,
    )


def make_periodic_eval_env(env_kwargs: dict, *, history_length: int | None = None):
    return make_eval_env(
        env_kwargs, history_length=history_length, record_eval_trajectory=True
    )


def run_episode(env, action_fn, seed: int) -> dict:
    # 每条评估轨迹用自己的循环状态，并在第一帧之前清零。
    if callable(getattr(action_fn, "reset_state", None)):
        action_fn.reset_state()
    obs, info = env.reset(seed=seed)
    trajectory = {
        "time_s": [],
        "position_m": [],
        "contact_force_N": [],
        "control_force_N": [],
    }
    rewards = []
    force_costs = []
    action_costs = []
    action_rate_costs = []
    diverged = False
    reason = ""
    while True:
        action = np.asarray(action_fn(obs), dtype=np.float32).reshape(1)
        obs, reward, terminated, truncated, step_info = env.step(action)
        rewards.append(float(reward))
        if step_info.get("diverged", False):
            diverged = True
            reason = str(step_info.get("reason", "diverged"))
            break
        if "force_mse" in step_info:
            _append_trajectory_samples(step_info, trajectory)
            force_costs.append(float(step_info["force_mse"]))
            action_costs.append(float(step_info["action_penalty"]))
            action_rate_costs.append(float(step_info["action_rate_penalty"]))
        if terminated or truncated:
            break
    # 均值、极值、标准差、RMSE、PSD 用稳定段里的接触力。过渡段不进这些数。
    # fc_filtered_std_N 是这段力再做 0–20 Hz 低通后的样本标准差。滤波时接上过渡段，再丢掉它。
    fc_samples = np.asarray(trajectory["contact_force_N"], dtype=np.float64)
    time_samples = np.asarray(trajectory["time_s"], dtype=np.float64)
    sample_stats = compute_contact_force_sample_stats(fc_samples)
    if fc_samples.size >= 2:
        raw_std = float(fc_samples.std(ddof=1))
        raw_min = float(fc_samples.min())
        raw_max = float(fc_samples.max())
    else:
        raw_std = float("nan")
        raw_min = float("nan")
        raw_max = float("nan")
    psd = contact_force_psd(time_samples, fc_samples)
    spf = contact_force_spf_metrics(
        psd["freq_Hz"],
        psd["psd_N2_Hz"],
        speed_kmh=float(info["speed_kmh"]),
        span_m=_eval_span_m(env),
    )
    warmup_time, warmup_force = _eval_filter_warmup(env)
    filtered_window = filtered_contact_force_window(
        time_samples,
        fc_samples,
        warmup_time_s=warmup_time,
        warmup_force_n=warmup_force,
    )
    if filtered_window.size >= 2:
        filtered_std = float(filtered_window.std(ddof=1))
        filtered_min = float(filtered_window.min())
        filtered_max = float(filtered_window.max())
    else:
        filtered_std = float("nan")
        filtered_min = float("nan")
        filtered_max = float("nan")
    target_force = float(info["target_Fc_N"])
    mse = (
        float(np.mean(((fc_samples - target_force) / target_force) ** 2))
        if fc_samples.size
        else float("nan")
    )
    fc_mean = float(sample_stats["fc_mean_N"])

    def _control_step_mean(values: list[float]) -> float:
        return float(np.mean(values)) if values else float("nan")

    return {
        "speed_kmh": float(info["speed_kmh"]),
        "target_Fc_N": target_force,
        "episode_return": float(sum(rewards)),
        "fc_mean_N": fc_mean,
        "fc_bias_N": fc_mean - target_force,
        "fc_std_N": raw_std,
        "fc_min_N": raw_min,
        "fc_max_N": raw_max,
        "fc_filtered_std_N": filtered_std,
        "fc_filtered_min_N": filtered_min,
        "fc_filtered_max_N": filtered_max,
        "fc_psd_band_N2": float(psd["band_power_N2"]),
        "spf_Hz": float(spf["spf_Hz"]),
        "spf_spatial_1_per_m": float(spf["spf_spatial_1_per_m"]),
        "fc_psd_spf_N2_Hz": float(spf["fc_psd_spf_N2_Hz"]),
        "fc_psd_spf_N2_per_m": float(spf["fc_psd_spf_N2_per_m"]),
        "fc_rmse_N": target_force * math.sqrt(mse),
        "force_cost": _control_step_mean(force_costs),
        "action_cost": _control_step_mean(action_costs),
        "action_rate_cost": _control_step_mean(action_rate_costs),
        "n_samples": int(sample_stats["n_samples"]),
        "diverged": diverged,
        "reason": reason,
        "trajectory": trajectory,
    }


def agent_action_fn(agent):
    if callable(getattr(agent, "eval_action", None)):
        return agent.eval_action()
    obs_shape = agent.obs_shape

    def _fn(obs):
        batched = np.asarray(obs, dtype=np.float32)
        if batched.ndim == len(obs_shape):
            batched = batched[None, ...]
        return agent.get_actions(batched, test_mode=True)["actions"][0]

    return _fn


def pct_improve(baseline: float, value: float) -> float:
    if not np.isfinite(baseline) or abs(baseline) < 1e-12:
        return float("nan")
    return (baseline - value) / abs(baseline) * 100.0


def episode_status(result: dict) -> str:
    if result.get("diverged"):
        reason = str(result.get("reason") or "unknown")
        return f"diverged:{reason}"
    return "ok"


def print_eval_table(summaries: list[dict], policies: tuple[str, ...]) -> None:
    print(
        f"{'speed':>8} {'policy':>12} {'status':>24} {'std20':>10} "
        f"{'psd':>10} {'spf':>10} {'mean':>10} {'min20':>10} {'max20':>10} "
        f"{'bias':>10} {'n_samp':>8}"
    )
    for speed in sorted({float(row["speed_kmh"]) for row in summaries}):
        pair = {row["policy"]: row for row in summaries if row["speed_kmh"] == speed}
        for policy in policies:
            row = pair[policy]
            print(
                f"{speed:8.0f} {policy:>12} {episode_status(row):>24} "
                f"{row['fc_filtered_std_N']:10.4f} "
                f"{row['fc_psd_band_N2']:10.4f} {row['fc_psd_spf_N2_per_m']:10.4f} "
                f"{row['fc_mean_N']:10.4f} {row['fc_filtered_min_N']:10.4f} {row['fc_filtered_max_N']:10.4f} "
                f"{row['fc_bias_N']:+10.4f} "
                f"{row['n_samples']:8d}"
            )


def _eval_speed_kwargs(env_kwargs: dict, speed: float) -> dict:
    kwargs = dict(env_kwargs)
    kwargs["speed_kmh"] = speed
    kwargs["speed_range_kmh"] = None
    return kwargs


def eval_condition_name(env_kwargs: dict) -> str:
    if not env_kwargs.get("irregularity", False):
        name = "smooth"
    else:
        name = f"irregularity_A{float(env_kwargs['wear_amplitude']):g}m_L{float(env_kwargs['wear_wavelength']):g}m"
    delta = float(env_kwargs.get("actuator_delta", 1.0))
    bias = float(env_kwargs.get("actuator_bias", 0.0))
    if delta != 1.0 or bias != 0.0:
        name += f"_delta{delta:g}"
        if bias != 0.0:
            name += f"_v{bias:g}"
    pantograph = int(env_kwargs.get("pantograph", DEFAULT_PANTOGRAPH))
    catenary = int(env_kwargs.get("rigid_overhead_contact_system", DEFAULT_CATENARY))
    if pantograph != DEFAULT_PANTOGRAPH or catenary != DEFAULT_CATENARY:
        name += f"_panto{pantograph}_ocs{catenary}"
    return name


def _validation_speeds(env_kwargs: dict) -> tuple[float, ...]:
    if env_kwargs.get("speed_range_kmh") is None and "speed_kmh" in env_kwargs:
        return (float(env_kwargs["speed_kmh"]),)
    return EVAL_SPEEDS_KMH


def _model_selection_speeds(
    env_kwargs: dict, eval_speeds: tuple[float, ...]
) -> tuple[float, ...]:
    """best / 选模只看训练范围内的速度；范围外的评估点仅记录不参与打分。"""
    speed_range = env_kwargs.get("speed_range_kmh")
    if not speed_range:
        return eval_speeds
    lo, hi = float(speed_range[0]), float(speed_range[1])
    selected = tuple(s for s in eval_speeds if lo <= s <= hi)
    return selected or eval_speeds


def write_trajectory_csv(
    out_path: Path,
    runs_by_speed: dict[float, dict[str, dict]],
    policies: tuple[str, ...],
) -> None:
    with out_path.open("w", newline="") as fh:
        writer_csv = csv.DictWriter(fh, fieldnames=TRAJECTORY_FIELDS)
        writer_csv.writeheader()
        for speed in runs_by_speed:
            for policy in policies:
                result = runs_by_speed[speed][policy]
                trajectory = result["trajectory"]
                target_force = float(result["target_Fc_N"])
                for sample_index, (
                    time_s,
                    position_m,
                    contact_force_N,
                    control_force_N,
                ) in enumerate(
                    zip(
                        trajectory["time_s"],
                        trajectory["position_m"],
                        trajectory["contact_force_N"],
                        trajectory["control_force_N"],
                        strict=True,
                    )
                ):
                    writer_csv.writerow(
                        {
                            "speed_kmh": speed,
                            "policy": policy,
                            "sample_index": sample_index,
                            "time_s": time_s,
                            "position_m": position_m,
                            "contact_force_N": contact_force_N,
                            "control_force_N": control_force_N,
                            "target_force_N": target_force,
                        }
                    )


def _figure_axes(n_speeds: int):
    fig, axes = plt.subplots(n_speeds, 1, figsize=(10, 3 * n_speeds), sharex=False)
    if n_speeds == 1:
        axes = [axes]
    return fig, axes


def plot_force_waveform(
    out_path: Path,
    runs_by_speed: dict[float, dict[str, dict]],
    policies: tuple[str, ...],
    force_key: str,
    ylabel: str,
    *,
    x_key: str = "time_s",
    xlabel: str = "时间/s",
    show_target: bool = False,
) -> None:
    speeds = tuple(runs_by_speed)
    fig, axes = _figure_axes(len(speeds))
    for axis, speed in zip(axes, speeds, strict=True):
        target_force = None
        for policy in policies:
            result = runs_by_speed[speed][policy]
            trajectory = result["trajectory"]
            if not trajectory[x_key]:
                continue
            style = POLICY_PLOT_STYLES.get(policy, {"label": policy, "color": None})
            axis.plot(
                trajectory[x_key],
                trajectory[force_key],
                label=style["label"],
                color=style["color"],
                linewidth=0.8,
            )
            target_force = float(result["target_Fc_N"])
        if show_target and target_force is not None:
            axis.axhline(
                target_force, color="k", linestyle="--", linewidth=1.0, label="target"
            )
        axis.set_title(f"{int(speed)} km/h")
        axis.set_xlabel(xlabel, fontproperties=_CJK)
        axis.set_ylabel(ylabel, fontproperties=_CJK)
        axis.grid(True, alpha=0.3)
        if axis.lines:
            axis.legend(loc="best", fontsize=8)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def write_psd_csv(
    out_path: Path,
    runs_by_speed: dict[float, dict[str, dict]],
    policies: tuple[str, ...],
    force_key: str,
    *,
    fmax_hz: float = DEFAULT_CUTOFF_HZ,
) -> None:
    with out_path.open("w", newline="") as fh:
        writer_csv = csv.DictWriter(fh, fieldnames=PSD_FIELDS)
        writer_csv.writeheader()
        for speed in runs_by_speed:
            speed_mps = float(speed) / 3.6
            for policy in policies:
                trajectory = runs_by_speed[speed][policy]["trajectory"]
                time_s = np.asarray(trajectory["time_s"], dtype=np.float64)
                force_n = np.asarray(trajectory[force_key], dtype=np.float64)
                psd = contact_force_psd(time_s, force_n, fmax_hz=fmax_hz)
                freq = np.asarray(psd["freq_Hz"])
                density = np.asarray(psd["psd_N2_Hz"])
                if freq.size == 0:
                    continue
                for freq_hz, density_hz in zip(freq, density, strict=True):
                    writer_csv.writerow(
                        {
                            "speed_kmh": speed,
                            "policy": policy,
                            "freq_Hz": freq_hz,
                            "spatial_frequency_1_per_m": freq_hz / speed_mps,
                            "psd_N2_Hz": density_hz,
                            "psd_N2_per_m": density_hz * speed_mps,
                        }
                    )


def plot_force_spectrum(
    out_path: Path,
    runs_by_speed: dict[float, dict[str, dict]],
    policies: tuple[str, ...],
    force_key: str,
    *,
    fmax_hz: float = DEFAULT_CUTOFF_HZ,
) -> None:
    speeds = tuple(runs_by_speed)
    fig, axes = _figure_axes(len(speeds))
    for axis, speed in zip(axes, speeds, strict=True):
        speed_mps = float(speed) / 3.6
        for policy in policies:
            trajectory = runs_by_speed[speed][policy]["trajectory"]
            time_s = np.asarray(trajectory["time_s"], dtype=np.float64)
            force_n = np.asarray(trajectory[force_key], dtype=np.float64)
            psd = contact_force_psd(time_s, force_n, fmax_hz=fmax_hz)
            freq = np.asarray(psd["freq_Hz"])
            density = np.asarray(psd["psd_N2_Hz"])
            if freq.size == 0:
                continue
            # S(Ω) dΩ = S(f) df，Ω = f/v
            style = POLICY_PLOT_STYLES.get(policy, {"label": policy, "color": None})
            axis.plot(
                freq / speed_mps,
                density * speed_mps,
                label=style["label"],
                color=style["color"],
                linestyle="--" if policy == "zero_control" else "-",
                linewidth=1.2,
            )
        axis.set_title(f"{int(speed)} km/h")
        axis.set_xlabel("空间频率/(1/m)", fontproperties=_CJK)
        axis.set_ylabel("功率谱密度/(N²·m)", fontproperties=_CJK)
        axis.set_xlim(0.0, fmax_hz / speed_mps)
        axis.set_ylim(bottom=0.0)
        axis.ticklabel_format(axis="y", style="sci", scilimits=(0, 0))
        if axis.lines:
            axis.legend(loc="upper right", fontsize=8, frameon=False)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_episode_returns(
    out_path: Path, records: list[tuple[int, float]], window: int = 20
) -> None:
    if not records:
        return
    steps = np.asarray([step for step, _ in records], dtype=np.float64)
    returns = np.asarray([value for _, value in records], dtype=np.float64)
    fig, axis = plt.subplots(figsize=(8, 4))
    axis.plot(
        steps, returns, color="C0", alpha=0.25, linewidth=0.8, label="episode return"
    )
    if returns.size >= 2:
        width = min(window, int(returns.size))
        smooth = np.convolve(returns, np.ones(width) / width, mode="valid")
        axis.plot(
            steps[width - 1 :],
            smooth,
            color="C0",
            linewidth=1.8,
            label=f"mean ({width} episodes)",
        )
    axis.set_xlabel("training step")
    axis.set_ylabel("episode return")
    axis.grid(True, alpha=0.3)
    axis.legend(loc="best", fontsize=8)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def write_episode_return_log(out_dir: Path, records: list[tuple[int, float]]) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / "episode_return.csv"
    with csv_path.open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=["step", "episode_return"])
        writer.writeheader()
        for step, value in records:
            writer.writerow({"step": step, "episode_return": value})
    print(f"wrote {csv_path}")
    plot_path = out_dir / "episode_return.png"
    plot_episode_returns(plot_path, records)
    if records:
        print(f"wrote {plot_path}")


def _write_eval_outputs(
    out_dir: Path,
    runs_by_speed: dict[float, dict[str, dict]],
    policies: tuple[str, ...],
) -> None:
    trajectory_path = out_dir / "contact_force_trajectory.csv"
    write_trajectory_csv(trajectory_path, runs_by_speed, policies)
    print(f"wrote {trajectory_path}")
    contact_plot = out_dir / "contact_force_waveform.png"
    plot_force_waveform(
        contact_plot,
        runs_by_speed,
        policies,
        "contact_force_N",
        "接触力/N",
        x_key="position_m",
        xlabel="运行距离/m",
        show_target=True,
    )
    print(f"wrote {contact_plot}")
    contact_psd_csv = out_dir / "contact_force_psd.csv"
    write_psd_csv(
        contact_psd_csv,
        runs_by_speed,
        policies,
        "contact_force_N",
        fmax_hz=DEFAULT_CUTOFF_HZ,
    )
    print(f"wrote {contact_psd_csv}")
    contact_psd_plot = out_dir / "contact_force_psd.png"
    plot_force_spectrum(
        contact_psd_plot,
        runs_by_speed,
        policies,
        "contact_force_N",
        fmax_hz=DEFAULT_CUTOFF_HZ,
    )
    print(f"wrote {contact_psd_plot}")
    control_plot = out_dir / "control_force_waveform.png"
    plot_force_waveform(
        control_plot,
        runs_by_speed,
        policies,
        "control_force_N",
        "控制力/N",
        x_key="position_m",
        xlabel="运行距离/m",
    )
    print(f"wrote {control_plot}")
    control_psd_csv = out_dir / "control_force_psd.csv"
    write_psd_csv(
        control_psd_csv,
        runs_by_speed,
        policies,
        "control_force_N",
        fmax_hz=DEFAULT_CUTOFF_HZ,
    )
    print(f"wrote {control_psd_csv}")
    control_psd_plot = out_dir / "control_force_psd.png"
    plot_force_spectrum(
        control_psd_plot,
        runs_by_speed,
        policies,
        "control_force_N",
        fmax_hz=DEFAULT_CUTOFF_HZ,
    )
    print(f"wrote {control_psd_plot}")


def _write_eval_csv(
    out_dir: Path,
    runs_by_speed: dict[float, dict[str, dict]],
    policies: tuple[str, ...],
) -> list[dict]:
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "control_compare.csv").unlink(missing_ok=True)
    summaries = [
        {
            "policy": policy,
            **{
                k: v
                for k, v in runs_by_speed[speed][policy].items()
                if k != "trajectory"
            },
        }
        for speed in runs_by_speed
        for policy in policies
    ]
    _write_eval_outputs(out_dir, runs_by_speed, policies)
    summary_path = out_dir / "control_summary.csv"
    with summary_path.open("w", newline="") as fh:
        writer_summary = csv.DictWriter(fh, fieldnames=CONTROL_SUMMARY_FIELDS)
        writer_summary.writeheader()
        for row in summaries:
            writer_summary.writerow(
                {
                    "speed_kmh": row["speed_kmh"],
                    "policy": row["policy"],
                    "status": episode_status(row),
                    "target_Fc_N": row["target_Fc_N"],
                    "fc_mean_N": row["fc_mean_N"],
                    "fc_bias_N": row["fc_bias_N"],
                    "fc_filtered_min_N": row["fc_filtered_min_N"],
                    "fc_filtered_max_N": row["fc_filtered_max_N"],
                    "fc_rmse_N": row["fc_rmse_N"],
                    "force_cost": row["force_cost"],
                    "fc_filtered_std_N": row["fc_filtered_std_N"],
                    "fc_psd_band_N2": row["fc_psd_band_N2"],
                    "spf_Hz": row.get("spf_Hz", float("nan")),
                    "spf_spatial_1_per_m": row.get("spf_spatial_1_per_m", float("nan")),
                    "fc_psd_spf_N2_Hz": row.get("fc_psd_spf_N2_Hz", float("nan")),
                    "fc_psd_spf_N2_per_m": row.get("fc_psd_spf_N2_per_m", float("nan")),
                    "n_samples": row["n_samples"],
                }
            )
    print(f"wrote {summary_path}")
    print_eval_table(summaries, policies)
    return summaries


def _metric_ratio(policy: float, reference: float) -> float:
    if reference <= 0.0 or not np.isfinite(policy) or not np.isfinite(reference):
        return float("inf")
    return policy / reference


def selection_ratios(result: dict, baseline: dict) -> dict[str, float]:
    """相对零控的比值。小于 1 表示未滤波标准差、0–20 Hz 带功率或跨频谱密度低于零控。"""
    return {
        "std": _metric_ratio(float(result["fc_std_N"]), float(baseline["fc_std_N"])),
        "psd": _metric_ratio(
            float(result["fc_psd_band_N2"]), float(baseline["fc_psd_band_N2"])
        ),
        "spf": _metric_ratio(
            float(result.get("fc_psd_spf_N2_per_m", float("nan"))),
            float(baseline.get("fc_psd_spf_N2_per_m", float("nan"))),
        ),
    }


def passes_zero_control_gates(
    result: dict,
    baseline: dict,
) -> bool:
    """σ20、带功率严格低于零控，滤波后最小值更高，滤波后最大值更低。"""
    std_ratio = _metric_ratio(
        float(result["fc_filtered_std_N"]), float(baseline["fc_filtered_std_N"])
    )
    psd_ratio = _metric_ratio(
        float(result["fc_psd_band_N2"]), float(baseline["fc_psd_band_N2"])
    )
    if any(not np.isfinite(ratio) or ratio >= 1.0 for ratio in (std_ratio, psd_ratio)):
        return False
    if not float(result["fc_filtered_min_N"]) > float(baseline["fc_filtered_min_N"]):
        return False
    if not float(result["fc_filtered_max_N"]) < float(baseline["fc_filtered_max_N"]):
        return False
    return True


def passes_selection_gates(result: dict, baseline: dict) -> bool:
    """未滤波标准差、带功率严格低于零控，未滤波最小值更高，未滤波最大值更低。"""
    ratios = selection_ratios(result, baseline)
    if any(
        not np.isfinite(ratios[key]) or ratios[key] >= 1.0
        for key in ("std", "psd")
    ):
        return False
    if not float(result["fc_min_N"]) > float(baseline["fc_min_N"]):
        return False
    if not float(result["fc_max_N"]) < float(baseline["fc_max_N"]):
        return False
    return True


def is_valid_periodic_eval_result(result: dict) -> bool:
    if result.get("diverged", False):
        return False
    if int(result.get("n_samples", 0)) < 2:
        return False
    keys = (
        "fc_min_N",
        "fc_max_N",
        "fc_std_N",
        "fc_filtered_min_N",
        "fc_filtered_max_N",
        "fc_mean_N",
        "fc_filtered_std_N",
        "fc_psd_band_N2",
        "target_Fc_N",
    )
    return all(np.isfinite(result[key]) for key in keys)


def compute_best_score(
    speed_results: dict[float, dict], baseline_results: dict[float, dict]
) -> float:
    """各速度上 (未滤波标准差比值 + 带功率比值) / 2 再对速度取平均。越小越好。"""
    scores = []
    for speed, result in speed_results.items():
        ratios = selection_ratios(result, baseline_results[speed])
        std_ratio = ratios["std"]
        psd_ratio = ratios["psd"]
        if not (np.isfinite(std_ratio) and np.isfinite(psd_ratio)):
            return float("nan")
        scores.append(0.5 * (std_ratio + psd_ratio))
    if not scores:
        return float("nan")
    return float(np.mean(scores))


def is_best_checkpoint_eligible(
    score: float,
    *,
    speed_results: dict[float, dict] | None = None,
    baseline_results: dict[float, dict] | None = None,
    selection_speeds: tuple[float, ...] | None = None,
) -> bool:
    """每个入选速度都要通过 passes_selection_gates。"""
    if not selection_speeds:
        return bool(np.isfinite(score) and score < 1.0)
    if speed_results is None or baseline_results is None:
        return False
    for speed in selection_speeds:
        if speed not in speed_results or speed not in baseline_results:
            return False
        if not passes_selection_gates(
            speed_results[speed], baseline_results[speed]
        ):
            return False
    return True


def _mean_eval_results(results: list[dict]) -> dict:
    if not results:
        raise ValueError("cannot average an empty evaluation list")
    diverged = next((row for row in results if row.get("diverged")), None)
    if diverged is not None:
        averaged = dict(diverged)
        averaged["trajectory"] = {
            "time_s": [],
            "position_m": [],
            "contact_force_N": [],
            "control_force_N": [],
        }
        return averaged
    averaged = dict(results[0])
    skip = {
        "trajectory",
        "reason",
        "speed_kmh",
        "target_Fc_N",
        "diverged",
    }
    for key, value in results[0].items():
        if key in skip or isinstance(value, (bool, str, dict, list)):
            continue
        if isinstance(value, (int, float, np.floating, np.integer)):
            averaged[key] = float(np.mean([float(row[key]) for row in results]))
    averaged["n_samples"] = int(round(float(averaged["n_samples"])))
    averaged["trajectory"] = {
        "time_s": [],
        "position_m": [],
        "contact_force_N": [],
        "control_force_N": [],
    }
    averaged["diverged"] = False
    averaged["reason"] = ""
    return averaged


def periodic_evaluate(
    agent,
    env_kwargs: dict,
    *,
    history_length: int | None = None,
) -> tuple[dict[float, dict], dict[float, dict], float, bool, tuple[float, ...]]:
    speed_results: dict[float, dict] = {}
    baseline_results: dict[float, dict] = {}
    eval_speeds = _validation_speeds(env_kwargs)
    for speed in eval_speeds:
        kwargs = _eval_speed_kwargs(env_kwargs, speed)
        eval_env = make_periodic_eval_env(kwargs, history_length=history_length)
        try:
            policy_runs = [
                run_episode(eval_env, agent_action_fn(agent), seed=seed)
                for seed in PERIODIC_EVAL_SEEDS
            ]
            baseline_runs = [
                run_episode(
                    eval_env, lambda _obs: np.zeros(1, dtype=np.float32), seed=seed
                )
                for seed in PERIODIC_EVAL_SEEDS
            ]
            speed_results[speed] = _mean_eval_results(policy_runs)
            baseline_results[speed] = _mean_eval_results(baseline_runs)
        finally:
            eval_env.close()

    valid = all(
        is_valid_periodic_eval_result(speed_results[speed])
        and is_valid_periodic_eval_result(baseline_results[speed])
        for speed in eval_speeds
    )
    selection_speeds = _model_selection_speeds(env_kwargs, eval_speeds)
    score = (
        compute_best_score(
            {speed: speed_results[speed] for speed in selection_speeds},
            baseline_results,
        )
        if valid
        else float("nan")
    )
    eligible = valid and is_best_checkpoint_eligible(
        score,
        speed_results=speed_results,
        baseline_results=baseline_results,
        selection_speeds=selection_speeds,
    )
    return speed_results, baseline_results, score, eligible, selection_speeds


def _find_train_info_value(train_info: dict, key: str) -> tuple[bool, float]:
    # 单卡键名为 key；DDP 下 learner 写的是 f'{key}/rank_{rank}'
    if key in train_info:
        return True, train_info[key]
    for name, value in train_info.items():
        if name.startswith(f"{key}/rank_"):
            return True, value
    return False, None


def _segment_had_gradient_update(train_info: dict) -> bool:
    return (
        _find_train_info_value(train_info, "Qloss")[0]
        or _find_train_info_value(train_info, "Ploss")[0]
    )


def _validate_train_info(agent, train_info: dict) -> None:
    if not _segment_had_gradient_update(train_info):
        return
    for key in ("Qloss", "Ploss"):
        found, value = _find_train_info_value(train_info, key)
        if not found:
            raise RuntimeError(f"missing {key} in train_info after gradient update")
        if not np.isfinite(value):
            raise RuntimeError(f"non-finite {key}: {value}")

    if getattr(agent.config, "use_automatic_entropy_tuning", False):
        found, alpha = _find_train_info_value(train_info, "alpha")
        if not found:
            raise RuntimeError("missing alpha in train_info after gradient update")
        if not np.isfinite(alpha):
            raise RuntimeError(f"non-finite alpha: {alpha}")


def _print_periodic_eval(
    step: int,
    speed_results: dict[float, dict],
    baseline_results: dict[float, dict],
    score: float,
    eligible: bool,
    selection_speeds: tuple[float, ...] | None = None,
) -> None:
    print(f"periodic eval at step {step}:")
    for speed, result in speed_results.items():
        status = episode_status(result)
        baseline = baseline_results[speed]
        target = float(result["target_Fc_N"])
        relative_bias = float(result["fc_bias_N"]) / target if target else float("nan")
        print(
            f"  {int(speed):>3} km/h status={status:>24} "
            f"std={result['fc_std_N']:.4f} "
            f"std20={result['fc_filtered_std_N']:.4f} "
            f"psd={result['fc_psd_band_N2']:.4f} "
            f"spf={result.get('fc_psd_spf_N2_per_m', float('nan')):.4f} "
            f"zero_std={baseline['fc_std_N']:.4f} "
            f"zero_std20={baseline['fc_filtered_std_N']:.4f} "
            f"zero_psd={baseline['fc_psd_band_N2']:.4f} "
            f"zero_spf={baseline.get('fc_psd_spf_N2_per_m', float('nan')):.4f} "
            f"bias_N={result['fc_bias_N']:.4f} bias/target={relative_bias:.4f} "
            f"min={result['fc_min_N']:.4f} max={result['fc_max_N']:.4f} "
            f"zero_min={baseline['fc_min_N']:.4f} zero_max={baseline['fc_max_N']:.4f} "
            f"filt_min={result['fc_filtered_min_N']:.4f} filt_max={result['fc_filtered_max_N']:.4f} "
            f"zero_filt_min={baseline['fc_filtered_min_N']:.4f} "
            f"zero_filt_max={baseline['fc_filtered_max_N']:.4f} "
            f"force={result['force_cost']:.6f} "
            f"action={result['action_cost']:.6f} rate={result['action_rate_cost']:.6f} "
            f"n_samples={result['n_samples']}"
        )
    speeds = ""
    if selection_speeds:
        speeds = (
            " over " + "/".join(f"{int(speed)}" for speed in selection_speeds) + " km/h"
        )
    print(
        f"  selection score={score:.4f} eligible={eligible} "
        f"(best: score = mean of unfiltered std and 0-20 Hz band-power ratios vs zero control; "
        f"gates: unfiltered std and band power strictly below zero control, "
        f"unfiltered fc_min above and unfiltered fc_max below zero control{speeds})"
    )


CONTROL_SUMMARY_FIELDS = (
    "speed_kmh",
    "policy",
    "status",
    "target_Fc_N",
    "fc_mean_N",
    "fc_bias_N",
    "fc_filtered_min_N",
    "fc_filtered_max_N",
    "fc_rmse_N",
    "force_cost",
    "fc_filtered_std_N",
    "fc_psd_band_N2",
    "spf_Hz",
    "spf_spatial_1_per_m",
    "fc_psd_spf_N2_Hz",
    "fc_psd_spf_N2_per_m",
    "n_samples",
)


PERIODIC_EVAL_FIELDS = (
    "step",
    "speed_kmh",
    "fc_std_N",
    "zero_fc_std_N",
    "fc_min_N",
    "zero_fc_min_N",
    "fc_max_N",
    "zero_fc_max_N",
    "fc_filtered_std_N",
    "zero_fc_filtered_std_N",
    "fc_psd_band_N2",
    "zero_fc_psd_band_N2",
    "spf_Hz",
    "fc_psd_spf_N2_per_m",
    "zero_fc_psd_spf_N2_per_m",
    "bias_N",
    "bias_over_target",
    "fc_filtered_min_N",
    "zero_fc_filtered_min_N",
    "fc_filtered_max_N",
    "zero_fc_filtered_max_N",
    "force_cost",
    "action_cost",
    "action_rate_cost",
    "score",
    "eligible",
    "force_below_weight",
    "force_above_weight",
    "action_penalty_weight",
    "action_rate_weight",
)


def periodic_eval_log_path(log_dir: Path, started_at: datetime) -> Path:
    """一次训练一个文件。调用方在进入训练时算好路径，各评估步复用。"""
    stamp = started_at.strftime("%Y%m%dT%H%M%S%f")
    return Path(log_dir) / f"periodic_eval_{stamp}.csv"


def _csv_header(path: Path) -> list[str] | None:
    with path.open(newline="") as handle:
        return next(csv.reader(handle), None)


def append_periodic_eval_csv(
    path: Path,
    step: int,
    speed_results: dict[float, dict],
    baseline_results: dict[float, dict],
    score: float,
    eligible: bool,
    *,
    force_below_weight: float,
    force_above_weight: float,
    action_penalty_weight: float,
    action_rate_weight: float,
) -> Path:
    """每个评估步按速度追加一行。表头与 PERIODIC_EVAL_FIELDS 不一致时拒绝写入。"""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    expected = list(PERIODIC_EVAL_FIELDS)
    write_header = True
    if path.is_file() and path.stat().st_size > 0:
        header = _csv_header(path)
        if header != expected:
            raise ValueError(f"{path} header is {header}, expected {expected}")
        write_header = False
    with path.open("a", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=expected)
        if write_header:
            writer.writeheader()
        for speed, result in speed_results.items():
            baseline = baseline_results[speed]
            target = float(result["target_Fc_N"])
            bias = float(result["fc_bias_N"])
            writer.writerow(
                {
                    "step": int(step),
                    "speed_kmh": float(speed),
                    "fc_std_N": float(result["fc_std_N"]),
                    "zero_fc_std_N": float(baseline["fc_std_N"]),
                    "fc_min_N": float(result["fc_min_N"]),
                    "zero_fc_min_N": float(baseline["fc_min_N"]),
                    "fc_max_N": float(result["fc_max_N"]),
                    "zero_fc_max_N": float(baseline["fc_max_N"]),
                    "fc_filtered_std_N": float(result["fc_filtered_std_N"]),
                    "zero_fc_filtered_std_N": float(baseline["fc_filtered_std_N"]),
                    "fc_psd_band_N2": float(result["fc_psd_band_N2"]),
                    "zero_fc_psd_band_N2": float(baseline["fc_psd_band_N2"]),
                    "spf_Hz": float(result.get("spf_Hz", float("nan"))),
                    "fc_psd_spf_N2_per_m": float(
                        result.get("fc_psd_spf_N2_per_m", float("nan"))
                    ),
                    "zero_fc_psd_spf_N2_per_m": float(
                        baseline.get("fc_psd_spf_N2_per_m", float("nan"))
                    ),
                    "bias_N": bias,
                    "bias_over_target": bias / target if target else float("nan"),
                    "fc_filtered_min_N": float(result["fc_filtered_min_N"]),
                    "zero_fc_filtered_min_N": float(baseline["fc_filtered_min_N"]),
                    "fc_filtered_max_N": float(result["fc_filtered_max_N"]),
                    "zero_fc_filtered_max_N": float(baseline["fc_filtered_max_N"]),
                    "force_cost": float(result["force_cost"]),
                    "action_cost": float(result["action_cost"]),
                    "action_rate_cost": float(result["action_rate_cost"]),
                    "score": float(score),
                    "eligible": bool(eligible),
                    "force_below_weight": float(force_below_weight),
                    "force_above_weight": float(force_above_weight),
                    "action_penalty_weight": float(action_penalty_weight),
                    "action_rate_weight": float(action_rate_weight),
                }
            )
    return path


def evaluate_sac(
    agent,
    env_kwargs: dict,
    out_dir: Path,
    *,
    history_length: int | None = None,
    policy_name: str = "mlp_sac",
    seed: int = EVAL_SEED,
) -> list[dict]:
    """单算法 vs zero-control 评估。

    history_length=None 时回退到 env_kwargs.history_length（与 make_eval_env 一致）；
    MLP-SAC / LSTM-SAC 均为窗口观测。
    """
    runs_by_speed: dict[float, dict[str, dict]] = {}
    for speed in _validation_speeds(env_kwargs):
        kwargs = _eval_speed_kwargs(env_kwargs, speed)
        eval_env = make_eval_env(kwargs, history_length=history_length)
        try:
            runs_by_speed[speed] = {
                policy_name: run_episode(eval_env, agent_action_fn(agent), seed=seed),
                "zero_control": run_episode(
                    eval_env, lambda _obs: np.zeros(1, dtype=np.float32), seed=seed
                ),
            }
        finally:
            eval_env.close()

    summaries = _write_eval_csv(out_dir, runs_by_speed, (policy_name, "zero_control"))
    _print_zero_baseline(summaries, policy_name)
    return summaries


def evaluate_controller(
    action_fn,
    env_kwargs: dict,
    out_dir: Path,
    *,
    policy_name: str,
    seed: int = EVAL_SEED,
) -> list[dict]:
    """固定控制器对 zero-control。action_fn 只接收观测，评估前会调用 reset_state。"""
    runs_by_speed: dict[float, dict[str, dict]] = {}
    for speed in _validation_speeds(env_kwargs):
        kwargs = _eval_speed_kwargs(env_kwargs, speed)
        eval_env = make_eval_env(kwargs, history_length=0)
        try:
            runs_by_speed[speed] = {
                policy_name: run_episode(eval_env, action_fn, seed=seed),
                "zero_control": run_episode(
                    eval_env, lambda _obs: np.zeros(1, dtype=np.float32), seed=seed
                ),
            }
        finally:
            eval_env.close()
    summaries = _write_eval_csv(out_dir, runs_by_speed, (policy_name, "zero_control"))
    _print_zero_baseline(summaries, policy_name)
    return summaries


def _print_zero_baseline(summaries: list[dict], policy_name: str) -> None:
    overall = {policy_name: [], "zero_control": []}
    for row in summaries:
        overall[row["policy"]].append(row)

    def _mean(key, policy):
        return float(np.mean([row[key] for row in overall[policy]]))

    no_divergence = all(
        not row.get("diverged", False)
        for row in summaries
        if row["policy"] in (policy_name, "zero_control")
    )
    controlled_std = _mean("fc_filtered_std_N", policy_name)
    baseline_std = _mean("fc_filtered_std_N", "zero_control")
    controlled_psd = _mean("fc_psd_band_N2", policy_name)
    baseline_psd = _mean("fc_psd_band_N2", "zero_control")
    controlled_spf = _mean("fc_psd_spf_N2_per_m", policy_name)
    baseline_spf = _mean("fc_psd_spf_N2_per_m", "zero_control")
    by_speed: dict[float, dict[str, dict]] = {}
    for row in summaries:
        by_speed.setdefault(float(row["speed_kmh"]), {})[row["policy"]] = row
    effective = no_divergence and all(
        policy_name in pair
        and "zero_control" in pair
        and passes_zero_control_gates(pair[policy_name], pair["zero_control"])
        for pair in by_speed.values()
    )
    print(
        f"overall std20 {controlled_std:.4f} vs {baseline_std:.4f} "
        f"({pct_improve(baseline_std, controlled_std):.2f}% improvement)"
    )
    print(
        f"overall psd {controlled_psd:.4f} vs {baseline_psd:.4f} "
        f"({pct_improve(baseline_psd, controlled_psd):.2f}% improvement)"
    )
    print(
        f"overall spf {controlled_spf:.4f} vs {baseline_spf:.4f} "
        f"({pct_improve(baseline_spf, controlled_spf):.2f}% improvement)"
    )
    print(
        "effective control: "
        f"{effective} (criterion: no divergence, and at every speed std20, 0-20 Hz PSD, and "
        f"filtered fc_min above and filtered fc_max below zero control)"
    )


def evaluate_lstm_sac(
    lstm_agent,
    sac_agent,
    env_kwargs: dict,
    out_dir: Path,
    *,
    history_length: int,
    sac_history_length: int = 0,
    policy_name: str = "lstm_sac",
    sac_policy_name: str = "mlp_sac",
    seed: int = EVAL_SEED,
) -> list[dict]:
    """LSTM-SAC vs（可选）MLP-SAC 基线 vs zero-control。两类网络都需要各自的堆叠窗口环境。"""
    policies = (
        (policy_name, sac_policy_name, "zero_control")
        if sac_agent is not None
        else (policy_name, "zero_control")
    )
    runs_by_speed: dict[float, dict[str, dict]] = {}
    for speed in _validation_speeds(env_kwargs):
        kwargs = _eval_speed_kwargs(env_kwargs, speed)
        with ExitStack() as stack:
            lstm_env = make_eval_env(kwargs, history_length=history_length)
            stack.callback(lstm_env.close)
            runs: dict[str, dict] = {
                policy_name: run_episode(
                    lstm_env, agent_action_fn(lstm_agent), seed=seed
                ),
            }
            if sac_agent is not None:
                sac_env = make_eval_env(kwargs, history_length=sac_history_length)
                stack.callback(sac_env.close)
                runs[sac_policy_name] = run_episode(
                    sac_env, agent_action_fn(sac_agent), seed=seed
                )
            runs["zero_control"] = run_episode(
                lstm_env, lambda _obs: np.zeros(1, dtype=np.float32), seed=seed
            )
            runs_by_speed[speed] = runs

    summaries = _write_eval_csv(out_dir, runs_by_speed, policies)
    short_name = policy_name.removesuffix("_sac") or policy_name
    for speed in runs_by_speed:
        pair = {row["policy"]: row for row in summaries if row["speed_kmh"] == speed}
        diverged = [
            policy
            for policy in (policy_name, "zero_control")
            if pair[policy].get("diverged")
        ]
        if diverged:
            print(
                f"{speed:8.0f} {f'{short_name} vs zero':>12} comparison invalid (diverged: {', '.join(diverged)})"
            )
            continue
        stacked, base = pair[policy_name], pair["zero_control"]
        std_p = pct_improve(base["fc_filtered_std_N"], stacked["fc_filtered_std_N"])
        psd_p = pct_improve(base["fc_psd_band_N2"], stacked["fc_psd_band_N2"])
        spf_p = pct_improve(base["fc_psd_spf_N2_per_m"], stacked["fc_psd_spf_N2_per_m"])
        print(
            f"{speed:8.0f} {f'{short_name} vs zero':>12} std20 improvement {std_p:10.2f}%  "
            f"psd improvement {psd_p:10.2f}%  spf improvement {spf_p:10.2f}%"
        )
    return summaries


def _training_segment_transitions(
    running_steps: int, trained_transitions: int, eval_interval: int
) -> int:
    remaining = running_steps - trained_transitions
    return min(eval_interval, remaining)


def _iter_training_segments(running_steps: int, eval_interval: int) -> list[int]:
    segments: list[int] = []
    trained = 0
    while trained < running_steps:
        segment = _training_segment_transitions(running_steps, trained, eval_interval)
        segments.append(segment)
        trained += segment
    return segments


def _resolve_eval_interval(eval_interval: int | None, agent, running_steps: int) -> int:
    if eval_interval is None:
        resolved = int(getattr(agent.config, "eval_interval", running_steps))
    else:
        resolved = int(eval_interval)
    if resolved <= 0:
        raise ValueError(f"eval_interval must be positive, got {resolved}")
    return resolved


def _validate_training_schedule(
    running_steps: int, num_envs: int, eval_interval: int
) -> None:
    if running_steps % num_envs != 0:
        raise ValueError(
            f"running_steps ({running_steps}) must be divisible by num_envs ({num_envs})"
        )
    if eval_interval % num_envs != 0:
        raise ValueError(
            f"eval_interval ({eval_interval}) must be divisible by num_envs ({num_envs})"
        )
    for segment in _iter_training_segments(running_steps, eval_interval):
        if segment % num_envs != 0:
            raise ValueError(
                f"training segment size ({segment}) must be divisible by num_envs ({num_envs})"
            )


def _save_checkpoint_dir(agent, directory: str) -> str:
    save_dir = os.path.join(agent.model_dir_save, directory)
    agent.save_model(BEST_MODEL_NAME, model_path=save_dir)
    return os.path.join(save_dir, BEST_MODEL_NAME)


def train_sac_agent(
    agent,
    *,
    running_steps: int,
    num_envs: int,
    eval_interval: int | None = None,
    env_kwargs: dict | None = None,
    history_length: int | None = None,
) -> None:
    eval_interval = _resolve_eval_interval(eval_interval, agent, running_steps)
    _validate_training_schedule(running_steps, num_envs, eval_interval)

    env_kwargs = dict(env_kwargs or getattr(agent.config, "env_kwargs", {}) or {})
    force_below_weight = float(env_kwargs.get("force_below_weight", 1.7))
    force_above_weight = float(env_kwargs.get("force_above_weight", 1.0))
    action_penalty_weight = float(env_kwargs.get("action_penalty_weight", 0.1))
    action_rate_weight = float(env_kwargs.get("action_rate_weight", 0.1))
    segments = _iter_training_segments(running_steps, eval_interval)
    total_vec_steps = running_steps // num_envs
    print(
        f"train {total_vec_steps} vec-steps ({running_steps} transitions, n_envs={num_envs}, "
        f"eval_interval={eval_interval}, segments={segments})"
    )

    best_score = float("inf")
    best_step: int | None = None
    best_per_speed: dict[float, float] = {}
    best_model_path: str | None = None
    best_any_score = float("inf")
    best_any_step: int | None = None
    best_any_path: str | None = None
    any_update = False
    trained_transitions = 0
    eval_csv_path = periodic_eval_log_path(Path(agent.writer.log_dir), datetime.now())
    if eval_csv_path.is_file() and eval_csv_path.stat().st_size > 0:
        raise FileExistsError(f"periodic eval log already exists: {eval_csv_path}")
    print(f"periodic eval log {eval_csv_path}")

    for segment_transitions in segments:
        segment_vec_steps = segment_transitions // num_envs
        remaining_transitions = running_steps - trained_transitions
        print(
            f"segment train {segment_vec_steps} vec-steps "
            f"({segment_transitions} transitions, remaining={remaining_transitions})"
        )
        train_info = agent.train(segment_vec_steps)
        if _segment_had_gradient_update(train_info):
            _validate_train_info(agent, train_info)
            any_update = True
        trained_transitions += segment_transitions

        speed_results, baseline_results, score, eligible, selection_speeds = (
            periodic_evaluate(
                agent, env_kwargs, history_length=history_length
            )
        )
        step = int(agent.current_step)
        _print_periodic_eval(
            step,
            speed_results,
            baseline_results,
            score,
            eligible,
            selection_speeds,
        )
        eval_csv = append_periodic_eval_csv(
            eval_csv_path,
            step,
            speed_results,
            baseline_results,
            score,
            eligible,
            force_below_weight=force_below_weight,
            force_above_weight=force_above_weight,
            action_penalty_weight=action_penalty_weight,
            action_rate_weight=action_rate_weight,
        )
        print(f"appended {eval_csv}")
        # 分数是各速度 (未滤波标准差比值 + 带功率比值) / 2 的平均。best_any 在分数有限且创新低时就写盘，不等合格线。
        if any_update and np.isfinite(score) and score < best_any_score:
            best_any_score = score
            best_any_step = step
            best_any_path = _save_checkpoint_dir(agent, BEST_ANY_MODEL_DIR)
            print(
                f"new best_any selection score {best_any_score:.4f} at step {best_any_step}, saved {best_any_path}"
            )
        if any_update and eligible and np.isfinite(score) and score < best_score:
            best_score = score
            best_step = step
            best_per_speed = {
                speed: selection_ratios(result, baseline_results[speed])
                for speed, result in speed_results.items()
            }
            best_model_path = _save_checkpoint_dir(agent, BEST_MODEL_DIR)
            print(
                f"new best selection score {best_score:.4f} at step {best_step}, saved {best_model_path}"
            )

    if not any_update:
        raise RuntimeError("no gradient update occurred during training")

    agent.save_model(FINAL_MODEL_NAME)
    final_model_path = os.path.join(agent.model_dir_save, FINAL_MODEL_NAME)
    print(f"saved {final_model_path}")
    write_episode_return_log(Path(agent.writer.log_dir), agent.episode_return_log)
    agent.load_model(agent.model_dir_save, FINAL_MODEL_NAME)
    finite_action_check(agent)

    if best_any_step is not None and best_any_path is not None:
        print(
            f"best_any checkpoint step={best_any_step} selection_score={best_any_score:.4f} path={best_any_path}"
        )
    else:
        print("no finite-score best_any checkpoint saved during training")
    if best_step is not None and best_model_path is not None:
        print(
            f"best checkpoint step={best_step} selection_score={best_score:.4f} path={best_model_path}"
        )
        for speed, ratios in best_per_speed.items():
            print(
                f"  {int(speed)} km/h std_ratio={ratios['std']:.4f} psd_ratio={ratios['psd']:.4f} "
                f"spf_ratio={ratios['spf']:.4f} "
                f"speed_score={0.5 * (ratios['std'] + ratios['psd']):.4f}"
            )
    else:
        print("no eligible best checkpoint saved during training")


def _resolve_seed_dir(seed_dir: Path) -> tuple[str, str]:
    """seed 目录内按 best → best_any → final_train_model.pth 加载。"""
    for directory in (BEST_MODEL_DIR, BEST_ANY_MODEL_DIR):
        candidate = seed_dir / directory / BEST_MODEL_NAME
        if candidate.is_file():
            print(f"loading {directory}/{BEST_MODEL_NAME} from {seed_dir}")
            return str(seed_dir / directory), BEST_MODEL_NAME
    final_path = seed_dir / FINAL_MODEL_NAME
    if final_path.is_file():
        print(f"loading {FINAL_MODEL_NAME} from {seed_dir}")
        return str(seed_dir), FINAL_MODEL_NAME
    raise FileNotFoundError(
        f"no {BEST_MODEL_DIR}/{BEST_MODEL_NAME}, "
        f"{BEST_ANY_MODEL_DIR}/{BEST_MODEL_NAME} or {FINAL_MODEL_NAME} "
        f"checkpoint in: {seed_dir}"
    )


def load_path(model: str) -> tuple[str, str | None]:
    path = Path(model).expanduser().resolve()
    if not path.exists():
        raise FileNotFoundError(f"model path does not exist: {path}")

    if path.is_file():
        if path.suffix.lower() != ".pth":
            raise ValueError(f"expected a .pth checkpoint file, got: {path}")
        return str(path.parent), path.name

    if not path.is_dir():
        raise ValueError(f"model path is not a file or directory: {path}")

    if path.name.startswith("seed_"):
        return _resolve_seed_dir(path)

    seed_children = sorted(
        p for p in path.iterdir() if p.is_dir() and p.name.startswith("seed_")
    )
    if len(seed_children) == 1:
        return _resolve_seed_dir(seed_children[0])
    if len(seed_children) > 1:
        # 多个 seed 时默默挑一个是读结果的常见坑：要求显式给出 seed_* 目录
        raise ValueError(
            f"multiple seed_* directories under {path}: "
            f"{', '.join(p.name for p in seed_children)}; pass the explicit seed_* directory"
        )

    final_path = path / FINAL_MODEL_NAME
    if final_path.is_file():
        return str(path), FINAL_MODEL_NAME

    raise ValueError(
        f"unrecognized model path layout: {path} "
        "(expected .pth file, seed_* directory, or model root with seed_* subdirectories)"
    )


def eval_run_name(load_dir: str) -> str:
    path = Path(load_dir)
    return next(
        (
            parent.name
            for parent in (path, *path.parents)
            if parent.name.startswith("seed_")
        ),
        path.name,
    )
