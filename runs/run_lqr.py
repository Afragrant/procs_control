from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
CONFIG_PATH = ROOT / "configs/lqr_procs.yaml"

from control import PantographLQR
from env.procs_core import DT_BASE
from utils.config import load_config
from utils.run_utils import (
    EVAL_SPEEDS_KMH,
    add_robustness_arguments,
    configure_actuator,
    configure_irregularity,
    configure_plant,
    configure_speed_run,
    eval_condition_name,
    evaluate_controller,
)


def lqr_gains(config, speed_kmh: float) -> tuple[float, float, float]:
    table = getattr(config, "lqr_by_speed", None) or {}
    params = table.get(int(speed_kmh), table.get(float(speed_kmh)))
    if not isinstance(params, dict):
        known = ", ".join(str(key) for key in table)
        raise KeyError(f"no LQR gains for {speed_kmh:g} km/h; configured: {known}")
    return (
        float(params["q_force"]),
        float(params["q_integral"]),
        float(params["r_control"]),
    )


def run(
    speed: float | None = None,
    eval_seed: int = 101,
    irregularity: bool | None = None,
    wear_amplitude: float | None = None,
    wear_wavelength: float | None = None,
    actuator_delta: float | None = None,
    actuator_bias: float | None = None,
    pantograph: int | None = None,
    catenary: int | None = None,
) -> None:
    if speed is None:
        for eval_speed in EVAL_SPEEDS_KMH:
            run(
                eval_speed,
                eval_seed,
                irregularity,
                wear_amplitude,
                wear_wavelength,
                actuator_delta,
                actuator_bias,
                pantograph,
                catenary,
            )
        return

    config = load_config(CONFIG_PATH)
    env_kwargs, speed_dir = configure_speed_run(config, speed)
    env_kwargs = configure_irregularity(
        env_kwargs,
        irregularity=irregularity,
        wear_amplitude=wear_amplitude,
        wear_wavelength=wear_wavelength,
    )
    env_kwargs = configure_actuator(
        env_kwargs,
        actuator_delta=actuator_delta,
        actuator_bias=actuator_bias,
    )
    env_kwargs = configure_plant(env_kwargs, pantograph=pantograph, catenary=catenary)
    print(f"condition: {eval_condition_name(env_kwargs)}")

    q_force, q_integral, r_control = lqr_gains(config, float(speed))
    controller = PantographLQR(
        pantograph=int(env_kwargs.get("pantograph", 1)),
        action_max=float(env_kwargs.get("action_max", 100.0)),
        dt=float(env_kwargs.get("dt_base", DT_BASE)),
        q_force=q_force,
        q_integral=q_integral,
        r_control=r_control,
    )
    evaluate_controller(
        controller,
        env_kwargs,
        ROOT
        / "results"
        / "eval"
        / "lqr"
        / speed_dir
        / eval_condition_name(env_kwargs)
        / f"seed_{eval_seed}",
        policy_name="lqr",
        seed=eval_seed,
    )


def main() -> None:
    os.chdir(ROOT)
    parser = argparse.ArgumentParser(description="Pantograph LQR evaluation on PROCS")
    parser.add_argument("command", choices=("eval",))
    parser.add_argument(
        "--speed",
        type=float,
        default=None,
    )
    parser.add_argument(
        "--eval-seed",
        type=int,
        default=101,
    )
    add_robustness_arguments(parser)
    args = parser.parse_args()
    if args.command != "eval":
        parser.error("LQR has no training run")
    run(
        args.speed,
        args.eval_seed,
        args.irregularity,
        args.wear_amplitude,
        args.wear_wavelength,
        args.actuator_delta,
        args.actuator_bias,
        args.pantograph,
        args.catenary,
    )


if __name__ == "__main__":
    main()
