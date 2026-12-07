from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
CONFIG_PATH = ROOT / "configs/pid_procs.yaml"

from control import EstimatedForcePID
from env.procs_core import DT_BASE
from utils.config import load_config
from utils.run_utils import (
    add_robustness_arguments,
    configure_actuator,
    configure_irregularity,
    configure_plant,
    configure_speed_run,
    eval_condition_name,
    evaluate_controller,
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

    controller = EstimatedForcePID(
        pantograph=int(env_kwargs.get("pantograph", 1)),
        action_max=float(env_kwargs.get("action_max", 100.0)),
        dt=float(env_kwargs.get("dt_base", DT_BASE)),
        kp=config.kp,
        ki=config.ki,
        kd=config.kd,
    )
    evaluate_controller(
        controller,
        env_kwargs,
        ROOT
        / "results"
        / "eval"
        / "pid"
        / speed_dir
        / eval_condition_name(env_kwargs)
        / f"seed_{eval_seed}",
        policy_name="pid",
        seed=eval_seed,
    )


def main() -> None:
    os.chdir(ROOT)
    parser = argparse.ArgumentParser(
        description="Estimated-force PID evaluation on PROCS"
    )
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
        parser.error("PID has no training run")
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
