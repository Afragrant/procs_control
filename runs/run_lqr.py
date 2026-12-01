"""评估受电弓 LQR。不训练。接触力不进控制器。"""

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

    controller = PantographLQR(
        pantograph=int(env_kwargs.get("pantograph", 1)),
        pantograph_param_scale=env_kwargs.get("pantograph_param_scale"),
        action_max=float(env_kwargs.get("action_max", 100.0)),
        control_freq=float(env_kwargs.get("control_freq", 100.0)),
        observer_hz=config.observer_hz,
        feedback_hz=config.feedback_hz,
        q_force=config.q_force,
        q_integral=config.q_integral,
        r_control=config.r_control,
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
        help="evaluate one speed in km/h; default runs 200 to 300",
    )
    parser.add_argument(
        "--eval-seed",
        type=int,
        default=101,
        help="rollout seed for stochastic environments",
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
