from __future__ import annotations

import copy
import functools

import torch
from torchrl.envs import GymWrapper

from .procs_env import ProcsEnv


def make_procs_env(
    env_kwargs: dict, *, history_length: int | None = None
) -> GymWrapper:
    kwargs = dict(env_kwargs)
    if history_length is not None:
        kwargs["history_length"] = history_length
    return GymWrapper(ProcsEnv(**kwargs))


def _worker_env(index: int, env_kwargs: dict, seed: int | None) -> GymWrapper:
    env = make_procs_env(env_kwargs)
    if seed is not None:
        env.set_seed(int(seed) + index)
    return env


def close_envs(envs) -> None:
    try:
        envs.close()
    except RuntimeError:
        pass


def make_envs(config):
    from torchrl.envs import ParallelEnv, SerialEnv

    env_kwargs = copy.deepcopy(getattr(config, "env_kwargs", {}) or {})
    num_envs = int(getattr(config, "parallels", 1))
    vectorize = getattr(config, "vectorize", "SubprocVecEnv")
    seed = getattr(config, "env_seed", None)

    env_fns = [
        functools.partial(_worker_env, i, env_kwargs, seed) for i in range(num_envs)
    ]
    env_cls = ParallelEnv if vectorize == "SubprocVecEnv" else SerialEnv
    envs = env_cls(num_envs, env_fns)
    torch.manual_seed(int(getattr(config, "seed", 0) or 0))
    return envs
