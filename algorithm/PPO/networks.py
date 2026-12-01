"""本算法自己的价值网络。"""

from __future__ import annotations

import math

import torch
from tensordict.nn import TensorDictModule
from torch import nn

from .policy import OBS_NORMED_KEY, flat_obs_dim, hidden_sizes, make_activation


def read_float(
    config,
    name: str,
    default: float,
    *,
    minimum: float | None = None,
    maximum: float | None = None,
) -> float:
    value = float(getattr(config, name, default))
    if not math.isfinite(value):
        raise ValueError(f'{name} must be finite, got {value}')
    if minimum is not None and value < minimum:
        raise ValueError(f'{name} must be >= {minimum}, got {value}')
    if maximum is not None and value > maximum:
        raise ValueError(f'{name} must be <= {maximum}, got {value}')
    return value


def read_int(config, name: str, default: int, *, minimum: int = 1) -> int:
    value = getattr(config, name, default)
    if isinstance(value, bool) or isinstance(value, float) and not float(value).is_integer():
        raise ValueError(f'{name} must be an integer, got {value!r}')
    value = int(value)
    if value < minimum:
        raise ValueError(f'{name} must be >= {minimum}, got {value}')
    return value


def make_value_head(
    input_dim: int,
    widths: list[int],
    activation: str,
    device=None,
) -> nn.Sequential:
    layers: list[nn.Module] = []
    in_dim = input_dim
    for hidden in widths:
        hidden = int(hidden)
        layers += [nn.Linear(in_dim, hidden, device=device), make_activation(activation)]
        in_dim = hidden
    layers.append(nn.Linear(in_dim, 1, device=device))
    return nn.Sequential(*layers)


def build_value(
    obs_shape: tuple[int, ...],
    config,
    device: torch.device,
    obs_key: str = OBS_NORMED_KEY,
) -> TensorDictModule:
    return TensorDictModule(
        make_value_head(
            flat_obs_dim(obs_shape),
            hidden_sizes(config, 'critic_hidden_size'),
            config.activation,
            device,
        ),
        in_keys=[obs_key],
        out_keys=['state_value'],
    )


def build_optimizer(name: str, params, lr: float, *, rmsprop_eps: float = 1e-5, rmsprop_alpha: float = 0.99):
    kind = str(name).lower()
    if kind == 'adam':
        return torch.optim.Adam(list(params), lr=lr)
    if kind == 'rmsprop':
        # RMSProp：decay 0.99。ε 由调用方传入。
        return torch.optim.RMSprop(list(params), lr=lr, alpha=rmsprop_alpha, eps=rmsprop_eps)
    raise ValueError(f'optimizer must be adam or rmsprop, got {name!r}')
