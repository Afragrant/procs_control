from __future__ import annotations

"""PPO networks and observation normalization."""

"""本算法自己的观测归一化和 TanhNormal actor。采集时记下行为策略的对数概率。"""


import torch
from tensordict.nn import NormalParamExtractor, TensorDictModule
from torch import Tensor, nn
from torchrl.data import Bounded
from torchrl.modules import ProbabilisticActor, TanhNormal

OBS_NORM_EPS = 1e-8
OBS_NORMED_KEY = 'observation_normed'

ACTIVATIONS: dict[str, type[nn.Module]] = {
    'relu': nn.ReLU,
    'tanh': nn.Tanh,
    'silu': nn.SiLU,
    'elu': nn.ELU,
    'gelu': nn.GELU,
    'leaky_relu': nn.LeakyReLU,
}


def make_activation(name: str) -> nn.Module:
    cls = ACTIVATIONS.get(str(name).lower())
    if cls is None:
        raise ValueError(f'unknown activation {name!r}, expected one of {sorted(ACTIVATIONS)}')
    return cls()


def flat_obs_dim(obs_shape: tuple[int, ...]) -> int:
    if len(obs_shape) != 1:
        raise ValueError(f'expected a flat observation (obs_dim,), got {obs_shape}')
    obs_dim = int(obs_shape[0])
    if obs_dim <= 0:
        raise ValueError(f'observation dimension must be positive, got {obs_dim}')
    return obs_dim


def hidden_sizes(config, name: str) -> list[int]:
    raw = getattr(config, name, None)
    try:
        sizes = [int(size) for size in raw]
    except TypeError as exc:
        raise ValueError(f'{name} must be a list of positive widths, got {raw!r}') from exc
    if not sizes or any(size < 1 for size in sizes):
        raise ValueError(f'{name} must be a list of positive widths, got {raw!r}')
    return sizes


class RunningObsNorm(nn.Module):
    mean: Tensor
    var: Tensor
    count: Tensor

    def __init__(self, obs_shape: tuple[int, ...], clip_range: float = 10.0, device=None, enabled: bool = True):
        super().__init__()
        if not obs_shape:
            raise ValueError('obs_shape must be non-empty')
        self.obs_shape = tuple(obs_shape)
        self.feat_shape = (int(obs_shape[-1]),)
        self.clip_range = float(clip_range)
        self.enabled = bool(enabled)
        self.register_buffer('mean', torch.zeros(self.feat_shape, device=device))
        self.register_buffer('var', torch.ones(self.feat_shape, device=device))
        self.register_buffer('count', torch.tensor(1e-4, device=device))

    @torch.no_grad()
    def update(self, obs: Tensor) -> None:
        if not self.enabled:
            return
        obs = obs.detach().to(self.mean.device)
        flat = obs.reshape(-1, *self.feat_shape).to(torch.float64)
        n = flat.shape[0]
        batch_mean = flat.mean(dim=0)
        batch_var = flat.var(dim=0, unbiased=False)
        batch_count = float(n)

        delta = batch_mean - self.mean.double()
        total = self.count.item() + batch_count
        new_mean = self.mean.double() + delta * batch_count / total
        m_a = self.var.double() * self.count.item()
        m_b = batch_var * batch_count
        m2 = m_a + m_b + delta.square() * self.count.item() * batch_count / total
        self.mean.copy_(new_mean.float())
        self.var.copy_((m2 / total).float())
        self.count.fill_(total)

    def normalize(self, obs: Tensor) -> Tensor:
        if not self.enabled:
            return obs
        normalized = (obs - self.mean) / torch.sqrt(self.var + OBS_NORM_EPS)
        return normalized.clamp(-self.clip_range, self.clip_range)

    def forward(self, obs: Tensor) -> Tensor:
        return self.normalize(obs)


def build_obs_norm_layer(obs_norm: RunningObsNorm) -> TensorDictModule:
    """不改写原始 observation，回放要用同一套统计量重算。"""
    return TensorDictModule(obs_norm, in_keys=['observation'], out_keys=[OBS_NORMED_KEY])


# 均值限制在 [-LOC_MAX, LOC_MAX]，避免 TanhNormal 的 log π 在饱和动作处溢出。
LOC_MAX = 5.0
# 下界 0.05：再低时 TanhNormal 的熵降到约 -5，对数概率梯度被裁剪后策略不再移动。
# 上界 2：没有上界时，多个 epoch 会把 scale 推到几十，log π 的差溢出。
SCALE_MIN = 0.05
SCALE_MAX = 2.0


class BoundedNormalParamExtractor(nn.Module):
    def __init__(self, loc_max: float = LOC_MAX, scale_min: float = SCALE_MIN, scale_max: float = SCALE_MAX):
        super().__init__()
        self.extractor = NormalParamExtractor(scale_lb=scale_min)
        self.loc_max = float(loc_max)
        self.scale_max = float(scale_max)

    def forward(self, tensor: Tensor) -> tuple[Tensor, Tensor]:
        loc, scale = self.extractor(tensor)
        return loc.clamp(-self.loc_max, self.loc_max), scale.clamp_max(self.scale_max)


def make_action_head(
    input_dim: int, action_dim: int, widths: list[int], activation: str, device=None
) -> nn.Module:
    """输出层用很小的正交初始化，使一开始 loc≈0、scale≈1。"""
    layers: list[nn.Module] = []
    in_dim = input_dim
    for hidden in widths:
        layers += [nn.Linear(in_dim, hidden, device=device), make_activation(activation)]
        in_dim = hidden
    output = nn.Linear(in_dim, 2 * action_dim, device=device)
    nn.init.orthogonal_(output.weight, gain=0.01)
    nn.init.zeros_(output.bias)
    layers += [output, BoundedNormalParamExtractor()]
    return nn.Sequential(*layers)


def build_actor(
    obs_shape: tuple[int, ...],
    action_dim: int,
    config,
    device: torch.device,
    obs_key: str = OBS_NORMED_KEY,
) -> ProbabilisticActor:
    """网络从 obs_key 读取已经归一化的当前观测。"""
    actor_module = TensorDictModule(
        make_action_head(
            flat_obs_dim(obs_shape),
            action_dim,
            hidden_sizes(config, 'actor_hidden_size'),
            config.activation,
            device,
        ),
        in_keys=[obs_key],
        out_keys=['loc', 'scale'],
    )
    return ProbabilisticActor(
        spec=Bounded(-1.0, 1.0, (action_dim,), device=device),
        in_keys=['loc', 'scale'],
        module=actor_module,
        distribution_class=TanhNormal,
        distribution_kwargs={'low': -1.0, 'high': 1.0, 'tanh_loc': False},
        return_log_prob=True,
    )

"""本算法自己的价值网络。"""


import math

import torch
from tensordict.nn import TensorDictModule
from torch import nn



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
