"""本算法自己的观测归一化，以及 actor / Q 头部。"""

from __future__ import annotations

import torch
from tensordict.nn import NormalParamExtractor
from torch import Tensor, nn

OBS_NORM_EPS = 1e-8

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


class RunningObsNorm(nn.Module):
    def __init__(self, obs_shape: tuple[int, ...], clip_range: float = 5.0, device=None, enabled: bool = True):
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


# float32 的 tanh 在 |z|>=8 饱和，atanh 只能回到约 7.25，log π 会到 -1e5；5 仍能反变换。
# scale 限制在 [0.05, 2]。
LOC_MAX = 5.0
SCALE_MIN = 0.05
SCALE_MAX = 2.0


class BoundedNormalParamExtractor(nn.Module):
    def __init__(self, loc_max: float = LOC_MAX, scale_min: float = SCALE_MIN, scale_max: float = SCALE_MAX):
        super().__init__()
        self.loc_max = float(loc_max)
        self.scale_max = float(scale_max)
        self.extractor = NormalParamExtractor(scale_lb=scale_min)

    def forward(self, tensor: Tensor) -> tuple[Tensor, Tensor]:
        loc, scale = self.extractor(tensor)
        return loc.clamp(-self.loc_max, self.loc_max), scale.clamp_max(self.scale_max)


def make_action_head(
    input_dim: int, action_dim: int, hidden_sizes: list[int], activation: str, device=None
) -> nn.Module:
    layers: list[nn.Module] = []
    in_dim = input_dim
    for hidden in hidden_sizes:
        layers += [nn.Linear(in_dim, hidden, device=device), make_activation(activation)]
        in_dim = hidden
    layers += [nn.Linear(in_dim, 2 * action_dim, device=device), BoundedNormalParamExtractor()]
    return nn.Sequential(*layers)


class QHead(nn.Module):
    def __init__(self, feat_dim: int, action_dim: int, hidden_sizes: list[int], activation: str, device=None):
        super().__init__()
        layers: list[nn.Module] = []
        in_dim = feat_dim + action_dim
        for hidden in hidden_sizes:
            layers += [nn.Linear(in_dim, hidden, device=device), make_activation(activation)]
            in_dim = hidden
        layers += [nn.Linear(in_dim, 1, device=device)]
        self.net = nn.Sequential(*layers)

    def forward(self, feat: Tensor, action: Tensor) -> Tensor:
        return self.net(torch.cat([feat, action], dim=-1))
