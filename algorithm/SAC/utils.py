from __future__ import annotations

import torch
from tensordict.nn import TensorDictModule
from torch import Tensor, nn
from torchrl.data import Bounded
from torchrl.modules import ProbabilisticActor, TanhNormal

OBS_NORM_EPS = 1e-8
OBS_NORMED_KEY = "observation_normed"

ACTIVATIONS: dict[str, type[nn.Module]] = {
    "relu": nn.ReLU,
    "tanh": nn.Tanh,
    "silu": nn.SiLU,
    "elu": nn.ELU,
    "gelu": nn.GELU,
    "leaky_relu": nn.LeakyReLU,
}


def make_activation(name: str) -> nn.Module:
    cls = ACTIVATIONS.get(str(name).lower())
    if cls is None:
        raise ValueError(
            f"unknown activation {name!r}, expected one of {sorted(ACTIVATIONS)}"
        )
    return cls()


def flat_obs_dim(obs_shape: tuple[int, ...]) -> int:
    if len(obs_shape) != 1:
        raise ValueError(f"expected a flat observation (obs_dim,), got {obs_shape}")
    obs_dim = int(obs_shape[0])
    if obs_dim <= 0:
        raise ValueError(f"observation dimension must be positive, got {obs_dim}")
    return obs_dim


def read_hidden_sizes(config, name: str) -> list[int]:
    raw = getattr(config, name, None)
    if raw is None:
        raise ValueError(f"hidden sizes must be set, got {raw!r}")
    sizes = [int(size) for size in raw]
    return sizes


class RunningObsNorm(nn.Module):
    mean: Tensor
    var: Tensor
    count: Tensor

    def __init__(
        self,
        obs_shape: tuple[int, ...],
        clip_range: float = 10.0,
        device=None,
        enabled: bool = True,
    ):
        super().__init__()
        self.obs_shape = tuple(obs_shape)
        self.clip_range = float(clip_range)
        self.enabled = bool(enabled)
        self.register_buffer("mean", torch.zeros(self.obs_shape, device=device))
        self.register_buffer("var", torch.ones(self.obs_shape, device=device))
        self.register_buffer("count", torch.tensor(1e-4, device=device))

    @torch.no_grad()
    def update(self, obs: Tensor) -> None:
        if not self.enabled:
            return
        obs = obs.detach().to(self.mean.device)
        flat = obs.reshape(-1, *self.obs_shape).to(torch.float64)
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
    return TensorDictModule(
        obs_norm, in_keys=["observation"], out_keys=[OBS_NORMED_KEY]
    )


# SAC：均值不裁剪；log_std 夹在 [-20, 2]，标准差是它的指数。
LOG_STD_MIN = -20.0
LOG_STD_MAX = 2.0


class SquashedNormalParamExtractor(nn.Module):
    def forward(self, tensor: Tensor) -> tuple[Tensor, Tensor]:
        loc, log_std = tensor.chunk(2, -1)
        scale = log_std.clamp(LOG_STD_MIN, LOG_STD_MAX).exp()
        return loc, scale


def make_action_head(
    input_dim: int,
    action_dim: int,
    hidden_sizes: list[int],
    activation: str,
    device=None,
) -> nn.Module:
    layers: list[nn.Module] = []
    in_dim = input_dim
    for hidden in hidden_sizes:
        layers += [
            nn.Linear(in_dim, hidden, device=device),
            make_activation(activation),
        ]
        in_dim = hidden
    layers += [
        nn.Linear(in_dim, 2 * action_dim, device=device),
        SquashedNormalParamExtractor(),
    ]
    return nn.Sequential(*layers)


class QHead(nn.Module):
    def __init__(
        self,
        feat_dim: int,
        action_dim: int,
        widths: list[int],
        activation: str,
        device=None,
    ):
        super().__init__()
        layers: list[nn.Module] = []
        in_dim = feat_dim + action_dim
        for hidden in widths:
            layers += [
                nn.Linear(in_dim, hidden, device=device),
                make_activation(activation),
            ]
            in_dim = hidden
        layers += [nn.Linear(in_dim, 1, device=device)]
        self.net = nn.Sequential(*layers)

    def forward(self, feat: Tensor, action: Tensor) -> Tensor:
        return self.net(torch.cat([feat, action], dim=-1))


def build_actor(
    obs_shape: tuple[int, ...],
    action_dim: int,
    config,
    device: torch.device,
) -> ProbabilisticActor:
    actor_module = TensorDictModule(
        make_action_head(
            flat_obs_dim(obs_shape),
            action_dim,
            read_hidden_sizes(config, "actor_hidden_size"),
            config.activation,
            device,
        ),
        in_keys=[OBS_NORMED_KEY],
        out_keys=["loc", "scale"],
    )
    return ProbabilisticActor(
        spec=Bounded(-1.0, 1.0, shape=action_dim, device=device),
        in_keys=["loc", "scale"],
        module=actor_module,
        distribution_class=TanhNormal,
        distribution_kwargs={"low": -1.0, "high": 1.0, "tanh_loc": False},
        return_log_prob=False,
    )


def build_qvalue(
    obs_shape: tuple[int, ...],
    action_dim: int,
    config,
    device: torch.device,
) -> TensorDictModule:
    return TensorDictModule(
        QHead(
            flat_obs_dim(obs_shape),
            action_dim,
            read_hidden_sizes(config, "critic_hidden_size"),
            config.activation,
            device,
        ),
        in_keys=[OBS_NORMED_KEY, "action"],
        out_keys=["state_action_value"],
    )
