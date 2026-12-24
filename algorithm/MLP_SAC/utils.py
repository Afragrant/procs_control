"""MLP-SAC：历史窗口编码、观测归一化和 actor/critic。"""

from __future__ import annotations

from collections.abc import Sequence

import torch
from tensordict.nn import TensorDictModule, TensorDictSequential
from torch import Tensor, nn
from torchrl.data import Bounded
from torchrl.modules import ProbabilisticActor, TanhNormal

OBS_NORM_EPS = 1e-8
OBS_NORMED_KEY = "observation_normed"
# TanhNormal 在动作贴近 ±1 且标准差过小时，log_prob 会到 -1e6 以下。
# 下限 -5 对应标准差约 0.0067；再配合 tanh_loc，把均值限制在 (-5, 5)。
LOG_STD_MIN = -5.0
LOG_STD_MAX = 2.0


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
        if len(self.obs_shape) != 2:
            raise ValueError(f'MLP-SAC observation must be a history window, got {self.obs_shape}')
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
        # 窗口相邻帧大量重复，只统计当前这一拍。
        flat = obs[..., -1, :].reshape(-1, *self.feat_shape).to(torch.float64)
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


ACTIVATIONS: dict[str, type[nn.Module]] = {
    'relu': nn.ReLU,
    'tanh': nn.Tanh,
    'silu': nn.SiLU,
    'elu': nn.ELU,
    'gelu': nn.GELU,
    'leaky_relu': nn.LeakyReLU,
}

DEFAULT_MLP_HIDDEN = 256


def make_activation(name: str) -> nn.Module:
    cls = ACTIVATIONS.get(str(name).lower())
    if cls is None:
        raise ValueError(f'unknown activation {name!r}, expected one of {sorted(ACTIVATIONS)}')
    return cls()


def read_hidden_sizes(config, name: str) -> list[int]:
    raw = getattr(config, name, None)
    if raw is None:
        raise ValueError(f"hidden sizes must be set, got {raw!r}")
    return [int(size) for size in raw]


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


class HistoryMLP(nn.Module):
    """帧顺序由输入位置携带。"""

    def __init__(
        self,
        input_shape: Sequence[int],
        hidden_sizes: Sequence[int] | None = None,
        activation: str = 'relu',
        device: str | int | torch.device | None = None,
        **kwargs,
    ):
        super().__init__()
        if len(input_shape) != 2:
            raise ValueError(f'HistoryMLP expects input_shape (seq_len, obs_dim), got {tuple(input_shape)}')

        seq_len, obs_dim = int(input_shape[0]), int(input_shape[1])
        if seq_len <= 0 or obs_dim <= 0:
            raise ValueError(f'HistoryMLP expects positive seq_len and obs_dim, got {tuple(input_shape)}')

        hidden_sizes = tuple(hidden_sizes) if hidden_sizes else (DEFAULT_MLP_HIDDEN,)
        self.input_shape = (seq_len, obs_dim)
        self.output_dim = int(hidden_sizes[-1])

        layers: list[nn.Module] = []
        in_dim = seq_len * obs_dim
        for hidden in hidden_sizes:
            layers += [nn.Linear(in_dim, hidden, device=device), make_activation(activation)]
            in_dim = hidden
        self.model = nn.Sequential(*layers)

    def forward(self, observations: Tensor) -> Tensor:
        seq_len, obs_dim = self.input_shape
        # 不从 self.parameters() 取设备：SACLoss 的 vmap 集成执行时参数会被临时换出；
        # 输入张量由 collector/learner 保证在正确设备上
        x = torch.as_tensor(observations, dtype=torch.float32)
        if x.ndim < 3 or x.shape[-2:] != self.input_shape:
            raise ValueError(f'HistoryMLP expects trailing shape {self.input_shape}, got {tuple(x.shape)}')
        # pseudo-vmap 集成会带来额外的前置维，压平进 batch 处理
        lead_shape = x.shape[:-2]
        x = x.reshape(-1, *self.input_shape)
        return self.model(x.flatten(start_dim=1)).reshape(*lead_shape, self.output_dim)


def _history_encoder(obs_shape: tuple[int, ...], config, device) -> HistoryMLP:
    if len(obs_shape) != 2:
        raise ValueError(
            f"History_MLP expects (seq_len, obs_dim) observation, got {obs_shape}"
        )
    return HistoryMLP(
        obs_shape,
        list(config.representation_hidden_size),
        config.activation,
        device,
    )


def build_actor(
    obs_shape: tuple[int, ...],
    action_dim: int,
    config,
    device,
):
    encoder = _history_encoder(obs_shape, config, device)
    body = nn.Sequential(
        encoder,
        make_action_head(
            encoder.output_dim,
            action_dim,
            read_hidden_sizes(config, "actor_hidden_size"),
            config.activation,
            device,
        ),
    )
    return ProbabilisticActor(
        spec=Bounded(-1.0, 1.0, (action_dim,), device=device),
        in_keys=["loc", "scale"],
        module=TensorDictModule(body, in_keys=[OBS_NORMED_KEY], out_keys=["loc", "scale"]),
        distribution_class=TanhNormal,
        distribution_kwargs={"low": -1.0, "high": 1.0, "tanh_loc": True},
        return_log_prob=False,
    )


def build_qvalue(
    obs_shape: tuple[int, ...],
    action_dim: int,
    config,
    device,
):
    encoder = _history_encoder(obs_shape, config, device)
    return TensorDictSequential(
        TensorDictModule(encoder, in_keys=[OBS_NORMED_KEY], out_keys=["feat"]),
        TensorDictModule(
            QHead(
                encoder.output_dim,
                action_dim,
                read_hidden_sizes(config, "critic_hidden_size"),
                config.activation,
                device,
            ),
            in_keys=["feat", "action"],
            out_keys=["state_action_value"],
        ),
    )
