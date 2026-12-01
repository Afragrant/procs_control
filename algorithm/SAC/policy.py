"""SAC 网络构建"""

from __future__ import annotations

from collections.abc import Callable

import torch
from tensordict.nn import NormalParamExtractor, TensorDictModule, TensorDictSequential
from torch import Tensor, nn
from torchrl.data import Bounded
from torchrl.modules import ProbabilisticActor, TanhNormal

from algorithm.LSTM_SAC.representation import HistoryLSTM
from algorithm.MLP_SAC.representation import HistoryMLP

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


def build_history_encoder(representation: str, obs_shape: tuple[int, ...], config, device) -> nn.Module:
    """History_MLP 用 MLP_SAC 的展平编码器，History_LSTM 用 LSTM_SAC 的窗口 LSTM。"""
    if len(obs_shape) != 2:
        raise ValueError(f'representation {representation!r} expects (seq_len, obs_dim) observation, got {obs_shape}')
    widths = list(config.representation_hidden_size)
    if representation == 'History_MLP':
        return HistoryMLP(obs_shape, widths, config.activation, device)
    if representation == 'History_LSTM':
        return HistoryLSTM(obs_shape, widths, device=device)
    raise ValueError(f'unknown representation {representation!r} (expected History_MLP or History_LSTM)')


def flat_obs_dim(obs_shape: tuple[int, ...]) -> int:
    if len(obs_shape) != 1:
        raise ValueError(f'expected a flat observation (obs_dim,), got {obs_shape}')
    obs_dim = int(obs_shape[0])
    if obs_dim <= 0:
        raise ValueError(f'observation dimension must be positive, got {obs_dim}')
    return obs_dim


def read_hidden_sizes(config, name: str) -> list[int]:
    raw = getattr(config, name, None)
    try:
        sizes = [int(size) for size in raw]
    except TypeError as exc:
        raise ValueError(f'{name} must be a list of positive widths, got {raw!r}') from exc
    if not sizes or any(size < 1 for size in sizes):
        raise ValueError(f'{name} must be a list of positive widths, got {raw!r}')
    return sizes


def memoryless(representation: str) -> bool:
    return representation == 'Basic_MLP'


class RunningObsNorm(nn.Module):
    def __init__(self, obs_shape: tuple[int, ...], clip_range: float = 5.0, device=None, enabled: bool = True):
        super().__init__()
        if not obs_shape:
            raise ValueError('obs_shape must be non-empty')
        self.obs_shape = tuple(obs_shape)
        self.feat_shape = (int(obs_shape[-1]),)
        self._stacked_window = len(self.obs_shape) == 2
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
        if self._stacked_window:
            obs = obs[..., -1, :]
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
    """不改写原始 'observation'，回放要用同一套统计量重算。"""
    return TensorDictModule(obs_norm, in_keys=['observation'], out_keys=[OBS_NORMED_KEY])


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
    def __init__(self, feat_dim: int, action_dim: int, widths: list[int], activation: str, device=None):
        super().__init__()
        layers: list[nn.Module] = []
        in_dim = feat_dim + action_dim
        for hidden in widths:
            layers += [nn.Linear(in_dim, hidden, device=device), make_activation(activation)]
            in_dim = hidden
        layers += [nn.Linear(in_dim, 1, device=device)]
        self.net = nn.Sequential(*layers)

    def forward(self, feat: Tensor, action: Tensor) -> Tensor:
        return self.net(torch.cat([feat, action], dim=-1))


def _actor_body(representation: str, obs_shape: tuple[int, ...], action_dim: int, config, device) -> nn.Module:
    widths = read_hidden_sizes(config, 'actor_hidden_size')
    if memoryless(representation):
        return make_action_head(flat_obs_dim(obs_shape), action_dim, widths, config.activation, device)
    repr_net = build_history_encoder(representation, obs_shape, config, device)
    return nn.Sequential(
        repr_net,
        make_action_head(repr_net.output_dim, action_dim, widths, config.activation, device),
    )


def build_actor(
    representation: str,
    obs_shape: tuple[int, ...],
    action_dim: int,
    config,
    device: torch.device,
    obs_key: str = OBS_NORMED_KEY,
) -> ProbabilisticActor:
    """构建 TorchRL 概率 actor：TanhNormal，动作范围 [-1, 1]。

    网络本身不做归一化，从 obs_key（默认 OBS_NORMED_KEY）读取已归一化观测——
    该键由采集策略包装层 / learner batch 预处理 / get_actions 各自填充。
    Basic_MLP 直接吃当前观测。History_MLP 和 History_LSTM 使用各自包里的编码器。
    """
    actor_module = TensorDictModule(
        _actor_body(representation, obs_shape, action_dim, config, device),
        in_keys=[obs_key],
        out_keys=['loc', 'scale'],
    )
    return ProbabilisticActor(
        spec=Bounded(-1.0, 1.0, (action_dim,), device=device),
        in_keys=['loc', 'scale'],
        module=actor_module,
        distribution_class=TanhNormal,
        distribution_kwargs={'low': -1.0, 'high': 1.0, 'tanh_loc': False},
        return_log_prob=False,
    )


def build_qvalue(
    representation: str,
    obs_shape: tuple[int, ...],
    action_dim: int,
    config,
    device: torch.device,
    obs_key: str = OBS_NORMED_KEY,
) -> TensorDictModule | TensorDictSequential:
    """构建单个 Q 网络（SACLoss 内部复制成 num_qvalue_nets 个集成成员）。输入为已归一化观测。

    Basic_MLP 在输入处拼接观测和动作。带历史的表征只吃观测，动作在表征之后进入 Q。
    """
    widths = read_hidden_sizes(config, 'critic_hidden_size')
    if memoryless(representation):
        return TensorDictModule(
            QHead(flat_obs_dim(obs_shape), action_dim, widths, config.activation, device),
            in_keys=[obs_key, 'action'],
            out_keys=['state_action_value'],
        )
    repr_net = build_history_encoder(representation, obs_shape, config, device)
    return TensorDictSequential(
        TensorDictModule(repr_net, in_keys=[obs_key], out_keys=['feat']),
        TensorDictModule(
            QHead(repr_net.output_dim, action_dim, widths, config.activation, device),
            in_keys=['feat', 'action'],
            out_keys=['state_action_value'],
        ),
    )


def make_qvalue_factory(
    representation: str,
    obs_shape: tuple[int, ...],
    action_dim: int,
    config,
    device: torch.device,
) -> Callable[[], TensorDictModule | TensorDictSequential]:
    return lambda: build_qvalue(representation, obs_shape, action_dim, config, device)
