from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import torch
from tensordict import TensorDict
from tensordict.nn import TensorDictModule, TensorDictSequential
from torch import Tensor, nn
from torchrl.data import Bounded
from torchrl.modules import ProbabilisticActor, TanhNormal

OBS_NORM_EPS = 1e-8
OBS_NORMED_KEY = "observation_normed"
LOG_STD_MIN = -5.0
LOG_STD_MAX = 2.0


def _require_tensor(value, name: str) -> Tensor:
    if not isinstance(value, Tensor):
        raise TypeError(f"{name} must be a Tensor, got {type(value).__name__}")
    return value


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
        self.feat_shape = (int(obs_shape[-1]),)
        self.clip_range = float(clip_range)
        self.enabled = bool(enabled)
        self.register_buffer("mean", torch.zeros(self.feat_shape, device=device))
        self.register_buffer("var", torch.ones(self.feat_shape, device=device))
        self.register_buffer("count", torch.tensor(1e-4, device=device))

    @torch.no_grad()
    def update(self, obs: Tensor) -> None:
        if not self.enabled:
            return
        obs = obs.detach().to(self.mean.device)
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
    "relu": nn.ReLU,
    "tanh": nn.Tanh,
    "silu": nn.SiLU,
    "elu": nn.ELU,
    "gelu": nn.GELU,
    "leaky_relu": nn.LeakyReLU,
}

DEFAULT_MLP_HIDDEN = 256


def make_activation(name: str) -> nn.Module:
    cls = ACTIVATIONS.get(str(name).lower())
    if cls is None:
        raise ValueError(
            f"unknown activation {name!r}, expected one of {sorted(ACTIVATIONS)}"
        )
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
    def __init__(
        self,
        input_shape: Sequence[int],
        hidden_sizes: Sequence[int] | None = None,
        activation: str = "relu",
        device: str | int | torch.device | None = None,
        **kwargs,
    ):
        super().__init__()

        seq_len, obs_dim = int(input_shape[0]), int(input_shape[1])

        hidden_sizes = tuple(hidden_sizes) if hidden_sizes else (DEFAULT_MLP_HIDDEN,)
        self.input_shape = (seq_len, obs_dim)
        self.output_dim = int(hidden_sizes[-1])

        layers: list[nn.Module] = []
        in_dim = seq_len * obs_dim
        for hidden in hidden_sizes:
            layers += [
                nn.Linear(in_dim, hidden, device=device),
                make_activation(activation),
            ]
            in_dim = hidden
        self.model = nn.Sequential(*layers)

    def forward(self, observations: Tensor) -> Tensor:
        x = torch.as_tensor(observations, dtype=torch.float32)
        lead_shape = x.shape[:-2]
        x = x.reshape(-1, *self.input_shape)
        return self.model(x.flatten(start_dim=1)).reshape(*lead_shape, self.output_dim)


def _history_encoder(obs_shape: tuple[int, ...], config, device) -> HistoryMLP:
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
        spec=Bounded(-1.0, 1.0, torch.Size([action_dim]), device=device),
        in_keys=["loc", "scale"],
        module=TensorDictModule(
            body, in_keys=[OBS_NORMED_KEY], out_keys=["loc", "scale"]
        ),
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
        [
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
        ]
    )


def _window_batch(tensor: Tensor) -> Tensor:
    flat = tensor.reshape(-1, *tensor.shape[-2:])
    return flat


class HistoryFrameReplay:
    def __init__(
        self,
        capacity: int,
        batch_size: int,
        history_length: int,
        obs_dim: int,
    ):
        self.capacity = int(capacity)
        self.batch_size = int(batch_size)
        self.history_length = int(history_length)
        self.obs_dim = int(obs_dim)
        self._episodes: dict[int, list[np.ndarray]] = {}
        self._refcount: dict[int, int] = {}
        self._episode = np.full(self.capacity, -1, dtype=np.int64)
        self._step = np.zeros(self.capacity, dtype=np.int32)
        self._action: torch.Tensor | None = None
        self._reward = torch.zeros(self.capacity, 1, 1, dtype=torch.float32)
        self._done = torch.zeros(self.capacity, 1, 1, dtype=torch.bool)
        self._terminated = torch.zeros(self.capacity, 1, 1, dtype=torch.bool)
        self._truncated = torch.zeros(self.capacity, 1, 1, dtype=torch.bool)
        self._size = 0
        self._cursor = 0

    def __len__(self) -> int:
        return self._size

    def _drop(self, index: int) -> None:
        episode = int(self._episode[index])
        if episode < 0:
            return
        left = self._refcount.get(episode, 0) - 1
        if left <= 0:
            self._refcount.pop(episode, None)
            self._episodes.pop(episode, None)
        else:
            self._refcount[episode] = left
        self._episode[index] = -1

    def extend(self, data: TensorDict) -> None:
        history_length = self.history_length
        observation = _window_batch(
            _require_tensor(data["observation"], "observation"),
        )
        next_observation = _window_batch(
            _require_tensor(data["next", "observation"], "next observation"),
        )
        action = _require_tensor(data["action"], "action")
        action = action.reshape(observation.shape[0], *action.shape[-1:])
        if action.ndim == 2:
            action = action.unsqueeze(1)
        reward = _require_tensor(data["next", "reward"], "reward").reshape(
            observation.shape[0], 1, 1
        )
        done = _require_tensor(data["next", "done"], "done").reshape(
            observation.shape[0], 1, 1
        )
        terminated = _require_tensor(data["next", "terminated"], "terminated").reshape(
            observation.shape[0], 1, 1
        )
        truncated = _require_tensor(data["next", "truncated"], "truncated").reshape(
            observation.shape[0], 1, 1
        )
        traj_ids = _require_tensor(data["collector", "traj_ids"], "traj_ids").reshape(
            -1
        )
        if self._action is None:
            self._action = torch.zeros(
                self.capacity, *action.shape[1:], dtype=action.dtype
            )

        observation_np = observation.detach().cpu().numpy()
        next_np = next_observation.detach().cpu().numpy()
        for env_index in range(observation.shape[0]):
            if self._size == self.capacity:
                self._drop(self._cursor)
            else:
                self._size += 1
            episode = int(traj_ids[env_index])
            frames = self._episodes.get(episode)
            if frames is None:
                frames = [
                    observation_np[env_index, t].copy() for t in range(history_length)
                ]
                self._episodes[episode] = frames
                self._refcount[episode] = 0
            frames.append(next_np[env_index, -1].copy())
            step = len(frames) - history_length - 1
            slot = self._cursor
            self._episode[slot] = episode
            self._step[slot] = step
            self._action[slot] = action[env_index].detach().cpu()
            self._reward[slot] = reward[env_index].detach().cpu()
            self._done[slot] = done[env_index].detach().cpu()
            self._terminated[slot] = terminated[env_index].detach().cpu()
            self._truncated[slot] = truncated[env_index].detach().cpu()
            self._refcount[episode] = self._refcount.get(episode, 0) + 1
            self._cursor = (self._cursor + 1) % self.capacity

    def sample(self) -> TensorDict:
        action = self._action
        if action is None:
            raise RuntimeError("cannot sample from an empty history replay")
        indices = np.random.randint(0, self._size, size=self.batch_size)
        history_length = self.history_length
        observation = np.empty(
            (self.batch_size, 1, history_length, self.obs_dim), dtype=np.float32
        )
        next_observation = np.empty_like(observation)
        for batch_index, slot in enumerate(indices):
            episode = int(self._episode[slot])
            step = int(self._step[slot])
            frames = self._episodes[episode]
            observation[batch_index, 0] = np.stack(frames[step : step + history_length])
            next_observation[batch_index, 0] = np.stack(
                frames[step + 1 : step + 1 + history_length]
            )
        index = torch.as_tensor(indices, dtype=torch.int64)
        return TensorDict(
            {
                "observation": torch.as_tensor(observation),
                "action": action[index],
                "done": self._done[index],
                "terminated": self._terminated[index],
                "truncated": self._truncated[index],
                "next": TensorDict(
                    {
                        "observation": torch.as_tensor(next_observation),
                        "reward": self._reward[index],
                        "done": self._done[index],
                        "terminated": self._terminated[index],
                        "truncated": self._truncated[index],
                    },
                    batch_size=[self.batch_size, 1],
                ),
            },
            batch_size=[self.batch_size, 1],
        )
