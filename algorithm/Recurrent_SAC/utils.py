from __future__ import annotations

"""Recurrent SAC networks, encoder, and trajectory buffer."""

"""本算法自己的观测归一化，以及 actor / Q 头部。"""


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

"""显式传入和返回 (h, c) 的双层 LSTM 编码器。模块内部不保存隐状态。"""


import torch
from torch import Tensor, nn

State = tuple[Tensor, Tensor]
FORGET_BIAS = 1.0
NUM_LAYERS = 2


def set_forget_bias(lstm: nn.LSTM, value: float = FORGET_BIAS) -> None:
    """遗忘门总偏置置为 value。bias_ih 与 bias_hh 在门里相加，只把前者设为 value，后者清零。"""
    hidden = int(lstm.hidden_size)
    with torch.no_grad():
        for name, param in lstm.named_parameters():
            if param.ndim != 1 or param.shape[0] != 4 * hidden:
                continue
            forget = param[hidden : 2 * hidden]
            if 'bias_ih' in name:
                forget.fill_(value)
            elif 'bias_hh' in name:
                forget.zero_()


def _lstm(lstm: nn.LSTM, *args):
    # 优化器原地改写权重后，cuDNN 的连续权重块会失效。先压紧，否则每次前向都告警并多拷一次。
    lstm.flatten_parameters()
    return lstm(*args)


class RecurrentEncoder(nn.Module):
    """把观测序列编码成每个时刻的特征。

    obs_seq 是 [batch, time, obs_dim]。state 是双层 LSTM 的 (h, c)，形状 [2, batch, hidden]。
    LSTM 只吃当前帧。出口是最后一层隐状态，维数 hidden。
    """

    def __init__(self, obs_dim: int, hidden_size: int, device=None):
        super().__init__()
        obs_dim = int(obs_dim)
        hidden_size = int(hidden_size)
        if obs_dim <= 0 or hidden_size <= 0:
            raise ValueError(f'obs_dim and hidden_size must be positive, got {obs_dim}, {hidden_size}')
        self.obs_dim = obs_dim
        self.hidden_size = hidden_size
        self.num_layers = NUM_LAYERS
        self.output_dim = hidden_size
        self.lstm = nn.LSTM(
            obs_dim, hidden_size, num_layers=self.num_layers, batch_first=True, device=device
        )
        set_forget_bias(self.lstm)

    def forward(self, obs_seq: Tensor, state: State | None = None) -> tuple[Tensor, State]:
        if obs_seq.ndim != 3 or obs_seq.shape[-1] != self.obs_dim:
            raise ValueError(f'expected [batch, time, {self.obs_dim}], got {tuple(obs_seq.shape)}')
        return _lstm(self.lstm, obs_seq, state)


def zero_state(
    batch: int, hidden_size: int, device, dtype=torch.float32, num_layers: int = NUM_LAYERS
) -> State:
    hidden = torch.zeros(int(num_layers), int(batch), int(hidden_size), device=device, dtype=dtype)
    return hidden, torch.zeros_like(hidden)


def reset_env_slots(state: State, done: Tensor) -> State:
    """只清零 done 为真的环境槽位。done 形状 [num_envs]。"""
    done = done.reshape(-1).bool()
    hidden, cell = state
    if hidden.shape[1] != done.shape[0] or cell.shape != hidden.shape:
        raise ValueError(f'state batch {hidden.shape[1]} does not match done {tuple(done.shape)}')
    done = done.to(device=hidden.device)
    if not bool(done.any()):
        return state
    hidden = hidden.clone()
    cell = cell.clone()
    hidden[:, done] = 0
    cell[:, done] = 0
    return hidden, cell


def replay_prefix(encoder: RecurrentEncoder, prefix: Tensor, lengths: Tensor) -> State:
    """从零状态重放每个样本自己的前缀，得到学习段起点的 (h, c)。长度为 0 的样本保持零状态。"""
    batch, time, _ = prefix.shape
    lengths = lengths.detach().to(dtype=torch.long, device='cpu').reshape(-1)
    if lengths.numel() != batch:
        raise ValueError(f'prefix batch {batch} does not match lengths {lengths.numel()}')
    state = zero_state(batch, encoder.hidden_size, prefix.device, prefix.dtype, encoder.num_layers)
    if time == 0 or not bool((lengths > 0).any()):
        return state
    if int(lengths.max()) > time:
        raise ValueError(f'prefix length {int(lengths.max())} exceeds time dimension {time}')
    index = (lengths > 0).nonzero(as_tuple=False).flatten()
    packed = nn.utils.rnn.pack_padded_sequence(
        prefix.index_select(0, index.to(prefix.device)),
        lengths.index_select(0, index),
        batch_first=True,
        enforce_sorted=False,
    )
    _, (hidden, cell) = _lstm(encoder.lstm, packed)
    state_h, state_c = state
    state_h = state_h.clone()
    state_c = state_c.clone()
    slot = index.to(state_h.device)
    state_h[:, slot] = hidden
    state_c[:, slot] = cell
    return state_h, state_c

"""Actor 与 Q 各自持有编码器。候选动作只进 Q 头，不写进历史。"""


from torch import Tensor, nn
from torchrl.modules import TanhNormal



def action_distribution(loc: Tensor, scale: Tensor) -> TanhNormal:
    return TanhNormal(loc, scale, low=-1.0, high=1.0, tanh_loc=False)


class RecurrentActor(nn.Module):
    def __init__(
        self,
        obs_dim: int,
        action_dim: int,
        hidden_size: int,
        head_sizes: list[int],
        activation: str,
        device=None,
    ):
        super().__init__()
        self.encoder = RecurrentEncoder(obs_dim, hidden_size, device)
        self.head = make_action_head(self.encoder.output_dim, action_dim, head_sizes, activation, device)

    def forward(
        self,
        obs_seq: Tensor,
        state: State | None = None,
    ) -> tuple[Tensor, Tensor, State]:
        features, next_state = self.encoder(obs_seq, state)
        loc, scale = self.head(features)
        return loc, scale, next_state


class RecurrentQ(nn.Module):
    def __init__(
        self,
        obs_dim: int,
        action_dim: int,
        hidden_size: int,
        head_sizes: list[int],
        activation: str,
        device=None,
    ):
        super().__init__()
        self.encoder = RecurrentEncoder(obs_dim, hidden_size, device)
        self.head = QHead(self.encoder.output_dim, action_dim, head_sizes, activation, device)

    def forward(
        self,
        obs_seq: Tensor,
        action: Tensor,
        state: State | None = None,
    ) -> tuple[Tensor, State]:
        features, next_state = self.encoder(obs_seq, state)
        return self.head(features, action), next_state

"""按环境、按回合保存轨迹，并采样同一回合内的连续片段。"""


import torch
from torch import Tensor


class SequenceBatch:
    def __init__(self, **fields):
        self.__dict__.update(fields)

    def to(self, device) -> SequenceBatch:
        for name, value in self.__dict__.items():
            if torch.is_tensor(value):
                setattr(self, name, value.to(device))
        return self


class TrajectoryBuffer:
    """容量按转移条数计。淘汰时只丢掉整条已结束回合，避免把前缀切碎。

    shortcut: 一条仍在进行的回合超过容量时会暂时留着，因为从回合起点重放前缀不能把它拆开。
    """

    def __init__(self, capacity: int, seq_len: int):
        if capacity <= 0 or seq_len <= 0:
            raise ValueError(f'capacity and seq_len must be positive, got {capacity}, {seq_len}')
        self.capacity = int(capacity)
        self.seq_len = int(seq_len)
        self._episodes: list[dict] = []
        self._open: dict[int, dict] = {}
        self._steps = 0
        self._next_episode_id = 0

    def start(self, num_envs: int) -> None:
        self._open = {index: self._blank() for index in range(int(num_envs))}

    def add(
        self,
        env_index: int,
        obs: Tensor,
        action: Tensor,
        reward: Tensor,
        next_obs: Tensor,
        terminated: bool,
        truncated: bool,
    ) -> None:
        episode = self._open[env_index]
        episode['obs'].append(obs.detach().to(dtype=torch.float32, device='cpu').reshape(-1))
        episode['action'].append(action.detach().to(dtype=torch.float32, device='cpu').reshape(-1))
        episode['reward'].append(reward.detach().to(dtype=torch.float32, device='cpu').reshape(1))
        episode['next_obs'].append(next_obs.detach().to(dtype=torch.float32, device='cpu').reshape(-1))
        episode['terminated'].append(torch.tensor([bool(terminated)]))
        episode['truncated'].append(torch.tensor([bool(truncated)]))
        self._steps += 1
        if terminated or truncated:
            self._close(env_index)
        self._trim()

    @property
    def completed(self) -> list[dict]:
        return self._episodes

    def unfinished_frames(self, env_index: int) -> list[Tensor]:
        return self._open[env_index]['obs']

    def sample(self, batch_size: int) -> SequenceBatch | None:
        pool = self._candidates()
        if not pool:
            return None
        choice = torch.randint(len(pool), (int(batch_size),))
        prefixes = []
        lengths = []
        obs_rows = []
        action_rows = []
        reward_rows = []
        next_rows = []
        terminated_rows = []
        episode_ids = []
        step_ids = []
        masks = []
        for index in choice.tolist():
            episode = pool[index]
            start, segment, mask = self._window(episode)
            prefixes.append(episode['obs'][:start])
            lengths.append(start)
            obs_rows.append(segment['obs'])
            action_rows.append(segment['action'])
            reward_rows.append(segment['reward'])
            next_rows.append(segment['next_obs'])
            terminated_rows.append(segment['terminated'])
            masks.append(mask)
            episode_ids.append(int(episode['episode_id']))
            step_ids.append(torch.arange(start, start + self.seq_len))
        return SequenceBatch(
            prefix=_pad_prefix(prefixes),
            prefix_lengths=torch.tensor(lengths, dtype=torch.long),
            obs=torch.stack(obs_rows),
            action=torch.stack(action_rows),
            reward=torch.stack(reward_rows),
            next_obs=torch.stack(next_rows),
            terminated=torch.stack(terminated_rows),
            mask=torch.stack(masks),
            episode_id=torch.tensor(episode_ids, dtype=torch.long),
            step_id=torch.stack(step_ids),
        )

    def _window(self, episode: dict) -> tuple[int, dict, Tensor]:
        length = int(episode['obs'].shape[0])
        keys = ('obs', 'action', 'reward', 'next_obs', 'terminated')
        if length >= self.seq_len:
            start = int(torch.randint(length - self.seq_len + 1, ()).item())
            end = start + self.seq_len
            self._check_slice(episode, start, end)
            segment = {key: episode[key][start:end] for key in keys}
            return start, segment, torch.ones(self.seq_len)
        self._check_slice(episode, 0, length)
        segment = {key: _pad_time(episode[key], self.seq_len) for key in keys}
        # 补齐的第一帧放真实下一观测，终止步的 bootstrap 才能看到它。
        segment['obs'][length] = episode['next_obs'][-1]
        mask = torch.zeros(self.seq_len)
        mask[:length] = 1
        return 0, segment, mask

    def _candidates(self) -> list[dict]:
        ready = [episode for episode in self._episodes if int(episode['obs'].shape[0]) > 0]
        for episode in self._open.values():
            if len(episode['obs']) >= self.seq_len:
                ready.append(_stack(episode))
        return ready

    def _check_slice(self, episode: dict, start: int, end: int) -> None:
        obs = episode['obs'][start:end]
        nxt = episode['next_obs'][start:end]
        if end - start > 1 and not torch.equal(nxt[:-1], obs[1:]):
            raise RuntimeError('learning segment is not contiguous inside the episode')
        if end < episode['obs'].shape[0] and not torch.equal(nxt[-1], episode['obs'][end]):
            raise RuntimeError('next observation does not stay inside the same episode')
        if episode['terminated'][start : end - 1].any() or episode['truncated'][start : end - 1].any():
            raise RuntimeError('learning segment crosses an episode boundary')

    def _blank(self) -> dict:
        episode_id = self._next_episode_id
        self._next_episode_id += 1
        return {
            'obs': [],
            'action': [],
            'reward': [],
            'next_obs': [],
            'terminated': [],
            'truncated': [],
            'episode_id': episode_id,
        }

    def _close(self, env_index: int) -> None:
        episode = self._open[env_index]
        if episode['obs']:
            self._episodes.append(_stack(episode))
        self._open[env_index] = self._blank()

    def _trim(self) -> None:
        while self._steps > self.capacity and self._episodes:
            dropped = self._episodes.pop(0)
            self._steps -= int(dropped['obs'].shape[0])


def _stack(episode: dict) -> dict:
    return {
        'obs': torch.stack(episode['obs']),
        'action': torch.stack(episode['action']),
        'reward': torch.stack(episode['reward']),
        'next_obs': torch.stack(episode['next_obs']),
        'terminated': torch.stack(episode['terminated']),
        'truncated': torch.stack(episode['truncated']),
        'episode_id': episode['episode_id'],
    }


def _pad_time(value: Tensor, seq_len: int) -> Tensor:
    if int(value.shape[0]) == seq_len:
        return value
    padded = value.new_zeros((seq_len, *value.shape[1:]))
    padded[: int(value.shape[0])] = value
    return padded


def _pad_prefix(prefixes: list[Tensor]) -> Tensor:
    batch = len(prefixes)
    width = max((int(prefix.shape[0]) for prefix in prefixes), default=0)
    obs_dim = int(prefixes[0].shape[-1])
    padded = prefixes[0].new_zeros(batch, width, obs_dim)
    for index, prefix in enumerate(prefixes):
        if prefix.shape[0]:
            padded[index, : prefix.shape[0]] = prefix
    return padded
