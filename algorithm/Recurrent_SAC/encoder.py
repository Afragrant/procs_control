"""显式传入和返回 (h, c) 的双层 LSTM 编码器。模块内部不保存隐状态。

最近若干帧在出口做线性投影，不进入 LSTM。
"""

from __future__ import annotations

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
    """把观测序列编码成每个时刻的特征，并拼上最近窗口的投影。

    obs_seq 是 [batch, time, obs_dim]。state 是双层 LSTM 的 (h, c)，形状 [2, batch, hidden]。
    LSTM 只吃当前帧。出口是最后一层隐状态拼上窗口投影，维数 hidden + proj_dim。
    """

    def __init__(
        self,
        obs_dim: int,
        hidden_size: int,
        device=None,
        *,
        window: int = 32,
        proj_dim: int = 32,
    ):
        super().__init__()
        obs_dim = int(obs_dim)
        hidden_size = int(hidden_size)
        window = int(window)
        proj_dim = int(proj_dim)
        if obs_dim <= 0 or hidden_size <= 0:
            raise ValueError(f'obs_dim and hidden_size must be positive, got {obs_dim}, {hidden_size}')
        if window < 1 or proj_dim < 1:
            raise ValueError(f'window and proj_dim must be positive, got {window}, {proj_dim}')
        self.obs_dim = obs_dim
        self.hidden_size = hidden_size
        self.num_layers = NUM_LAYERS
        self.window = window
        self.proj_dim = proj_dim
        self.output_dim = hidden_size + proj_dim
        self.lstm = nn.LSTM(
            obs_dim, hidden_size, num_layers=self.num_layers, batch_first=True, device=device
        )
        set_forget_bias(self.lstm)
        self.window_proj = nn.Linear(window * obs_dim, proj_dim, device=device)
        self.window_norm = nn.LayerNorm(proj_dim, device=device)

    def forward(
        self,
        obs_seq: Tensor,
        state: State | None = None,
        *,
        prefix: Tensor | None = None,
        prefix_lengths: Tensor | None = None,
        windows: Tensor | None = None,
    ) -> tuple[Tensor, State]:
        if obs_seq.ndim != 3 or obs_seq.shape[-1] != self.obs_dim:
            raise ValueError(f'expected [batch, time, {self.obs_dim}], got {tuple(obs_seq.shape)}')
        output, next_state = _lstm(self.lstm, obs_seq, state)
        flat = self._window_flat(obs_seq, prefix, prefix_lengths, windows)
        projected = self.window_norm(self.window_proj(flat))
        return torch.cat([output, projected], dim=-1), next_state

    def _window_flat(
        self,
        obs_seq: Tensor,
        prefix: Tensor | None,
        prefix_lengths: Tensor | None,
        windows: Tensor | None,
    ) -> Tensor:
        batch, time, _ = obs_seq.shape
        if windows is not None:
            if windows.shape != (batch, time, self.window, self.obs_dim):
                raise ValueError(
                    f'expected windows {(batch, time, self.window, self.obs_dim)}, got {tuple(windows.shape)}'
                )
            return windows.reshape(batch, time, self.window * self.obs_dim)
        return flat_windows(obs_seq, prefix, prefix_lengths, self.window)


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


def empty_window(batch: int, window: int, obs_dim: int, device, dtype=torch.float32) -> Tensor:
    """下一步使用的右侧对齐帧环，不含当前帧。长度是 window - 1。"""
    look = max(int(window) - 1, 0)
    return torch.zeros(int(batch), look, int(obs_dim), device=device, dtype=dtype)


def reset_window_slots(ring: Tensor, done: Tensor) -> Tensor:
    """只清零 done 为真的帧环。done 形状 [num_envs]。"""
    done = done.reshape(-1).bool()
    if ring.shape[0] != done.shape[0]:
        raise ValueError(f'window batch {ring.shape[0]} does not match done {tuple(done.shape)}')
    done = done.to(device=ring.device)
    if not bool(done.any()):
        return ring
    ring = ring.clone()
    ring[done] = 0
    return ring


def lookback_frames(prefix: Tensor, lengths: Tensor, window: int) -> Tensor:
    """每个序列末尾的 window-1 帧，左侧用 0 补齐。prefix 按 lengths 左对齐。"""
    batch, time, obs_dim = prefix.shape
    look = int(window) - 1
    out = prefix.new_zeros(batch, max(look, 0), obs_dim)
    if look <= 0 or time == 0:
        return out
    lengths = lengths.detach().to(device=prefix.device, dtype=torch.long).reshape(-1)
    if lengths.numel() != batch:
        raise ValueError(f'prefix batch {batch} does not match lengths {lengths.numel()}')
    if int(lengths.max()) > time:
        raise ValueError(f'prefix length {int(lengths.max())} exceeds time dimension {time}')
    index = lengths.view(batch, 1) - look + torch.arange(look, device=prefix.device).view(1, look)
    valid = index >= 0
    safe = index.clamp(0, time - 1)
    gathered = prefix.gather(1, safe.unsqueeze(-1).expand(batch, look, obs_dim))
    return torch.where(valid.unsqueeze(-1), gathered, out)


def flat_windows(
    sequence: Tensor,
    prefix: Tensor | None,
    lengths: Tensor | None,
    window: int,
) -> Tensor:
    """每个时刻向前看 window 帧，展平成 [batch, time, window * obs_dim]。回合起点左侧补 0。"""
    batch, time, obs_dim = sequence.shape
    window = int(window)
    if window < 1:
        raise ValueError(f'window must be positive, got {window}')
    if window == 1:
        return sequence
    if prefix is None or lengths is None or prefix.shape[1] == 0:
        prefix = sequence.new_zeros(batch, 0, obs_dim)
        lengths = torch.zeros(batch, dtype=torch.long, device=sequence.device)
    elif prefix.shape[0] != batch or prefix.shape[-1] != obs_dim:
        raise ValueError(f'prefix {tuple(prefix.shape)} does not match sequence {(batch, time, obs_dim)}')
    history = torch.cat([lookback_frames(prefix, lengths, window), sequence], dim=1)
    framed = history.unfold(1, window, 1)
    return framed.permute(0, 1, 3, 2).reshape(batch, time, window * obs_dim)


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
