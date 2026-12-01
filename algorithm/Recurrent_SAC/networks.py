"""Actor 与 Q 各自持有编码器。候选动作只进 Q 头，不写进历史。"""

from __future__ import annotations

from torch import Tensor, nn
from torchrl.modules import TanhNormal

from .encoder import RecurrentEncoder, State
from .policy import QHead, make_action_head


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
        *,
        window: int = 32,
        proj_dim: int = 32,
    ):
        super().__init__()
        self.encoder = RecurrentEncoder(obs_dim, hidden_size, device, window=window, proj_dim=proj_dim)
        self.head = make_action_head(self.encoder.output_dim, action_dim, head_sizes, activation, device)

    def forward(
        self,
        obs_seq: Tensor,
        state: State | None = None,
        *,
        prefix: Tensor | None = None,
        prefix_lengths: Tensor | None = None,
        windows: Tensor | None = None,
    ) -> tuple[Tensor, Tensor, State]:
        features, next_state = self.encoder(
            obs_seq, state, prefix=prefix, prefix_lengths=prefix_lengths, windows=windows
        )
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
        *,
        window: int = 32,
        proj_dim: int = 32,
    ):
        super().__init__()
        self.encoder = RecurrentEncoder(obs_dim, hidden_size, device, window=window, proj_dim=proj_dim)
        self.head = QHead(self.encoder.output_dim, action_dim, head_sizes, activation, device)

    def forward(
        self,
        obs_seq: Tensor,
        action: Tensor,
        state: State | None = None,
        *,
        prefix: Tensor | None = None,
        prefix_lengths: Tensor | None = None,
        windows: Tensor | None = None,
    ) -> tuple[Tensor, State]:
        features, next_state = self.encoder(
            obs_seq, state, prefix=prefix, prefix_lengths=prefix_lengths, windows=windows
        )
        return self.head(features, action), next_state
