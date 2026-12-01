"""SAC learner built on torchrl's SACLoss (double Q, target networks, alpha tuning)."""

from __future__ import annotations

import math

import torch
from tensordict import TensorDict
from torch import nn
from torchrl.objectives import SACLoss, SoftUpdate

from .policy import OBS_NORMED_KEY, RunningObsNorm, build_actor, build_qvalue

LOSS_FUNCTION = 'smooth_l1'  # Huber：|TD| 超过 1 后线性增长，离群目标不再被平方放大


def resolve_target_entropy(config, action_dim: int) -> float:
    """配置里写了 target_entropy 就用它，包括 0；没写则用 -action_dim。"""
    if not hasattr(config, 'target_entropy'):
        return -float(action_dim)
    return float(config.target_entropy)


class SACLearner:
    """网络不含归一化模块，因为 SACLoss 克隆 Q 集成会冻住 buffer 副本。"""

    def __init__(
        self,
        config,
        obs_shape: tuple[int, ...],
        action_dim: int,
        device: torch.device,
        obs_norm: RunningObsNorm | None = None,
    ):
        self.config = config
        self.device = device
        self.obs_norm = obs_norm
        self.use_automatic_entropy_tuning = bool(config.use_automatic_entropy_tuning)
        self.use_grad_clip = bool(getattr(config, 'use_grad_clip', False))
        self.grad_clip_norm = float(getattr(config, 'grad_clip_norm', 0.5))
        self.deactivate_vmap = representation_is_recurrent(config.representation)

        self.actor = build_actor(config.representation, obs_shape, action_dim, config, device)
        alpha_bounds = _alpha_bounds(config)
        self.loss_module = SACLoss(
            actor_network=self.actor,
            qvalue_network=build_qvalue(config.representation, obs_shape, action_dim, config, device),
            num_qvalue_nets=2,
            loss_function=LOSS_FUNCTION,
            alpha_init=float(config.alpha),
            fixed_alpha=not self.use_automatic_entropy_tuning,
            target_entropy=resolve_target_entropy(config, action_dim),
            delay_actor=False,
            delay_qvalue=True,
            deactivate_vmap=self.deactivate_vmap,
            **alpha_bounds,
        )
        self.loss_module.make_value_estimator(gamma=float(config.gamma))
        self.target_updater = SoftUpdate(self.loss_module, tau=float(config.tau))

        self.optimizer = {
            'actor': torch.optim.Adam(
                self.loss_module.actor_network_params.flatten_keys().values(),
                lr=float(config.learning_rate_actor),
            ),
            'critic': torch.optim.Adam(
                self.loss_module.qvalue_network_params.flatten_keys().values(),
                lr=float(config.learning_rate_critic),
            ),
        }
        if self.use_automatic_entropy_tuning:
            alpha_lr = float(getattr(config, 'learning_rate_alpha', config.learning_rate_actor))
            self.optimizer['alpha'] = torch.optim.Adam([self.loss_module.log_alpha], lr=alpha_lr)

    def _normalize_batch(self, batch: TensorDict) -> TensorDict:
        if self.obs_norm is None:
            return batch
        batch[OBS_NORMED_KEY] = self.obs_norm.normalize(batch['observation'])
        batch['next', OBS_NORMED_KEY] = self.obs_norm.normalize(batch['next', 'observation'])
        return batch

    def update(self, batch, *, update_actor: bool = True) -> dict[str, float]:
        batch = self._normalize_batch(batch.to(self.device))
        out = self.loss_module(batch)

        if update_actor:
            self.optimizer['actor'].zero_grad()
            out['loss_actor'].backward()
            if self.use_grad_clip:
                nn.utils.clip_grad_norm_(
                    self.loss_module.actor_network_params.flatten_keys().values(), self.grad_clip_norm
                )
            self.optimizer['actor'].step()
            if self.use_automatic_entropy_tuning:
                self.optimizer['alpha'].zero_grad()
                out['loss_alpha'].backward()
                self.optimizer['alpha'].step()

        self.optimizer['critic'].zero_grad()
        out['loss_qvalue'].backward()
        if self.use_grad_clip:
            nn.utils.clip_grad_norm_(
                self.loss_module.qvalue_network_params.flatten_keys().values(), self.grad_clip_norm
            )
        self.optimizer['critic'].step()

        self.target_updater.step()

        info = {
            'Qloss': float(out['loss_qvalue'].detach()),
            'Ploss': float(out['loss_actor'].detach()),
            # -log π。平衡时等于 target_entropy，配置里的 -1 就是曲线要去的 -1。
            'entropy': float(out['entropy'].detach()),
        }
        if self.use_automatic_entropy_tuning:
            info['alpha'] = float(out['alpha'].detach())
        return info

    def state_dict(self) -> dict:
        return {
            'loss_module': self.loss_module.state_dict(),
            'optimizers': {name: opt.state_dict() for name, opt in self.optimizer.items()},
        }

    def load_state_dict(self, state: dict) -> None:
        self.loss_module.load_state_dict(state['loss_module'], strict=True)
        for name, opt_state in state.get('optimizers', {}).items():
            if name in self.optimizer:
                self.optimizer[name].load_state_dict(opt_state)


def representation_is_recurrent(representation: str) -> bool:
    return representation == 'History_LSTM'


def _alpha_bounds(config) -> dict[str, float]:
    """只在配置写了边界时传给 SACLoss。只写下限时，上限交给库里的缺省。"""
    bounds = {}
    for name in ('min_alpha', 'max_alpha'):
        if not hasattr(config, name):
            continue
        value = getattr(config, name)
        if value is None:
            continue
        value = float(value)
        if not math.isfinite(value) or value <= 0.0:
            raise ValueError(f'{name} must be finite and positive, got {value}')
        bounds[name] = value
    if 'min_alpha' in bounds and 'max_alpha' in bounds and bounds['min_alpha'] > bounds['max_alpha']:
        raise ValueError(f'min_alpha must be <= max_alpha, got {bounds["min_alpha"]} and {bounds["max_alpha"]}')
    return bounds
