from __future__ import annotations

"""Recurrent SAC agent and learner."""

from .utils import (
    RecurrentActor,
    RecurrentQ,
    RunningObsNorm,
    SequenceBatch,
    TrajectoryBuffer,
    action_distribution,
    replay_prefix,
    reset_env_slots,
    zero_state,
    _pad_prefix,
)

"""从回合前缀重建各网络自己的隐状态，再计算带 mask 的 SAC 损失。"""


import copy
import math
from contextlib import contextmanager

import torch
from torch import Tensor, nn
from torch.nn import functional as F



def extend_obs(obs: Tensor, next_obs: Tensor) -> Tensor:
    """学习段每个时刻的观测，再接上最后一帧的真实下一观测。中间帧的下一观测就是下一行观测。"""
    return torch.cat([obs, next_obs[:, -1:]], dim=1)


def masked_mean(values: Tensor, mask: Tensor) -> Tensor:
    weights = mask.to(dtype=values.dtype)
    return (values * weights).sum() / weights.sum().clamp_min(1.0)


def features_from_history(encoder, prefix: Tensor, lengths: Tensor, sequence: Tensor, *, grad: bool) -> Tensor:
    """前缀恢复起点 (h, c)，这段不反传。"""
    with torch.no_grad():
        state = replay_prefix(encoder, prefix, lengths)
        state = tuple(part.detach() for part in state)
    if not grad:
        with torch.no_grad():
            features, _ = encoder(sequence, state)
            return features
    features, _ = encoder(sequence, state)
    return features


def sample_action(loc: Tensor, scale: Tensor, *, rsample: bool) -> tuple[Tensor, Tensor]:
    dist = action_distribution(loc, scale)
    action = dist.rsample() if rsample else dist.sample()
    log_prob = dist.log_prob(action)
    if log_prob.shape != loc.shape[:-1]:
        log_prob = log_prob.reshape(loc.shape[:-1])
    return action, log_prob


@contextmanager
def frozen(modules):
    params = [param for module in modules for param in module.parameters()]
    previous = [param.requires_grad for param in params]
    try:
        for param in params:
            param.requires_grad_(False)
        yield
    finally:
        for param, flag in zip(params, previous, strict=True):
            param.requires_grad_(flag)


@torch.no_grad()
def soft_update(target: nn.Module, source: nn.Module, tau: float) -> None:
    for target_param, source_param in zip(target.parameters(), source.parameters(), strict=True):
        target_param.mul_(1.0 - tau).add_(source_param, alpha=tau)
    for target_buffer, source_buffer in zip(target.buffers(), source.buffers(), strict=True):
        target_buffer.copy_(source_buffer)


def _hidden_size(config) -> int:
    hidden_sizes = list(config.representation_hidden_size)
    if not hidden_sizes or int(hidden_sizes[-1]) <= 0:
        raise ValueError(f'representation_hidden_size must end with a positive size, got {hidden_sizes}')
    return int(hidden_sizes[-1])


class RecurrentSACLearner:
    def __init__(self, config, obs_dim: int, action_dim: int, device: torch.device, obs_norm: RunningObsNorm | None):
        self.device = device
        self.obs_norm = obs_norm
        self.gamma = float(config.gamma)
        self.tau = float(config.tau)
        self.auto_alpha = bool(config.use_automatic_entropy_tuning)
        self.target_entropy = -float(action_dim)
        self.use_grad_clip = bool(getattr(config, 'use_grad_clip', False))
        self.grad_clip_norm = float(getattr(config, 'grad_clip_norm', 0.5))
        hidden = _hidden_size(config)
        actor_sizes = list(config.actor_hidden_size)
        critic_sizes = list(config.critic_hidden_size)
        activation = config.activation

        self.actor = RecurrentActor(obs_dim, action_dim, hidden, actor_sizes, activation, device)
        self.q1 = RecurrentQ(obs_dim, action_dim, hidden, critic_sizes, activation, device)
        self.q2 = RecurrentQ(obs_dim, action_dim, hidden, critic_sizes, activation, device)
        self.target_q1 = copy.deepcopy(self.q1).eval()
        self.target_q2 = copy.deepcopy(self.q2).eval()
        for target in (self.target_q1, self.target_q2):
            for param in target.parameters():
                param.requires_grad_(False)

        self.log_alpha = nn.Parameter(torch.tensor(math.log(float(config.alpha)), device=device))
        min_alpha = getattr(config, 'min_alpha', None)
        self.min_log_alpha = None if min_alpha is None else math.log(float(min_alpha))

        self.optimizer = {
            'actor': torch.optim.Adam(self.actor.parameters(), lr=float(config.learning_rate_actor)),
            'critic': torch.optim.Adam(
                list(self.q1.parameters()) + list(self.q2.parameters()),
                lr=float(config.learning_rate_critic),
            ),
        }
        if self.auto_alpha:
            alpha_lr = float(getattr(config, 'learning_rate_alpha', config.learning_rate_actor))
            self.optimizer['alpha'] = torch.optim.Adam([self.log_alpha], lr=alpha_lr)

    def alpha(self) -> Tensor:
        if self.min_log_alpha is not None:
            self.log_alpha.data.clamp_(min=self.min_log_alpha)
        return self.log_alpha.detach().exp()

    def update(self, batch: SequenceBatch, *, update_actor: bool = True) -> dict[str, float]:
        """批评家每次都更新。update_actor 为假时演员和温度不动，避免策略追着还没稳住的 Q。"""
        batch = self._normalize(batch.to(self.device))
        q_loss = self.critic_loss(batch)
        if update_actor:
            actor_loss, log_prob = self.actor_loss(batch)
            self._step(self.optimizer['actor'], actor_loss, self.actor.parameters())
        else:
            with torch.no_grad():
                actor_loss, log_prob = self.actor_loss(batch)
        self._step(self.optimizer['critic'], q_loss, list(self.q1.parameters()) + list(self.q2.parameters()))
        info = {
            'Qloss': float(q_loss.detach()),
            'Ploss': float(actor_loss.detach()),
            'entropy': float(masked_mean(-log_prob.detach(), batch.mask).detach()),
        }
        if self.auto_alpha:
            if update_actor:
                alpha_loss = self.alpha_loss(log_prob, batch.mask)
                self._step(self.optimizer['alpha'], alpha_loss, [self.log_alpha])
            info['alpha'] = float(self.alpha())
        soft_update(self.target_q1, self.q1, self.tau)
        soft_update(self.target_q2, self.q2, self.tau)
        return info

    def critic_loss(self, batch: SequenceBatch) -> Tensor:
        target = self.target_value(batch)
        extended = extend_obs(batch.obs, batch.next_obs)
        predictions = []
        for critic in (self.q1, self.q2):
            features = features_from_history(
                critic.encoder, batch.prefix, batch.prefix_lengths, extended, grad=True
            )
            predictions.append(critic.head(features[:, :-1], batch.action).squeeze(-1))
        prediction = torch.stack(predictions, dim=0)
        per_q = F.mse_loss(prediction, target.detach().expand_as(prediction), reduction='none')
        return masked_mean(per_q.sum(0), batch.mask)

    @torch.no_grad()
    def target_value(self, batch: SequenceBatch) -> Tensor:
        extended = extend_obs(batch.obs, batch.next_obs)
        actor_features = features_from_history(
            self.actor.encoder, batch.prefix, batch.prefix_lengths, extended, grad=False
        )
        loc, scale = self.actor.head(actor_features[:, 1:])
        next_action, next_log_prob = sample_action(loc, scale, rsample=False)
        next_q = []
        for critic in (self.target_q1, self.target_q2):
            features = features_from_history(
                critic.encoder, batch.prefix, batch.prefix_lengths, extended, grad=False
            )
            next_q.append(critic.head(features[:, 1:], next_action).squeeze(-1))
        reward = batch.reward.squeeze(-1)
        # 发散才切断 bootstrap。线路终点是 truncated，环境会重置，但价值仍从重置前的下一观测自举。
        bootstrap = (~batch.terminated.reshape(reward.shape)).to(dtype=reward.dtype)
        return reward + self.gamma * bootstrap * (torch.min(next_q[0], next_q[1]) - self.alpha() * next_log_prob)

    def actor_loss(self, batch: SequenceBatch) -> tuple[Tensor, Tensor]:
        extended = extend_obs(batch.obs, batch.next_obs)
        features = features_from_history(self.actor.encoder, batch.prefix, batch.prefix_lengths, extended, grad=True)
        loc, scale = self.actor.head(features[:, :-1])
        action, log_prob = sample_action(loc, scale, rsample=True)
        # 冻结 Q 参数，但 Q 头仍对动作反传，actor 才能看到动作如何影响 Q。
        with frozen((self.q1, self.q2)):
            values = []
            for critic in (self.q1, self.q2):
                critic_features = features_from_history(
                    critic.encoder, batch.prefix, batch.prefix_lengths, extended, grad=False
                )
                values.append(critic.head(critic_features[:, :-1], action).squeeze(-1))
        loss = masked_mean(self.alpha() * log_prob - torch.min(values[0], values[1]), batch.mask)
        return loss, log_prob

    def alpha_loss(self, log_prob: Tensor, mask: Tensor) -> Tensor:
        return masked_mean(-self.log_alpha * (log_prob.detach() + self.target_entropy), mask)

    def _normalize(self, batch: SequenceBatch) -> SequenceBatch:
        if self.obs_norm is None or not self.obs_norm.enabled:
            return batch
        batch.prefix = self.obs_norm.normalize(batch.prefix)
        batch.obs = self.obs_norm.normalize(batch.obs)
        batch.next_obs = self.obs_norm.normalize(batch.next_obs)
        return batch

    def _step(self, optimizer, loss: Tensor, params) -> None:
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        if self.use_grad_clip:
            nn.utils.clip_grad_norm_(list(params), self.grad_clip_norm)
        optimizer.step()

    def state_dict(self) -> dict:
        return {
            'actor': self.actor.state_dict(),
            'q1': self.q1.state_dict(),
            'q2': self.q2.state_dict(),
            'target_q1': self.target_q1.state_dict(),
            'target_q2': self.target_q2.state_dict(),
            'log_alpha': self.log_alpha.detach().cpu(),
            'optimizers': {name: optimizer.state_dict() for name, optimizer in self.optimizer.items()},
        }

    def load_state_dict(self, state: dict) -> None:
        self.actor.load_state_dict(state['actor'])
        self.q1.load_state_dict(state['q1'])
        self.q2.load_state_dict(state['q2'])
        self.target_q1.load_state_dict(state['target_q1'])
        self.target_q2.load_state_dict(state['target_q2'])
        self.log_alpha.data.copy_(state['log_alpha'].to(self.log_alpha.device))
        for name, optimizer_state in state.get('optimizers', {}).items():
            if name in self.optimizer:
                self.optimizer[name].load_state_dict(optimizer_state)

"""采集时为每个并行环境保存 actor 的 (h, c)，回合结束只清该环境的槽位。"""


import os
from pathlib import Path

import numpy as np
import torch
from torch.utils.tensorboard import SummaryWriter



def _actor_update_interval(config) -> int:
    value = getattr(config, 'actor_update_interval', 1)
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f'actor_update_interval must be a positive integer, got {value!r}')
    return value


class RecurrentSACAgent:
    def __init__(self, config, envs):
        self.config = config
        self.device = torch.device(str(config.device))
        self.test_mode = bool(getattr(config, 'test_mode', False))
        torch.manual_seed(int(getattr(config, 'seed', 0) or 0))
        if envs is None:
            raise ValueError('RecurrentSACAgent requires envs')
        self.envs = envs
        self.num_envs = int(envs.num_workers)
        self.obs_shape = tuple(envs.observation_spec_unbatched['observation'].shape)
        if len(self.obs_shape) != 1:
            raise ValueError(f'Recurrent SAC expects a single-frame observation, got {self.obs_shape}')
        self.obs_dim = int(self.obs_shape[0])
        self.action_dim = int(envs.action_spec_unbatched.shape[-1])

        self.obs_norm = RunningObsNorm(
            self.obs_shape,
            getattr(config, 'obsnorm_range', 10.0),
            enabled=bool(getattr(config, 'use_obsnorm', True)),
        ).to(self.device)
        self.learner = self._make_learner()
        self.policy = self.learner.actor
        self.hidden_size = self.policy.encoder.hidden_size
        self.num_layers = self.policy.encoder.num_layers
        self.replay = TrajectoryBuffer(int(config.buffer_size), int(config.sequence_length))
        self.current_step = 0
        self._vec_steps = 0
        self._critic_updates = 0
        self._td = None
        self._actor_state = None
        self._episode_return = np.zeros(self.num_envs, dtype=np.float64)
        self.episode_return_log: list[tuple[int, float]] = []

        log_dir = Path(str(config.log_dir)) / f'seed_{getattr(config, "seed", 0)}'
        log_dir.mkdir(parents=True, exist_ok=True)
        self.writer = SummaryWriter(log_dir=str(log_dir))
        self.model_dir_save = str(Path(str(config.model_dir)) / f'seed_{getattr(config, "seed", 0)}')

    def _make_learner(self):
        return RecurrentSACLearner(self.config, self.obs_dim, self.action_dim, self.device, self.obs_norm)

    def train(self, vec_steps: int) -> dict[str, float]:
        if self.test_mode:
            raise RuntimeError('train() is not allowed in test mode')
        self._ensure_started()
        training_frequency = int(getattr(self.config, 'training_frequency', 1))
        n_epochs = int(getattr(self.config, 'n_epochs', 1))
        start_training = int(getattr(self.config, 'start_training', 0))
        actor_update_interval = _actor_update_interval(self.config)
        info: dict[str, float] = {}
        for _ in range(int(vec_steps)):
            self._interact_once()
            if self.current_step > start_training and self._vec_steps % training_frequency == 0:
                for _ in range(n_epochs):
                    sample = self.replay.sample(int(self.config.batch_size))
                    if sample is None:
                        continue
                    update_actor = self._critic_updates % actor_update_interval == 0
                    info = self.learner.update(sample, update_actor=update_actor)
                    self._critic_updates += 1
                    self._refresh_actor_state()
                    self.writer.add_scalar('train/policy_loss', info['Ploss'], self.current_step)
                    self.writer.add_scalar('train/q_loss', info['Qloss'], self.current_step)
                    self.writer.add_scalar('train/entropy', info['entropy'], self.current_step)
                    if 'proposal_loss' in info:
                        self.writer.add_scalar('train/proposal_loss', info['proposal_loss'], self.current_step)
                    if 'alpha' in info:
                        self.writer.add_scalar('train/alpha', info['alpha'], self.current_step)
        return info

    def _zero_state(self, batch: int):
        return zero_state(batch, self.hidden_size, self.device, num_layers=self.num_layers)

    def _ensure_started(self) -> None:
        if self._td is not None:
            return
        self._td = self.envs.reset()
        self._actor_state = self._zero_state(self.num_envs)
        self.replay.start(self.num_envs)

    @torch.no_grad()
    def _refresh_actor_state(self) -> None:
        # 缓冲区里的动作来自更新前的权重。从回合起点重放，下一次采集才和训练用的 (h, c) 一致。
        rows = []
        lengths = []
        for index in range(self.num_envs):
            frames = self.replay.unfinished_frames(index)
            rows.append(torch.stack(frames) if frames else torch.zeros(0, self.obs_dim))
            lengths.append(int(rows[-1].shape[0]))
        length_tensor = torch.tensor(lengths)
        prefix = self.obs_norm.normalize(_pad_prefix(rows).to(self.device))
        self._actor_state = replay_prefix(self.policy.encoder, prefix, length_tensor)

    def _interact_once(self) -> None:
        obs = self._td['observation']
        action, self._actor_state = self.act(obs, self._actor_state, deterministic=False)
        self._td.set('action', action.detach().to(device=self._td.device, dtype=torch.float32))
        transition, self._td = self.envs.step_and_maybe_reset(self._td)
        warmup = int(getattr(self.config, 'start_training', 0))
        # warmup == 0 表示没有预热，统计量停在初值。
        warming = self.current_step < warmup
        if warming:
            self.obs_norm.update(transition['observation'])
        self._store_transition(transition)
        self._record_episode_returns(transition)
        # 统计量变过之后，在线 (h, c) 仍按旧归一化。存完这一帧再重放，下一步才和回放一致。
        if warming and self.obs_norm.enabled:
            self._refresh_actor_state()
        # 环境 reset 之后、下一帧进入 actor 之前清零。采集 batch 结束不清。
        done = self._done_mask(transition)
        self._actor_state = reset_env_slots(self._actor_state, done)
        self.current_step += self.num_envs
        self._vec_steps += 1

    def _store_transition(self, transition) -> None:
        nxt = transition['next']
        for index in range(self.num_envs):
            terminated = bool(nxt['terminated'][index].reshape(-1)[0].item())
            truncated = bool(nxt['truncated'][index].reshape(-1)[0].item())
            self.replay.add(
                index,
                transition['observation'][index],
                transition['action'][index],
                nxt['reward'][index],
                nxt['observation'][index],
                terminated,
                truncated,
            )

    def _done_mask(self, transition) -> torch.Tensor:
        nxt = transition['next']
        terminated = nxt['terminated'].reshape(self.num_envs, -1)[:, 0]
        truncated = nxt['truncated'].reshape(self.num_envs, -1)[:, 0]
        return terminated | truncated

    def _record_episode_returns(self, transition) -> None:
        nxt = transition['next']
        reward = np.asarray(nxt['reward'].detach().cpu().reshape(self.num_envs, -1)[:, 0], dtype=np.float64)
        done = np.asarray(self._done_mask(transition).detach().cpu(), dtype=bool)
        self._episode_return += reward
        if not done.any():
            return
        step = int(self.current_step + self.num_envs)
        completed = self._episode_return[done]
        self.writer.add_scalar('train/episode_return', float(completed.mean()), step)
        for value in completed:
            self.episode_return_log.append((step, float(value)))
        self._episode_return[done] = 0.0

    @torch.no_grad()
    def act(self, obs, state, deterministic: bool = False):
        obs_t = torch.as_tensor(obs, dtype=torch.float32, device=self.device)
        if obs_t.ndim != 2:
            raise ValueError(f'act expects [batch, obs_dim], got {tuple(obs_t.shape)}')
        if state[0].shape[1] != obs_t.shape[0]:
            raise ValueError(f'state batch {state[0].shape[1]} does not match observations {obs_t.shape[0]}')
        normed = self.obs_norm.normalize(obs_t)
        loc, scale, next_state = self.policy(normed.unsqueeze(1), state)
        dist = action_distribution(loc[:, 0], scale[:, 0])
        action = dist.deterministic_sample if deterministic else dist.sample()
        return action, next_state

    def get_actions(self, observations: np.ndarray, test_mode: bool = False, state=None) -> dict:
        """不传入 state 时从零状态算动作，不会读写采集用的 actor 状态。"""
        obs = torch.as_tensor(np.asarray(observations, dtype=np.float32))
        if obs.ndim == len(self.obs_shape):
            obs = obs.unsqueeze(0)
        if state is None:
            state = self._zero_state(obs.shape[0])
        action, next_state = self.act(obs, state, deterministic=test_mode)
        return {
            'actions': action.detach().cpu().numpy(),
            'state': next_state,
        }

    def eval_action(self):
        """评估用的独立状态。和采集状态不是同一份。"""
        holder = {'state': self._zero_state(1)}

        def reset_state():
            holder['state'] = self._zero_state(1)

        def _fn(obs):
            result = self.get_actions(obs, test_mode=True, state=holder['state'])
            holder['state'] = result['state']
            return result['actions'][0]

        _fn.reset_state = reset_state
        return _fn

    def finish(self) -> None:
        self.writer.flush()
        self.writer.close()

    def save_model(self, name: str, model_path: str | None = None) -> None:
        save_dir = model_path or self.model_dir_save
        os.makedirs(save_dir, exist_ok=True)
        checkpoint = {
            'policy': self.policy.state_dict(),
            'obs_norm': self.obs_norm.state_dict(),
            'learner': self.learner.state_dict(),
        }
        torch.save(checkpoint, os.path.join(save_dir, name))

    def load_model(self, path: str, model: str | None = None) -> None:
        checkpoint_path = Path(path) if model is None else Path(path) / model
        if not checkpoint_path.is_file():
            raise FileNotFoundError(f'checkpoint not found: {checkpoint_path}')
        checkpoint = torch.load(checkpoint_path, map_location=self.device, weights_only=False)
        self.learner.load_state_dict(checkpoint['learner'])
        self.policy.load_state_dict(checkpoint['policy'])
        self.obs_norm.load_state_dict(checkpoint['obs_norm'])
