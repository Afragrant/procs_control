from __future__ import annotations

"""PPO agent and learner."""

from .utils import (
    OBS_NORMED_KEY,
    RunningObsNorm,
    build_actor,
    build_obs_norm_layer,
    build_optimizer,
    build_value,
    read_float,
    read_int,
)

"""裁剪版 PPO。优势用 GAE，同一段 rollout 打乱后做多轮小批量更新。"""


import math

import torch
from tensordict import TensorDict
from torch import nn
from torchrl.objectives import ClipPPOLoss, ValueEstimators


_BATCH_KEYS = (
    'observation',
    'action',
    ('next', 'observation'),
    ('next', 'reward'),
    ('next', 'done'),
    ('next', 'terminated'),
    ('next', 'truncated'),
)


def _normalize_advantage(advantage: torch.Tensor) -> torch.Tensor:
    if advantage.numel() < 2:
        return advantage
    centered = advantage - advantage.mean()
    scale = advantage.std(unbiased=False)
    if not torch.isfinite(scale) or float(scale) < 1e-6:
        return centered
    return centered / scale.clamp_min(1e-6)


def _clip_value_arg(config):
    raw = getattr(config, 'clip_value', False)
    if isinstance(raw, bool) or raw is None:
        return bool(raw)
    value = float(raw)
    if not math.isfinite(value) or value <= 0.0:
        raise ValueError(f'clip_value must be true or a positive radius, got {raw!r}')
    return value


def _approximate_kl(log_ratio: torch.Tensor) -> torch.Tensor:
    """Schulman 的近似 KL，逐样本 r - 1 - log r。log_ratio 是 log(π_new/π_old)。

    每一项都 ≥ 0。正负对数比率不会像 mean(log π_old - log π_new) 那样抵消。
    exp 只在 ±20 内计算，避免溢出；真的对数比率更远时，这个下界已经远大于 target_kl。
    """
    safe = log_ratio.detach().clamp(-20.0, 20.0)
    return torch.expm1(safe) - safe


class _StableClipPPOLoss(ClipPPOLoss):
    """PPO-Clip。对数比率限制在 ±log_ratio_clip，避免未裁剪项 exp 溢出。

    乐观的那一支仍由 clip_epsilon 裁到 [1-ε, 1+ε]。
    悲观的那一支（优势为负、比率又很大）TorchRL 会直接乘上未裁剪比率。
    比率留到 e^20 时，一个样本就能把策略损失打到 1e7，梯度方向由它决定。
    这里把比率限制在 e^log_ratio_clip，早停则看截断前的近似 KL。
    """

    def __init__(self, *args, log_ratio_clip: float = 2.0, **kwargs):
        super().__init__(*args, **kwargs)
        self.log_ratio_clip = float(log_ratio_clip)

    def _log_weight(self, tensordict, adv_shape):
        log_weight, dist, _signed_kl = super()._log_weight(tensordict, adv_shape)
        approx_kl = _approximate_kl(log_weight)
        limit = self.log_ratio_clip
        return log_weight.clamp(-limit, limit), dist, approx_kl


class PPOLearner:
    """PPO-Clip。优势在打乱前标准化一次。这段 rollout 不进回放。"""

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
        self.gamma = read_float(config, 'gamma', 0.99, minimum=0.0, maximum=1.0)
        self.gae_lambda = read_float(config, 'gae_lambda', 0.95, minimum=0.0, maximum=1.0)
        self.clip_epsilon = read_float(config, 'clip_epsilon', 0.2)
        if self.clip_epsilon <= 0.0:
            raise ValueError(f'clip_epsilon must be positive, got {self.clip_epsilon}')
        self.clip_value = _clip_value_arg(config)
        self.entropy_coeff = read_float(config, 'entropy_coeff', 0.0, minimum=0.0)
        self.critic_coeff = read_float(config, 'critic_coeff', 0.5)
        if self.critic_coeff <= 0.0:
            raise ValueError('critic_coeff must be positive so the value function is trained')
        self.normalize_advantage = bool(getattr(config, 'normalize_advantage', True))
        self.n_epochs = read_int(config, 'n_epochs', 4, minimum=1)
        self.minibatch_size = read_int(config, 'batch_size', 64, minimum=1)
        # 0 表示不提前停止。超过的是 Schulman 近似 KL，不是带符号的对数比率均值。
        target_kl = read_float(config, 'target_kl', 0.02, minimum=0.0)
        self.target_kl = None if target_kl == 0.0 else target_kl
        self.use_grad_clip = bool(getattr(config, 'use_grad_clip', True))
        self.grad_clip_norm = read_float(config, 'grad_clip_norm', 0.5, minimum=0.0)
        self.log_ratio_clip = read_float(config, 'log_ratio_clip', 2.0)
        if self.log_ratio_clip <= 0.0:
            raise ValueError(f'log_ratio_clip must be positive, got {self.log_ratio_clip}')
        ppo_log_clip = max(abs(math.log1p(-self.clip_epsilon)), abs(math.log1p(self.clip_epsilon)))
        if self.log_ratio_clip <= ppo_log_clip:
            raise ValueError(
                f'log_ratio_clip ({self.log_ratio_clip}) must be wider than the PPO clip '
                f'({ppo_log_clip:.4f}); clip_epsilon already limits the optimistic branch'
            )

        self.actor = build_actor(obs_shape, action_dim, config, device)
        self.critic = build_value(obs_shape, config, device)
        self.loss_module = _StableClipPPOLoss(
            actor_network=self.actor,
            critic_network=self.critic,
            clip_epsilon=self.clip_epsilon,
            entropy_bonus=self.entropy_coeff > 0.0,
            entropy_coeff=self.entropy_coeff,
            critic_coeff=self.critic_coeff,
            loss_critic_type='l2',
            normalize_advantage=False,
            clip_value=self.clip_value,
            log_ratio_clip=self.log_ratio_clip,
        )
        self.loss_module.make_value_estimator(
            ValueEstimators.GAE,
            gamma=self.gamma,
            lmbda=self.gae_lambda,
            differentiable=False,
        )
        self.log_prob_key = self.loss_module.tensor_keys.sample_log_prob

        lr_actor = read_float(config, 'learning_rate_actor', 3e-4)
        lr_critic = read_float(config, 'learning_rate_critic', lr_actor)
        if lr_actor <= 0.0 or lr_critic <= 0.0:
            raise ValueError(f'learning rates must be positive, got actor={lr_actor}, critic={lr_critic}')
        optimizer_name = str(getattr(config, 'optimizer', 'adam'))
        rmsprop_eps = read_float(config, 'rmsprop_eps', 1e-5, minimum=0.0)
        actor_params = list(self.loss_module.actor_network_params.flatten_keys().values())
        critic_params = list(self.loss_module.critic_network_params.flatten_keys().values())
        self._actor_params = actor_params
        self._critic_params = critic_params
        self.optimizer = {
            'actor': build_optimizer(optimizer_name, actor_params, lr_actor, rmsprop_eps=rmsprop_eps),
            'critic': build_optimizer(optimizer_name, critic_params, lr_critic, rmsprop_eps=rmsprop_eps),
        }

    def _prepare_batch(self, data: TensorDict) -> TensorDict:
        log_prob_key = self.log_prob_key
        candidates = (*_BATCH_KEYS, log_prob_key, 'sample_log_prob', 'action_log_prob')
        present = []
        for key in candidates:
            if key in present or data.get(key, default=None) is None:
                continue
            present.append(key)
        if 'action' not in present:
            raise RuntimeError('PPO rollout is missing action')
        batch = data.select(*present).detach().clone().to(self.device)
        if batch.get(log_prob_key, default=None) is None:
            for alias in ('sample_log_prob', 'action_log_prob'):
                if alias != log_prob_key and batch.get(alias, default=None) is not None:
                    batch.set(log_prob_key, batch.get(alias))
                    break
        if batch.get(log_prob_key, default=None) is None:
            raise RuntimeError(f'PPO rollout is missing {log_prob_key}')
        if self.obs_norm is not None:
            batch[OBS_NORMED_KEY] = self.obs_norm.normalize(batch['observation'])
            batch['next', OBS_NORMED_KEY] = self.obs_norm.normalize(batch['next', 'observation'])
        return batch

    def _obs_norm_is_cold(self) -> bool:
        """统计量还是初值。第一批数据不能按均值 0、方差 1 送进网络。"""
        return self.obs_norm is not None and self.obs_norm.enabled and float(self.obs_norm.count) < 1.0

    @torch.no_grad()
    def _set_behavior_log_prob(self, batch: TensorDict) -> None:
        """用当前策略在这批归一化观测上的 log π 覆盖采集时记下的值。

        只在归一化统计刚被这批数据更新时调用。这样重要性比率从 1 开始，
        而不是去比较两套不同归一化下的对数概率。
        """
        current = batch.get(self.log_prob_key)
        log_prob = self.actor.get_dist(batch).log_prob(batch.get('action'))
        batch.set(self.log_prob_key, log_prob.reshape(current.shape))

    def _kl_stop(self, mean_kl: float) -> bool:
        """这一轮小批量的近似 KL 已经过线，或者数值坏了。不要再做这一步。"""
        if self.target_kl is None:
            return False
        return (not math.isfinite(mean_kl)) or mean_kl > self.target_kl

    def _loss_tensors(self, minibatch: TensorDict):
        out = self.loss_module(minibatch)
        if out.get('kl_approx', None) is None:
            raise RuntimeError('PPO loss did not return kl_approx')
        actor_loss = out['loss_objective']
        if 'loss_entropy' in out:
            actor_loss = actor_loss + out['loss_entropy']
        critic_loss = out['loss_critic']
        info = {
            'Qloss': float(critic_loss.detach()),
            'Ploss': float(actor_loss.detach()),
            'kl': float(out['kl_approx'].detach()),
        }
        if 'clip_fraction' in out:
            info['clip_fraction'] = float(out['clip_fraction'].detach())
        if 'entropy' in out:
            info['entropy'] = float(out['entropy'].detach())
        return info, actor_loss, critic_loss

    def _apply_update(self, actor_loss: torch.Tensor, critic_loss: torch.Tensor) -> None:
        self.optimizer['actor'].zero_grad(set_to_none=True)
        self.optimizer['critic'].zero_grad(set_to_none=True)
        (actor_loss + critic_loss).backward()
        if self.use_grad_clip and self.grad_clip_norm > 0.0:
            nn.utils.clip_grad_norm_(self._actor_params, self.grad_clip_norm)
            nn.utils.clip_grad_norm_(self._critic_params, self.grad_clip_norm)
        self.optimizer['actor'].step()
        self.optimizer['critic'].step()

    def update(self, data: TensorDict) -> dict[str, float]:
        """用刚采到的 rollout 做 n_epochs 轮更新。调用前不要把这批数据写进回放池。"""
        # 第一批：先用原始观测拟合均值和方差，再归一化、重算行为对数概率。
        # 之后的批次：采集和更新共用同一套统计，学完再把这批并进统计，给下一段用。
        cold_start = self._obs_norm_is_cold()
        if cold_start:
            self.obs_norm.update(data.get('observation'))
        batch = self._prepare_batch(data)
        if cold_start:
            self._set_behavior_log_prob(batch)
        with torch.no_grad():
            self.loss_module.value_estimator(
                batch,
                params=self.loss_module.critic_network_params,
                target_params=self.loss_module.target_critic_network_params,
            )
        if batch.get('advantage', default=None) is None:
            raise RuntimeError('GAE did not write advantage')
        if self.normalize_advantage:
            batch.set('advantage', _normalize_advantage(batch.get('advantage')))

        flat = batch.reshape(-1)
        n = int(flat.batch_size[0])
        if n < 1:
            raise RuntimeError('PPO rollout is empty')
        if self.minibatch_size > n:
            raise ValueError(f'batch_size ({self.minibatch_size}) is larger than the rollout ({n})')

        totals: dict[str, float] = {}
        updates = 0
        pending: dict[str, float] | None = None
        stop = False
        for _ in range(self.n_epochs):
            order = torch.randperm(n, device=flat.device)
            epoch_kl = 0.0
            epoch_updates = 0
            for start in range(0, n, self.minibatch_size):
                info, actor_loss, critic_loss = self._loss_tensors(
                    flat[order[start : start + self.minibatch_size]]
                )
                # KL 是这一步更新之前量的。过线就丢掉这一步和后面的 epoch，避免再推远。
                mean_kl = (epoch_kl + info['kl']) / (epoch_updates + 1)
                if self._kl_stop(mean_kl):
                    pending = info
                    stop = True
                    break
                self._apply_update(actor_loss, critic_loss)
                updates += 1
                epoch_updates += 1
                epoch_kl += info['kl']
                for key, value in info.items():
                    totals[key] = totals.get(key, 0.0) + value
            if stop:
                break
        if self.obs_norm is not None and not cold_start:
            self.obs_norm.update(batch['observation'])
        if updates == 0:
            if pending is None:
                raise RuntimeError('PPO rollout produced no minibatch')
            return pending
        return {key: value / updates for key, value in totals.items()}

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

"""同步 PPO。所有环境走完同一段 rollout，再一起更新。"""


import math
import os
from pathlib import Path

import numpy as np
import torch
from tensordict import TensorDict
from tensordict.nn import TensorDictSequential
from torch.utils.tensorboard import SummaryWriter
from torchrl.collectors import Collector
from torchrl.envs import EnvBase
from torchrl.envs.utils import ExplorationType, set_exploration_type



def sample_actions(
    actor,
    obs_norm: RunningObsNorm,
    obs_shape: tuple[int, ...],
    observations: np.ndarray,
    *,
    deterministic: bool,
) -> np.ndarray:
    """原始观测进归一化层，再进 actor。deterministic 取 TanhNormal 的均值动作。"""
    obs = torch.as_tensor(np.asarray(observations, dtype=np.float32), device=torch.device('cpu'))
    single = obs.ndim == len(obs_shape)
    if single:
        obs = obs.unsqueeze(0)
    device = next(actor.parameters()).device
    obs_normed = obs_norm.normalize(obs.to(device))
    td = TensorDict({OBS_NORMED_KEY: obs_normed}, batch_size=[obs_normed.shape[0]], device=device)
    if deterministic:
        with set_exploration_type(ExplorationType.DETERMINISTIC):
            td = actor(td)
    else:
        with set_exploration_type(ExplorationType.RANDOM):
            td = actor(td)
    return td['action'].detach().cpu().numpy()


def log_episode_returns(agent, returns: list[float]) -> None:
    if not returns:
        return
    agent.writer.add_scalar('train/episode_return', float(np.mean(returns)), agent.current_step)
    for value in returns:
        agent.episode_return_log.append((int(agent.current_step), float(value)))


class PPOAgent:
    """裁剪版 PPO。

    `rollout_steps` 是每条环境轨迹的长度。采完这一段就用 GAE 和 PPO-Clip 更新，
    不做跨 rollout 的回放。
    """

    def __init__(self, config, envs: EnvBase | None = None):
        self.config = config
        self.device = torch.device(str(getattr(config, 'device', 'cpu')))
        self.test_mode = bool(getattr(config, 'test_mode', False))
        torch.manual_seed(int(getattr(config, 'seed', 0) or 0))

        if envs is None:
            raise ValueError(f'{type(self).__name__} requires envs to read observation/action specs')
        self.envs = envs
        self.num_envs = int(envs.num_workers)
        if self.num_envs < 1:
            raise ValueError(f'num_envs must be positive, got {self.num_envs}')
        self.obs_shape = tuple(envs.observation_spec_unbatched['observation'].shape)
        self.action_dim = int(envs.action_spec_unbatched.shape[-1])
        self.rollout_steps = self._resolve_rollout_steps()

        self.obs_norm = RunningObsNorm(
            self.obs_shape,
            getattr(config, 'obsnorm_range', 10.0),
            enabled=bool(getattr(config, 'use_obsnorm', True)),
        ).to(self.device)
        self.learner = self._make_learner()
        self.policy = self.learner.actor
        self.collector_policy = TensorDictSequential(
            build_obs_norm_layer(self.obs_norm),
            self.policy,
        )
        self._collector: Collector | None = None
        self._collector_iter = None
        self.current_step = 0
        self.episode_return_log: list[tuple[int, float]] = []
        self._episode_return = np.zeros(self.num_envs, dtype=np.float64)

        log_dir = Path(str(config.log_dir)) / f'seed_{getattr(config, "seed", 0)}'
        log_dir.mkdir(parents=True, exist_ok=True)
        self.writer = SummaryWriter(log_dir=str(log_dir))
        self.model_dir_save = str(Path(str(config.model_dir)) / f'seed_{getattr(config, "seed", 0)}')

    def _resolve_rollout_steps(self) -> int:
        return read_int(self.config, 'rollout_steps', 128, minimum=1)

    def _make_learner(self):
        return PPOLearner(self.config, self.obs_shape, self.action_dim, self.device, obs_norm=self.obs_norm)

    def _build_collector(self) -> None:
        if self._collector is not None:
            return
        self._collector = Collector(
            self.envs,
            policy=self.collector_policy,
            frames_per_batch=self.rollout_steps * self.num_envs,
            total_frames=-1,
            device=self.device,
            storing_device=torch.device('cpu'),
            exploration_type=ExplorationType.RANDOM,
            auto_register_policy_transforms=False,
        )
        self._collector_iter = iter(self._collector)

    def train(self, vec_steps: int) -> dict[str, float]:
        """采集至少 vec_steps 个向量步。每采完一段 rollout 就更新一次。"""
        if self.test_mode:
            raise RuntimeError('train() is not allowed in test mode')
        vec_steps = int(vec_steps)
        if vec_steps <= 0:
            raise ValueError(f'vec_steps must be positive, got {vec_steps}')
        self._build_collector()
        info: dict[str, float] = {}
        collected = 0
        while collected < vec_steps:
            data = next(self._collector_iter)
            collected += int(data.batch_size[-1])
            self.current_step += int(data.batch_size.numel())
            self._record_episode_returns(data)
            info = self.learner.update(data)
            if not math.isfinite(info['Qloss']) or not math.isfinite(info['Ploss']):
                raise RuntimeError(f'non-finite PPO loss: {info}')
            for key, value in info.items():
                self.writer.add_scalar(f'train/{key}', value, self.current_step)
        return info

    def _record_episode_returns(self, data) -> None:
        reward = data['next', 'reward'].detach().cpu()
        terminated = data['next', 'terminated'].detach().cpu()
        truncated = data.get(('next', 'truncated'), default=None)
        truncated = torch.zeros_like(terminated) if truncated is None else truncated.detach().cpu()
        if reward.shape[0] != self.num_envs:
            raise RuntimeError(f'expected reward batch dim {self.num_envs}, got shape {tuple(reward.shape)}')
        reward = reward.reshape(self.num_envs, -1).numpy()
        done = (terminated | truncated).reshape(self.num_envs, -1).numpy().astype(bool)
        completed: list[float] = []
        for step in range(reward.shape[1]):
            self._episode_return += reward[:, step]
            finished = done[:, step]
            if not finished.any():
                continue
            completed.extend(float(value) for value in self._episode_return[finished])
            self._episode_return[finished] = 0.0
        log_episode_returns(self, completed)

    @torch.no_grad()
    def get_actions(self, observations: np.ndarray, test_mode: bool = False) -> dict[str, np.ndarray]:
        actions = sample_actions(
            self.policy,
            self.obs_norm,
            self.obs_shape,
            observations,
            deterministic=test_mode,
        )
        return {'actions': actions}

    def finish(self) -> None:
        if self._collector is not None:
            try:
                self._collector.shutdown()
            except Exception as exc:  # noqa: BLE001
                print(f'collector shutdown warning: {exc}')
            self._collector = None
            self._collector_iter = None
        if self.writer is not None:
            self.writer.flush()
            self.writer.close()
            self.writer = None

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
        self.policy.load_state_dict(checkpoint['policy'])
        self.obs_norm.load_state_dict(checkpoint['obs_norm'])
        self.learner.load_state_dict(checkpoint['learner'])
