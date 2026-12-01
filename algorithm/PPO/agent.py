"""同步 PPO。所有环境走完同一段 rollout，再一起更新。"""

from __future__ import annotations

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

from .learner import PPOLearner
from .networks import read_int
from .policy import OBS_NORMED_KEY, RunningObsNorm, build_obs_norm_layer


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
            getattr(config, 'obsnorm_range', 5.0),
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
