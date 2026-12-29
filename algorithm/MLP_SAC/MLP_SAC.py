from __future__ import annotations

import math
import os
from collections.abc import Iterator
from pathlib import Path

import numpy as np
import torch
from tensordict import TensorDict, TensorDictBase
from tensordict.nn import TensorDictSequential
from torch import nn
from torch.utils.tensorboard import SummaryWriter
from torchrl.collectors import Collector
from torchrl.envs import EnvBase
from torchrl.envs.utils import ExplorationType, set_exploration_type
from torchrl.objectives import SACLoss, SoftUpdate

from .utils import (
    OBS_NORMED_KEY,
    HistoryFrameReplay,
    RunningObsNorm,
    _require_tensor,
    build_actor,
    build_obs_norm_layer,
    build_qvalue,
)

LOSS_FUNCTION = "smooth_l1"


def resolve_target_entropy(config, action_dim: int) -> float:
    if not hasattr(config, "target_entropy"):
        return -float(action_dim)
    return float(config.target_entropy)


class SACLearner:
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
        self.use_grad_clip = bool(getattr(config, "use_grad_clip", False))
        self.grad_clip_norm = float(getattr(config, "grad_clip_norm", 0.5))

        self.actor = build_actor(obs_shape, action_dim, config, device)
        self.loss_module = SACLoss(
            actor_network=self.actor,
            qvalue_network=build_qvalue(obs_shape, action_dim, config, device),
            num_qvalue_nets=2,
            loss_function=LOSS_FUNCTION,
            alpha_init=float(config.alpha),
            fixed_alpha=not self.use_automatic_entropy_tuning,
            target_entropy=resolve_target_entropy(config, action_dim),
            delay_actor=False,
            delay_qvalue=True,
        )
        self.loss_module.make_value_estimator(gamma=float(config.gamma))
        self.target_updater = SoftUpdate(self.loss_module, tau=float(config.tau))

        self.optimizer = {
            "actor": torch.optim.Adam(
                self.loss_module.actor_network_params.flatten_keys().values(),
                lr=float(config.learning_rate_actor),
            ),
            "critic": torch.optim.Adam(
                self.loss_module.qvalue_network_params.flatten_keys().values(),
                lr=float(config.learning_rate_critic),
            ),
        }
        if self.use_automatic_entropy_tuning:
            alpha_lr = float(
                getattr(config, "learning_rate_alpha", config.learning_rate_actor)
            )
            self.optimizer["alpha"] = torch.optim.Adam(
                [self.loss_module.log_alpha], lr=alpha_lr
            )

    def _normalize_batch(self, batch: TensorDict) -> TensorDict:
        if self.obs_norm is None:
            return batch
        batch[OBS_NORMED_KEY] = self.obs_norm.normalize(
            _require_tensor(batch["observation"], "observation")
        )
        batch["next", OBS_NORMED_KEY] = self.obs_norm.normalize(
            _require_tensor(batch["next", "observation"], "next observation")
        )
        return batch

    def _require_finite_losses(self, out) -> None:
        checks = {
            "Qloss": out["loss_qvalue"],
            "Ploss": out["loss_actor"],
            "entropy": out["entropy"],
        }
        if self.use_automatic_entropy_tuning:
            checks["alpha"] = out["alpha"]
        for key, tensor in checks.items():
            value = float(tensor.detach())
            if not math.isfinite(value):
                raise RuntimeError(f"non-finite {key}: {value}")

    def update(self, batch, *, update_actor: bool = True) -> dict[str, float]:
        batch = self._normalize_batch(batch.to(self.device))
        out = self.loss_module(batch)
        # 先拦住非有限损失，避免把 inf/nan 写进网络。
        self._require_finite_losses(out)

        if update_actor:
            self.optimizer["actor"].zero_grad()
            out["loss_actor"].backward()
            if self.use_grad_clip:
                nn.utils.clip_grad_norm_(
                    self.loss_module.actor_network_params.flatten_keys().values(),
                    self.grad_clip_norm,
                )
            self.optimizer["actor"].step()
            if self.use_automatic_entropy_tuning:
                self.optimizer["alpha"].zero_grad()
                out["loss_alpha"].backward()
                self.optimizer["alpha"].step()

        self.optimizer["critic"].zero_grad()
        out["loss_qvalue"].backward()
        if self.use_grad_clip:
            nn.utils.clip_grad_norm_(
                self.loss_module.qvalue_network_params.flatten_keys().values(),
                self.grad_clip_norm,
            )
        self.optimizer["critic"].step()

        self.target_updater.step()

        info = {
            "Qloss": float(out["loss_qvalue"].detach()),
            "Ploss": float(out["loss_actor"].detach()),
            "entropy": float(out["entropy"].detach()),
        }
        if self.use_automatic_entropy_tuning:
            info["alpha"] = float(out["alpha"].detach())
        return info

    def state_dict(self) -> dict:
        return {
            "loss_module": self.loss_module.state_dict(),
            "optimizers": {
                name: opt.state_dict() for name, opt in self.optimizer.items()
            },
        }

    def load_state_dict(self, state: dict) -> None:
        self.loss_module.load_state_dict(state["loss_module"], strict=True)
        for name, opt_state in state.get("optimizers", {}).items():
            if name in self.optimizer:
                self.optimizer[name].load_state_dict(opt_state)


class _CollectionPolicy(torch.nn.Module):
    def __init__(self, agent: SACAgent):
        super().__init__()
        self.agent = agent

    def forward(self, tensordict: TensorDict) -> TensorDict:
        start_training = int(getattr(self.agent.config, "start_training", 0))
        if self.agent.current_step < start_training:
            shape = (*tensordict.batch_size, self.agent.action_dim)
            action = torch.empty(
                shape, device=tensordict.device, dtype=torch.float32
            ).uniform_(-1.0, 1.0)
            tensordict.set("action", action)
            return tensordict
        return self.agent.collector_policy(tensordict)


def _actor_update_interval(config) -> int:
    value = getattr(config, "actor_update_interval", 1)
    return int(value)


class SACAgent:
    def __init__(self, config, envs: EnvBase | None = None):
        self.config = config
        self.device = torch.device(str(config.device))
        self.test_mode = bool(getattr(config, "test_mode", False))

        torch.manual_seed(int(getattr(config, "seed", 0) or 0))

        if envs is None:
            raise ValueError("SACAgent requires envs to read observation/action specs")
        self.envs = envs
        self.num_envs = int(envs.numel())
        self.obs_shape = tuple(envs.observation_spec_unbatched["observation"].shape)
        self.action_dim = int(envs.action_spec_unbatched.shape[-1])

        self.obs_norm = RunningObsNorm(
            self.obs_shape,
            getattr(config, "obsnorm_range", 10.0),
            enabled=bool(getattr(config, "use_obsnorm", True)),
        ).to(self.device)

        self.learner = SACLearner(
            self.config,
            self.obs_shape,
            self.action_dim,
            self.device,
            obs_norm=self.obs_norm,
        )
        self.policy = self.learner.actor
        self.collector_policy = TensorDictSequential(
            [
                build_obs_norm_layer(self.obs_norm),
                self.policy,
            ]
        )

        self.replay_buffer = HistoryFrameReplay(
            capacity=int(config.buffer_size),
            batch_size=int(config.batch_size),
            history_length=int(self.obs_shape[0]),
            obs_dim=int(self.obs_shape[-1]),
        )
        self._collector: Collector | None = None
        self._collector_iter: Iterator[TensorDictBase] | None = None
        self.current_step = 0
        self._vec_steps = 0
        self._episode_return = np.zeros(self.num_envs, dtype=np.float64)
        self.episode_return_log: list[tuple[int, float]] = []

        log_dir = Path(str(config.log_dir)) / f"seed_{getattr(config, 'seed', 0)}"
        log_dir.mkdir(parents=True, exist_ok=True)
        self.writer = SummaryWriter(log_dir=str(log_dir))
        self.model_dir_save = str(
            Path(str(config.model_dir)) / f"seed_{getattr(config, 'seed', 0)}"
        )

    def _build_collector(self) -> None:
        if self._collector is not None:
            return
        self._collector = Collector(
            self.envs,
            policy=_CollectionPolicy(self),
            frames_per_batch=self.num_envs,
            total_frames=-1,
            device=self.device,
            storing_device=torch.device("cpu"),
            auto_register_policy_transforms=False,
            trust_policy=True,
        )
        self._collector_iter = iter(self._collector)

    def train(self, vec_steps: int) -> dict[str, float]:
        if self.test_mode:
            raise RuntimeError("train() is not allowed in test mode")
        self._build_collector()

        training_frequency = int(getattr(self.config, "training_frequency", 1))
        n_epochs = int(getattr(self.config, "n_epochs", 1))
        start_training = int(getattr(self.config, "start_training", 0))
        actor_update_interval = _actor_update_interval(self.config)
        info: dict[str, float] = {}
        collected_vec_steps = 0
        critic_updates = 0

        while collected_vec_steps < vec_steps:
            collector_iter = self._collector_iter
            if collector_iter is None:
                raise RuntimeError("collector is not initialized")
            data = next(collector_iter)
            if not isinstance(data, TensorDict):
                raise TypeError(
                    f"collector batch must be a TensorDict, got {type(data).__name__}"
                )
            collected_vec_steps += 1
            self.current_step += data.numel()
            self._vec_steps += 1
            self._record_episode_returns(data)

            self.obs_norm.update(_require_tensor(data["observation"], "observation"))
            self.replay_buffer.extend(data)

            if (
                self.current_step >= start_training
                and self._vec_steps % training_frequency == 0
            ):
                for _ in range(n_epochs):
                    sample = self.replay_buffer.sample()
                    update_actor = critic_updates % actor_update_interval == 0
                    try:
                        info = self.learner.update(sample, update_actor=update_actor)
                    except RuntimeError as exc:
                        if str(exc).startswith("non-finite "):
                            raise RuntimeError(
                                f"{exc} at step {self.current_step}"
                            ) from exc
                        raise
                    critic_updates += 1
                    for key, value in info.items():
                        self.writer.add_scalar(f"train/{key}", value, self.current_step)
        return info

    def _record_episode_returns(self, data) -> None:
        nxt = data["next"]
        reward = np.asarray(
            nxt["reward"].detach().cpu().reshape(self.num_envs, -1)[:, 0],
            dtype=np.float64,
        )
        terminated = nxt["terminated"].reshape(self.num_envs, -1)[:, 0]
        truncated = nxt["truncated"].reshape(self.num_envs, -1)[:, 0]
        done = np.asarray((terminated | truncated).detach().cpu(), dtype=bool)
        self._episode_return += reward
        if not done.any():
            return
        completed = self._episode_return[done]
        self.writer.add_scalar(
            "train/episode_return", float(completed.mean()), self.current_step
        )
        for value in completed:
            self.episode_return_log.append((int(self.current_step), float(value)))
        self._episode_return[done] = 0.0

    @torch.no_grad()
    def get_actions(
        self, observations: np.ndarray, test_mode: bool = False
    ) -> dict[str, np.ndarray]:
        obs = torch.as_tensor(
            np.asarray(observations, dtype=np.float32), device=torch.device("cpu")
        )
        single = obs.ndim == len(self.obs_shape)
        if single:
            obs = obs.unsqueeze(0)
        obs_normed = self.obs_norm.normalize(obs.to(self.device))
        td = TensorDict(
            {OBS_NORMED_KEY: obs_normed},
            batch_size=[obs_normed.shape[0]],
            device=obs_normed.device,
        )
        if test_mode:
            with set_exploration_type(ExplorationType.DETERMINISTIC):
                td = self.policy(td)
        else:
            td = self.policy(td)
        return {"actions": td["action"].detach().cpu().numpy()}

    def finish(self) -> None:
        if self._collector is not None:
            try:
                self._collector.shutdown()
            except Exception as exc:  # noqa: BLE001
                print(f"collector shutdown warning: {exc}")
            self._collector = None
            self._collector_iter = None
        self.writer.flush()
        self.writer.close()

    def save_model(self, name: str, model_path: str | None = None) -> None:
        save_dir = model_path or self.model_dir_save
        os.makedirs(save_dir, exist_ok=True)
        checkpoint = {
            "policy": self.policy.state_dict(),
            "obs_norm": self.obs_norm.state_dict(),
            "learner": self.learner.state_dict(),
        }
        torch.save(checkpoint, os.path.join(save_dir, name))

    def load_model(self, path: str, model: str | None = None) -> None:
        checkpoint_path = Path(path) if model is None else Path(path) / model
        if not checkpoint_path.is_file():
            raise FileNotFoundError(f"checkpoint not found: {checkpoint_path}")
        checkpoint = torch.load(
            checkpoint_path, map_location=self.device, weights_only=False
        )
        self.policy.load_state_dict(checkpoint["policy"])
        self.obs_norm.load_state_dict(checkpoint["obs_norm"])
        self.learner.load_state_dict(checkpoint["learner"])


__all__ = ["SACAgent"]
