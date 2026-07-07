"""
Варианты DQN: Double DQN, Dueling DQN и Double Dueling DQN.

Double DQN (DDQN) снижает переоценку Q-значений, используя онлайн-сеть
для выбора действий и целевую сеть для их оценки.
"""

import os
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Dict, Tuple, Optional
from .DQN import ReplayBuffer, QNetwork, DuelingQNetwork


class DoubleDQN:
    """Double Deep Q-Network (DDQN) - устраняет переоценку Q-значений."""

    def __init__(
        self,
        observation_shape: Tuple[int, ...],
        action_dim: int,
        learning_rate: float = 2.5e-4,
        gamma: float = 0.99,
        tau: float = 1.0,
        buffer_size: int = 10000,
        batch_size: int = 128,
        target_network_frequency: int = 500,
        start_epsilon: float = 1.0,
        end_epsilon: float = 0.05,
        exploration_fraction: float = 0.5,
        device: Optional[torch.device] = None,
        hidden_dims: Tuple[int, ...] = (120, 84),
    ):
        """
        Инициализация агента Double DQN.

        Args:
            observation_shape: Форма наблюдений
            action_dim: Количество дискретных действий
            learning_rate: Скорость обучения оптимизатора
            gamma: Коэффициент дисконтирования
            tau: Коэффициент мягкого обновления целевой сети
            buffer_size: Размер буфера воспроизведения
            batch_size: Размер пакета для обучения
            target_network_frequency: Частота обновления целевой сети
            start_epsilon: Начальная скорость исследования
            end_epsilon: Конечная скорость исследования
            exploration_fraction: Доля шагов для затухания epsilon
            device: Устройство torch
            hidden_dims: Размеры скрытых слоев
        """
        import torch.optim as optim
        import random

        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.action_dim = action_dim
        self.gamma = gamma
        self.tau = tau
        self.batch_size = batch_size
        self.target_network_frequency = target_network_frequency
        self.start_epsilon = start_epsilon
        self.end_epsilon = end_epsilon
        self.exploration_fraction = exploration_fraction
        self.random = random

        self.observation_dim = int(np.prod(observation_shape))

        # Создаем сети
        self.q_network = QNetwork(self.observation_dim, action_dim, hidden_dims).to(
            self.device
        )
        self.target_network = QNetwork(self.observation_dim, action_dim, hidden_dims).to(
            self.device
        )
        self.target_network.load_state_dict(self.q_network.state_dict())

        self.optimizer = optim.Adam(self.q_network.parameters(), lr=learning_rate)
        self.replay_buffer = ReplayBuffer(
            capacity=buffer_size,
            observation_shape=observation_shape,
            action_shape=(1,),
            device=self.device,
        )

        self.global_step = 0

    def select_action(self, obs: np.ndarray, training: bool = True) -> int:
        """Выбрать действие, используя epsilon-greedy политику."""
        if training:
            epsilon = self._linear_schedule(self.global_step)
            if self.random.random() < epsilon:
                return self.random.randint(0, self.action_dim - 1)

        with torch.no_grad():
            obs_tensor = torch.from_numpy(obs).float().unsqueeze(0).to(self.device)
            obs_tensor = obs_tensor.flatten(1)
            q_values = self.q_network(obs_tensor)
            action = torch.argmax(q_values, dim=1).item()
        return action

    def store_transition(
        self,
        obs: np.ndarray,
        action: int,
        reward: float,
        next_obs: np.ndarray,
        done: bool,
    ):
        """Сохранить переход в буфер воспроизведения."""
        self.replay_buffer.add(obs, np.array([action]), reward, next_obs, float(done))

    def train_step(self) -> Dict[str, float]:
        """Выполнить один шаг обучения с двойным Q-обучением."""
        if len(self.replay_buffer) < self.batch_size:
            return {}

        batch = self.replay_buffer.sample(self.batch_size)
        obs = batch["observations"].flatten(1)
        actions = batch["actions"].long()
        rewards = batch["rewards"]
        next_obs = batch["next_observations"].flatten(1)
        dones = batch["dones"]

        # Двойное Q-обучение: используем онлайн-сеть для выбора действий
        with torch.no_grad():
            next_actions = torch.argmax(self.q_network(next_obs), dim=1)
            target_q_values = self.target_network(next_obs).gather(1, next_actions.unsqueeze(1)).squeeze(1)
            td_target = rewards + self.gamma * target_q_values * (1 - dones)

        q_values = self.q_network(obs).gather(1, actions).squeeze()
        loss = F.mse_loss(td_target, q_values)

        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()

        if self.global_step % self.target_network_frequency == 0:
            self._update_target_network()

        self.global_step += 1

        return {
            "loss": loss.item(),
            "q_mean": q_values.mean().item(),
        }

    def _linear_schedule(self, step: int) -> float:
        """Линейное расписание epsilon."""
        total_steps = self.exploration_fraction * 1000000
        slope = (self.end_epsilon - self.start_epsilon) / total_steps
        return max(slope * step + self.start_epsilon, self.end_epsilon)

    def _update_target_network(self):
        """Мягкое обновление целевой сети."""
        for target_param, param in zip(
            self.target_network.parameters(), self.q_network.parameters()
        ):
            target_param.data.copy_(
                self.tau * param.data + (1.0 - self.tau) * target_param.data
            )

    def save(self, path: str):
        """Сохранить контрольную точку модели."""
        os.makedirs(os.path.dirname(path), exist_ok=True)
        torch.save(
            {
                "q_network": self.q_network.state_dict(),
                "target_network": self.target_network.state_dict(),
                "optimizer": self.optimizer.state_dict(),
                "global_step": self.global_step,
            },
            path,
        )

    def load(self, path: str):
        """Загрузить контрольную точку модели."""
        checkpoint = torch.load(path, map_location=self.device)
        self.q_network.load_state_dict(checkpoint["q_network"])
        self.target_network.load_state_dict(checkpoint["target_network"])
        self.optimizer.load_state_dict(checkpoint["optimizer"])
        self.global_step = checkpoint["global_step"]


class DuelingDoubleDQN:
    """Объединяет архитектуры Dueling и Double DQN для улучшенного обучения."""

    def __init__(
        self,
        observation_shape: Tuple[int, ...],
        action_dim: int,
        learning_rate: float = 2.5e-4,
        gamma: float = 0.99,
        tau: float = 1.0,
        buffer_size: int = 10000,
        batch_size: int = 128,
        target_network_frequency: int = 500,
        start_epsilon: float = 1.0,
        end_epsilon: float = 0.05,
        exploration_fraction: float = 0.5,
        device: Optional[torch.device] = None,
        hidden_dims: Tuple[int, ...] = (512,),
    ):
        import torch.optim as optim
        import random

        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.action_dim = action_dim
        self.gamma = gamma
        self.tau = tau
        self.batch_size = batch_size
        self.target_network_frequency = target_network_frequency
        self.start_epsilon = start_epsilon
        self.end_epsilon = end_epsilon
        self.exploration_fraction = exploration_fraction
        self.random = random

        self.observation_dim = int(np.prod(observation_shape))

        self.q_network = DuelingQNetwork(self.observation_dim, action_dim, hidden_dims).to(
            self.device
        )
        self.target_network = DuelingQNetwork(self.observation_dim, action_dim, hidden_dims).to(
            self.device
        )
        self.target_network.load_state_dict(self.q_network.state_dict())

        self.optimizer = optim.Adam(self.q_network.parameters(), lr=learning_rate)
        self.replay_buffer = ReplayBuffer(
            capacity=buffer_size,
            observation_shape=observation_shape,
            action_shape=(1,),
            device=self.device,
        )

        self.global_step = 0

    def select_action(self, obs: np.ndarray, training: bool = True) -> int:
        if training:
            epsilon = self._linear_schedule(self.global_step)
            if self.random.random() < epsilon:
                return self.random.randint(0, self.action_dim - 1)

        with torch.no_grad():
            obs_tensor = torch.from_numpy(obs).float().unsqueeze(0).to(self.device)
            obs_tensor = obs_tensor.flatten(1)
            q_values = self.q_network(obs_tensor)
            action = torch.argmax(q_values, dim=1).item()
        return action

    def store_transition(
        self,
        obs: np.ndarray,
        action: int,
        reward: float,
        next_obs: np.ndarray,
        done: bool,
    ):
        self.replay_buffer.add(obs, np.array([action]), reward, next_obs, float(done))

    def train_step(self) -> Dict[str, float]:
        if len(self.replay_buffer) < self.batch_size:
            return {}

        batch = self.replay_buffer.sample(self.batch_size)
        obs = batch["observations"].flatten(1)
        actions = batch["actions"].long()
        rewards = batch["rewards"]
        next_obs = batch["next_observations"].flatten(1)
        dones = batch["dones"]

        with torch.no_grad():
            next_q_values = self.q_network(next_obs)
            next_actions = torch.argmax(next_q_values, dim=1)
            target_q_values = self.target_network(next_obs).gather(1, next_actions.unsqueeze(1)).squeeze(1)
            td_target = rewards + self.gamma * target_q_values * (1 - dones)

        q_values = self.q_network(obs).gather(1, actions).squeeze()
        loss = F.mse_loss(td_target, q_values)

        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()

        if self.global_step % self.target_network_frequency == 0:
            self._update_target_network()

        self.global_step += 1

        return {
            "loss": loss.item(),
            "q_mean": q_values.mean().item(),
        }

    def _linear_schedule(self, step: int) -> float:
        total_steps = self.exploration_fraction * 1000000
        slope = (self.end_epsilon - self.start_epsilon) / total_steps
        return max(slope * step + self.start_epsilon, self.end_epsilon)

    def _update_target_network(self):
        for target_param, param in zip(
            self.target_network.parameters(), self.q_network.parameters()
        ):
            target_param.data.copy_(
                self.tau * param.data + (1.0 - self.tau) * target_param.data
            )

    def save(self, path: str):
        torch.save(
            {
                "q_network": self.q_network.state_dict(),
                "target_network": self.target_network.state_dict(),
                "optimizer": self.optimizer.state_dict(),
                "global_step": self.global_step,
            },
            path,
        )

    def load(self, path: str):
        checkpoint = torch.load(path, map_location=self.device)
        self.q_network.load_state_dict(checkpoint["q_network"])
        self.target_network.load_state_dict(checkpoint["target_network"])
        self.optimizer.load_state_dict(checkpoint["optimizer"])
        self.global_step = checkpoint["global_step"]
