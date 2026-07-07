"""
Реализация Deep Q-Network (DQN), адаптированная из cleanrl.

На основе: https://github.com/vwxyzjn/cleanrl/blob/master/cleanrl/dqn.py
"""

import os
import random
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import numpy as np
from typing import Dict, Tuple, Optional, Any
from collections import deque


class ReplayBuffer:
    """Буфер воспоминания опыта для хранения и выборочного отбора переходов."""

    def __init__(
        self,
        capacity: int,
        observation_shape: Tuple[int, ...],
        action_shape: Tuple[int, ...],
        device: torch.device,
    ):
        self.capacity = capacity
        self.device = device
        self.position = 0
        self.full = False

        self.observations = np.zeros((capacity, *observation_shape), dtype=np.float32)
        self.actions = np.zeros((capacity, *action_shape), dtype=np.int64)
        self.rewards = np.zeros((capacity,), dtype=np.float32)
        self.next_observations = np.zeros((capacity, *observation_shape), dtype=np.float32)
        self.dones = np.zeros((capacity,), dtype=np.float32)

    def add(
        self,
        obs: np.ndarray,
        action: np.ndarray,
        reward: float,
        next_obs: np.ndarray,
        done: float,
    ):
        """Добавить переход в буфер."""
        self.observations[self.position] = obs
        self.actions[self.position] = action
        self.rewards[self.position] = reward
        self.next_observations[self.position] = next_obs
        self.dones[self.position] = done

        self.position = (self.position + 1) % self.capacity
        self.full = self.full or self.position == 0

    def sample(self, batch_size: int):
        """Отбор пакета переходов из буфера."""
        max_idx = self.capacity if self.full else self.position
        indices = np.random.randint(0, max_idx, size=batch_size)

        return {
            "observations": torch.from_numpy(self.observations[indices]).to(self.device),
            "actions": torch.from_numpy(self.actions[indices]).to(self.device),
            "rewards": torch.from_numpy(self.rewards[indices]).to(self.device),
            "next_observations": torch.from_numpy(self.next_observations[indices]).to(self.device),
            "dones": torch.from_numpy(self.dones[indices]).to(self.device),
        }

    def __len__(self):
        return self.capacity if self.full else self.position


class QNetwork(nn.Module):
    """Нейронная сеть Q-значений для дискретных пространств действий."""

    def __init__(
        self,
        observation_dim: int,
        action_dim: int,
        hidden_dims: Tuple[int, ...] = (120, 84),
    ):
        super().__init__()
        layers = []
        prev_dim = observation_dim

        for hidden_dim in hidden_dims:
            layers.append(nn.Linear(prev_dim, hidden_dim))
            layers.append(nn.ReLU())
            prev_dim = hidden_dim

        layers.append(nn.Linear(prev_dim, action_dim))
        self.network = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.network(x)


class DuelingQNetwork(nn.Module):
    """Нейронная сеть Q-значений Dueling, которая разделяет потоки стоимости и преимущества."""

    def __init__(
        self,
        observation_dim: int,
        action_dim: int,
        hidden_dims: Tuple[int, ...] = (512,),
    ):
        super().__init__()
        prev_dim = observation_dim
        shared_layers = []

        # Общие слои
        for hidden_dim in hidden_dims:
            shared_layers.append(nn.Linear(prev_dim, hidden_dim))
            shared_layers.append(nn.ReLU())
            prev_dim = hidden_dim

        self.shared = nn.Sequential(*shared_layers)

        # Поток стоимости
        self.value_stream = nn.Sequential(
            nn.Linear(prev_dim, hidden_dims[-1]),
            nn.ReLU(),
            nn.Linear(hidden_dims[-1], 1),
        )

        # Поток преимущества
        self.advantage_stream = nn.Sequential(
            nn.Linear(prev_dim, hidden_dims[-1]),
            nn.ReLU(),
            nn.Linear(hidden_dims[-1], action_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        shared = self.shared(x)
        value = self.value_stream(shared)
        advantages = self.advantage_stream(shared)
        # Агрегация Dueling
        return value + (advantages - advantages.mean(dim=1, keepdim=True))


class DQN:
    """Агент Deep Q-Network."""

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
        dueling: bool = False,
        hidden_dims: Tuple[int, ...] = (120, 84),
    ):
        """
        Инициализация агента DQN.

        Args:
            observation_shape: Форма наблюдений (напр., (84,) для 1D или (4, 84, 84) для 2D)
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
            dueling: Использовать ли архитектуру dueling
            hidden_dims: Размеры скрытых слоев
        """
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.action_dim = action_dim
        self.gamma = gamma
        self.tau = tau
        self.batch_size = batch_size
        self.target_network_frequency = target_network_frequency
        self.start_epsilon = start_epsilon
        self.end_epsilon = end_epsilon
        self.exploration_fraction = exploration_fraction

        # Вычисляем плоскую размерность наблюдения
        self.observation_dim = int(np.prod(observation_shape))

        # Создаем сети
        if dueling:
            self.q_network = DuelingQNetwork(
                self.observation_dim, action_dim, hidden_dims
            ).to(self.device)
            self.target_network = DuelingQNetwork(
                self.observation_dim, action_dim, hidden_dims
            ).to(self.device)
        else:
            self.q_network = QNetwork(
                self.observation_dim, action_dim, hidden_dims
            ).to(self.device)
            self.target_network = QNetwork(
                self.observation_dim, action_dim, hidden_dims
            ).to(self.device)

        self.target_network.load_state_dict(self.q_network.state_dict())

        # Оптимизатор
        self.optimizer = optim.Adam(self.q_network.parameters(), lr=learning_rate)

        # Буфер воспроизведения
        self.replay_buffer = ReplayBuffer(
            capacity=buffer_size,
            observation_shape=observation_shape,
            action_shape=(1,),
            device=self.device,
        )

        self.global_step = 0

    def select_action(self, obs: np.ndarray, training: bool = True) -> int:
        """
        Выбрать действие, используя epsilon-greedy политику.

        Args:
            obs: Текущее наблюдение
            training: Обучаются ли (использует исследование)

        Returns:
            Выбранное действие
        """
        if training:
            epsilon = self._linear_schedule(self.global_step)
            if random.random() < epsilon:
                return random.randint(0, self.action_dim - 1)

        with torch.no_grad():
            obs_tensor = torch.from_numpy(obs).float().unsqueeze(0).to(self.device)
            obs_tensor = obs_tensor.flatten(1)  # Развернуть все размеры кроме батча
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
        self.replay_buffer.add(
            obs, np.array([action]), reward, next_obs, float(done)
        )

    def train_step(self) -> Dict[str, float]:
        """
        Выполнить один шаг обучения.

        Returns:
            Словарь с метриками обучения
        """
        if len(self.replay_buffer) < self.batch_size:
            return {}

        # Отбор пакета
        batch = self.replay_buffer.sample(self.batch_size)
        obs = batch["observations"].flatten(1)
        actions = batch["actions"].long()
        rewards = batch["rewards"]
        next_obs = batch["next_observations"].flatten(1)
        dones = batch["dones"]

        # Вычисляем цель TD
        with torch.no_grad():
            target_max, _ = self.target_network(next_obs).max(dim=1)
            td_target = rewards + self.gamma * target_max * (1 - dones)

        # Вычисляем Q-значения
        q_values = self.q_network(obs).gather(1, actions).squeeze()
        loss = F.mse_loss(td_target, q_values)

        # Оптимизируем
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()

        # Мягкое обновление целевой сети
        if self.global_step % self.target_network_frequency == 0:
            self._update_target_network()

        self.global_step += 1

        return {
            "loss": loss.item(),
            "q_mean": q_values.mean().item(),
            "td_target_mean": td_target.mean().item(),
        }

    def _linear_schedule(self, step: int) -> float:
        """Линейное расписание epsilon."""
        total_steps = self.exploration_fraction * 1000000  # Предполагаем 1M всего шагов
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
