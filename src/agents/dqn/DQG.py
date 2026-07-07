"""
Варианты распределительного DQN: C51 (Категорический DQN) и передовые алгоритмы.

Эти реализации предоставляют распределительные оценки стоимости вместо
точечных оценок, что приводит к лучшей производительности и более стабильному обучению.

На основе:
- C51: https://github.com/vwxyzjn/cleanrl/blob/master/cleanrl/c51.py
"""

import os
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import numpy as np
import random
from typing import Dict, Tuple, Optional
from .DQN import ReplayBuffer


class C51QNetwork(nn.Module):
    """Категорическая сеть DQN (C51), обучающаяся распределению Q-значений."""

    def __init__(
        self,
        observation_dim: int,
        action_dim: int,
        n_atoms: int = 51,
        v_min: float = -10.0,
        v_max: float = 10.0,
        hidden_dims: Tuple[int, ...] = (120, 84),
    ):
        """
        Инициализация сети C51.

        Args:
            observation_dim: Размерность наблюдений
            action_dim: Количество дискретных действий
            n_atoms: Количество атомов для распределения
            v_min: Минимальное значение в поддержке
            v_max: Максимальное значение в поддержке
            hidden_dims: Размеры скрытых слоев
        """
        super().__init__()
        self.action_dim = action_dim
        self.n_atoms = n_atoms

        # Регистрируем атомы как буфер
        self.register_buffer(
            "atoms", torch.linspace(v_min, v_max, steps=n_atoms)
        )
        self.register_buffer(
            "delta_z", torch.tensor((v_max - v_min) / (n_atoms - 1))
        )

        # Пстроим слои искаваяния признаков
        layers = []
        prev_dim = observation_dim
        for hidden_dim in hidden_dims:
            layers.append(nn.Linear(prev_dim, hidden_dim))
            layers.append(nn.ReLU())
            prev_dim = hidden_dim

        self.features = nn.Sequential(*layers)

        # Выходной слой: action_dim * n_atoms
        self.fc_out = nn.Linear(prev_dim, action_dim * n_atoms)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Повторный пропуск возвращает как Q-значения, так и распределения вероятностей.

        Returns:
            q_values: Ожидаемые Q-значения для каждого действия
            pmfs: Функции массы вероятностей для каждого действия
        """
        features = self.features(x)
        logits = self.fc_out(features)

        # Преобразуем в (batch_size, action_dim, n_atoms)
        logits = logits.reshape(-1, self.action_dim, self.n_atoms)

        # Преобразуем логиты в вероятности
        pmfs = F.softmax(logits, dim=2)

        # Вычисляем Q-значения как математическое ожидание
        q_values = (pmfs * self.atoms).sum(2)

        return q_values, pmfs

    def get_action(
        self, x: torch.Tensor, action: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Получить действие и соответствующую функцию массы вероятностей.

        Args:
            x: Наблюдения
            action: Опциональное конкретное действие для получения ФМВ

        Returns:
            action: Выбранные действия (или входные, если они предоставлены)
            pmf: Функция массы вероятностей для выбранных действий
        """
        q_values, pmfs = self.forward(x)

        if action is None:
            action = torch.argmax(q_values, 1)

        # Получаем ФМВ для выбранных действий
        batch_idx = torch.arange(len(x))
        selected_pmf = pmfs[batch_idx, action]

        return action, selected_pmf


class C51DQN:
    """Категорический DQN (C51) Агент - распределительное усиленное обучение."""

    def __init__(
        self,
        observation_shape: Tuple[int, ...],
        action_dim: int,
        learning_rate: float = 2.5e-4,
        gamma: float = 0.99,
        buffer_size: int = 10000,
        batch_size: int = 128,
        target_network_frequency: int = 500,
        start_epsilon: float = 1.0,
        end_epsilon: float = 0.05,
        exploration_fraction: float = 0.5,
        device: Optional[torch.device] = None,
        n_atoms: int = 51,
        v_min: float = -10.0,
        v_max: float = 10.0,
        hidden_dims: Tuple[int, ...] = (120, 84),
    ):
        """
        Инициализация агента C51 DQN.

        Args:
            observation_shape: Форма наблюдений
            action_dim: Количество дискретных действий
            learning_rate: Скорость обучения оптимизатора
            gamma: Коэффициент дисконтирования
            buffer_size: Размер буфера воспроизведения
            batch_size: Размер пакета для обучения
            target_network_frequency: Частота обновления целевой сети
            start_epsilon: Начальная скорость исследования
            end_epsilon: Конечная скорость исследования
            exploration_fraction: Доля шагов для затухания epsilon
            device: Устройство torch
            n_atoms: Количество атомов для распределения
            v_min: Минимальное значение поддержки
            v_max: Максимальное значение поддержки
            hidden_dims: Размеры скрытых слоев
        """
        self.device = device or torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )
        self.action_dim = action_dim
        self.gamma = gamma
        self.batch_size = batch_size
        self.target_network_frequency = target_network_frequency
        self.start_epsilon = start_epsilon
        self.end_epsilon = end_epsilon
        self.exploration_fraction = exploration_fraction
        self.n_atoms = n_atoms
        self.v_min = v_min
        self.v_max = v_max

        self.observation_dim = int(np.prod(observation_shape))

        # Создаем сети
        self.q_network = C51QNetwork(
            self.observation_dim,
            action_dim,
            n_atoms=n_atoms,
            v_min=v_min,
            v_max=v_max,
            hidden_dims=hidden_dims,
        ).to(self.device)

        self.target_network = C51QNetwork(
            self.observation_dim,
            action_dim,
            n_atoms=n_atoms,
            v_min=v_min,
            v_max=v_max,
            hidden_dims=hidden_dims,
        ).to(self.device)

        self.target_network.load_state_dict(self.q_network.state_dict())

        self.optimizer = optim.Adam(
            self.q_network.parameters(),
            lr=learning_rate,
            eps=0.01 / batch_size,
        )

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
            if random.random() < epsilon:
                return random.randint(0, self.action_dim - 1)

        with torch.no_grad():
            obs_tensor = torch.from_numpy(obs).float().unsqueeze(0).to(self.device)
            obs_tensor = obs_tensor.flatten(1)
            q_values, _ = self.q_network(obs_tensor)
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
        """Выполнить один шаг обучения с алгоритмом C51."""
        if len(self.replay_buffer) < self.batch_size:
            return {}

        batch = self.replay_buffer.sample(self.batch_size)
        obs = batch["observations"].flatten(1)
        actions = batch["actions"].long().squeeze()
        rewards = batch["rewards"]
        next_obs = batch["next_observations"].flatten(1)
        dones = batch["dones"]

        with torch.no_grad():
            # Получаем следующие Q-значения и ФМВ
            next_q_values, next_pmfs = self.target_network(next_obs)
            next_actions = torch.argmax(next_q_values, dim=1)

            # Получаем ФМВ для жадных действий
            batch_idx = torch.arange(len(obs))
            next_pmf = next_pmfs[batch_idx, next_actions]

            # Вычисляем целевое распределение
            next_atoms = rewards.unsqueeze(1) + self.gamma * self.target_network.atoms.unsqueeze(
                0
            ) * (1 - dones.unsqueeze(1))

            # Ограничиваем атомы поддержкой
            next_atoms = next_atoms.clamp(self.v_min, self.v_max)

            # Проекциюем распределение
            b = (next_atoms - self.v_min) / self.target_network.delta_z
            l = b.floor().clamp(0, self.n_atoms - 1).long()
            u = b.ceil().clamp(0, self.n_atoms - 1).long()

            d_m_l = (u.float() + (l == u).float() - b) * next_pmf
            d_m_u = (b - l.float()) * next_pmf

            target_pmf = torch.zeros_like(next_pmf)
            for i in range(len(obs)):
                target_pmf[i].index_add_(0, l[i], d_m_l[i])
                target_pmf[i].index_add_(0, u[i], d_m_u[i])

        # Получаем текущие ФМВ
        _, pmfs = self.q_network(obs)
        batch_idx = torch.arange(len(obs))
        old_pmf = pmfs[batch_idx, actions]

        # Вычисляем потерю (кросс-энтропия)
        loss = -(target_pmf * old_pmf.clamp(min=1e-5, max=1 - 1e-5).log()).sum(-1).mean()

        # Оптимизируем
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()

        # Обновляем целевую сеть
        if self.global_step % self.target_network_frequency == 0:
            self.target_network.load_state_dict(self.q_network.state_dict())

        self.global_step += 1

        # Вычисляем Q-значения для логирования
        with torch.no_grad():
            q_values, _ = self.q_network(obs)
            mean_q = q_values.mean().item()

        return {
            "loss": loss.item(),
            "q_mean": mean_q,
        }

    def _linear_schedule(self, step: int) -> float:
        """Линейное расписание epsilon."""
        total_steps = self.exploration_fraction * 1000000
        slope = (self.end_epsilon - self.start_epsilon) / total_steps
        return max(slope * step + self.start_epsilon, self.end_epsilon)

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
