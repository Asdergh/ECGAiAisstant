"""
Примеры использования агентов DQN с данными ЭКГ.

Этот модуль демонстрирует, как использовать различные варианты DQN для задач анализа ЭКГ.
"""

import sys
from pathlib import Path

import numpy as np
import torch

ROOT_DIR = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT_DIR / "src"))

from agents import DQN, DoubleDQN, DuelingDoubleDQN, C51DQN


def example_basic_dqn():
    """Пример: Обучение базовому агенту DQN."""
    # Параметры окружения
    obs_shape = (200,)  # 1D сигнал ЭКГ
    action_dim = 5  # Количество классов аномалий ЭКГ
    
    # Создаем агент
    agent = DQN(
        observation_shape=obs_shape,
        action_dim=action_dim,
        learning_rate=2.5e-4,
        gamma=0.99,
        buffer_size=10000,
        batch_size=32,
    )
    
    # Имитируем цикл обучения
    for episode in range(100):
        obs = np.random.randn(*obs_shape).astype(np.float32)
        
        # Выбираем действие
        action = agent.select_action(obs, training=True)
        
        # Имитируем переход
        next_obs = np.random.randn(*obs_shape).astype(np.float32)
        reward = np.random.randn()
        done = np.random.random() < 0.1
        
        # Сохраняем и обучаем
        agent.store_transition(obs, action, reward, next_obs, done)
        metrics = agent.train_step()
        
        if episode % 10 == 0:
            print(f"Episode {episode}: {metrics}")
    
    # Сохраняем модель
    agent.save("models/dqn_checkpoint.pt")


def example_double_dqn():
    """Пример: Обучение с использованием Double DQN (снижение переоценки)."""
    obs_shape = (200,)
    action_dim = 5
    
    agent = DoubleDQN(
        observation_shape=obs_shape,
        action_dim=action_dim,
        learning_rate=2.5e-4,
        gamma=0.99,
        batch_size=32,
    )
    
    # Цикл обучения (как выше)
    for episode in range(100):
        obs = np.random.randn(*obs_shape).astype(np.float32)
        action = agent.select_action(obs, training=True)
        next_obs = np.random.randn(*obs_shape).astype(np.float32)
        reward = np.random.randn()
        done = np.random.random() < 0.1
        
        agent.store_transition(obs, action, reward, next_obs, done)
        metrics = agent.train_step()
        
        if episode % 10 == 0:
            print(f"Episode {episode}: {metrics}")
    
    agent.save("models/ddqn_checkpoint.pt")


def example_dueling_double_dqn():
    """Пример: Лучшее из обоих миров - Dueling + Double DQN."""
    obs_shape = (200,)
    action_dim = 5
    
    agent = DuelingDoubleDQN(
        observation_shape=obs_shape,
        action_dim=action_dim,
        learning_rate=2.5e-4,
        gamma=0.99,
        batch_size=32,
        hidden_dims=(256, 128),  # Большая сеть для Dueling
    )
    
    # Цикл обучения
    for episode in range(100):
        obs = np.random.randn(*obs_shape).astype(np.float32)
        action = agent.select_action(obs, training=True)
        next_obs = np.random.randn(*obs_shape).astype(np.float32)
        reward = np.random.randn()
        done = np.random.random() < 0.1
        
        agent.store_transition(obs, action, reward, next_obs, done)
        metrics = agent.train_step()
        
        if episode % 10 == 0:
            print(f"Episode {episode}: {metrics}")
    
    agent.save("models/dueling_ddqn_checkpoint.pt")


def example_c51_distributional_dqn():
    """Пример: Распределительное обучение с C51 (более стабильное обучение)."""
    obs_shape = (200,)
    action_dim = 5
    
    agent = C51DQN(
        observation_shape=obs_shape,
        action_dim=action_dim,
        learning_rate=2.5e-4,
        gamma=0.99,
        batch_size=32,
        n_atoms=51,  # Количество атомов распределения
        v_min=-10.0,  # Минимальное значение опоры
        v_max=10.0,   # Максимальное значение опоры
    )
    
    # Цикл обучения
    for episode in range(100):
        obs = np.random.randn(*obs_shape).astype(np.float32)
        action = agent.select_action(obs, training=True)
        next_obs = np.random.randn(*obs_shape).astype(np.float32)
        reward = np.random.randn()
        done = np.random.random() < 0.1
        
        agent.store_transition(obs, action, reward, next_obs, done)
        metrics = agent.train_step()
        
        if episode % 10 == 0:
            print(f"Episode {episode}: {metrics}")
    
    agent.save("models/c51_checkpoint.pt")


def example_inference():
    """Пример: Использование обученного агента для вывода."""
    obs_shape = (200,)
    action_dim = 5
    
    # Создаем и загружаем агент
    agent = DQN(observation_shape=obs_shape, action_dim=action_dim)
    agent.load("models/dqn_checkpoint.pt")
    
    # Вывод на новых данных
    ecg_signal = np.random.randn(*obs_shape).astype(np.float32)
    action = agent.select_action(ecg_signal, training=False)  # Без исследования
    
    print(f"Predicted class: {action}")


def example_batch_inference():
    """Пример: Пакетный вывод на нескольких сигналах ЭКГ."""
    obs_shape = (200,)
    action_dim = 5
    batch_size = 32
    
    agent = C51DQN(observation_shape=obs_shape, action_dim=action_dim)
    agent.load("models/c51_checkpoint.pt")
    
    # Пакетная обработка
    ecg_batch = np.random.randn(batch_size, *obs_shape).astype(np.float32)
    
    with torch.no_grad():
        # Преобразуем в тензор и развернем
        x = torch.from_numpy(ecg_batch).to(agent.device)
        x = x.flatten(1)
        
        # Прямой проход
        q_values, pmfs = agent.q_network(x)
        
        # Получаем предсказания
        actions = torch.argmax(q_values, dim=1).cpu().numpy()
        confidence = pmfs.max(dim=2)[0].cpu().numpy()  # Максимальная вероятность
    
    print(f"Batch predictions: {actions}")
    print(f"Confidence scores: {confidence.mean(axis=1)}")


def compare_agents():
    """Пример: Сравнение различных агентов на одной задаче."""
    obs_shape = (200,)
    action_dim = 5
    num_steps = 1000
    
    agents = {
        "DQN": DQN(observation_shape=obs_shape, action_dim=action_dim),
        "DoubleDQN": DoubleDQN(observation_shape=obs_shape, action_dim=action_dim),
        "DuelingDoubleDQN": DuelingDoubleDQN(observation_shape=obs_shape, action_dim=action_dim),
        "C51DQN": C51DQN(observation_shape=obs_shape, action_dim=action_dim),
    }
    
    results = {name: [] for name in agents}
    
    for step in range(num_steps):
        obs = np.random.randn(*obs_shape).astype(np.float32)
        next_obs = np.random.randn(*obs_shape).astype(np.float32)
        reward = np.random.randn()
        done = np.random.random() < 0.1
        
        for name, agent in agents.items():
            action = agent.select_action(obs, training=True)
            agent.store_transition(obs, action, reward, next_obs, done)
            metrics = agent.train_step()
            
            if "loss" in metrics:
                results[name].append(metrics["loss"])
    
    print("\nAgent Comparison:")
    for name, losses in results.items():
        if losses:
            print(f"{name}: avg loss = {np.mean(losses[-100:]):.4f}")


if __name__ == "__main__":
    print("=" * 60)
    print("Примеры использования агентов DQN")
    print("=" * 60)
    
    print("\n1. Базовый DQN...")
    example_basic_dqn()
    
    print("\n2. Double DQN...")
    example_double_dqn()
    
    print("\n3. Dueling Double DQN...")
    example_dueling_double_dqn()
    
    print("\n4. C51 Распределительный DQN...")
    example_c51_distributional_dqn()
    
    print("\n5. Вывод...")
    example_inference()
    
    print("\n6. Пакетный вывод...")
    example_batch_inference()
    
    print("\n7. Сравнение агентов...")
    compare_agents()
    
    print("\nВсе примеры завершены!")
