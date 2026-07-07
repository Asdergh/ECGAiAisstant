# Агенты Deep Q-Network (DQN) для ECG AI Assistant

Этот модуль реализует различные алгоритмы DQN, адаптированные из [cleanrl](https://github.com/vwxyzjn/cleanrl), в виде переиспользуемых классов. Эти агенты подходят для задач классификации ЭКГ и обнаружения аномалий.

## Доступные агенты

### 1. **DQN (Deep Q-Network)**
- **Базовый алгоритм**: Классический DQN из Mnih и соавт. (2015)
- **Лучше всего подходит для**: Базовый дискретный RL
- **Плюсы**: Простой, стабильный, хорошо изучен
- **Минусы**: Склонен к переоценке Q-значений
- **Сценарий использования**: Отправная точка для классификации ЭКГ

```python
from src.agents import DQN

agent = DQN(
    observation_shape=(200,),  # 1D сигнал ЭКГ
    action_dim=5,              # Количество классов ЭКГ
    learning_rate=2.5e-4,
    gamma=0.99,
)

# Обучение
action = agent.select_action(obs, training=True)
agent.store_transition(obs, action, reward, next_obs, done)
metrics = agent.train_step()

# Инференс
action = agent.select_action(obs, training=False)
```

### 2. **DoubleDQN (Double Deep Q-Network)**
- **Базовый алгоритм**: Van Hasselt и соавт. (2015)
- **Ключевое улучшение**: Использует онлайн-сеть для выбора действий и целевую сеть для оценки
- **Лучше всего подходит для**: Снижения переоценки Q-значений
- **Плюсы**: Более стабильен, чем DQN, лучшая сходимость
- **Минусы**: Немного сложнее
- **Сценарий использования**: Когда DQN переоценивает награды

```python
from src.agents import DoubleDQN

agent = DoubleDQN(
    observation_shape=(200,),
    action_dim=5,
)
```

### 3. **DuelingDoubleDQN (Dueling + Double DQN)**
- **Базовые алгоритмы**: Комбинация Dueling DQN (Wang и соавт., 2015) и Double DQN
- **Ключевое улучшение**: Разделение потоков значения и преимущества
- **Лучше всего подходит для**: Универсального RL с данными ЭКГ
- **Плюсы**: Лучшее извлечение признаков, комбинирует преимущества обоих подходов
- **Минусы**: Немного большая модель
- **Сценарий использования**: Большинство случаев — сочетает лучшие стороны

```python
from src.agents import DuelingDoubleDQN

agent = DuelingDoubleDQN(
    observation_shape=(200,),
    action_dim=5,
    hidden_dims=(256, 128),  # Можно использовать большие сети
)
```

### 4. **C51DQN (Categorical DQN / Distributional DQN)**
- **Базовый алгоритм**: Bellemare и соавт. (2017)
- **Ключевое улучшение**: Обучает распределение Q-значений вместо точечных оценок
- **Лучше всего подходит для**: Более стабильного обучения, улучшенного исследования
- **Плюсы**: Современная производительность, более стабильное обучение
- **Минусы**: Вычислительно дороже
- **Сценарий использования**: Сложные паттерны ЭКГ, когда другие методы затрудняются

```python
from src.agents import C51DQN

agent = C51DQN(
    observation_shape=(200,),
    action_dim=5,
    n_atoms=51,      # Разрешение распределения
    v_min=-10.0,     # Минимум поддержки
    v_max=10.0,      # Максимум поддержки
)
```

## Справочник API

Все агенты реализуют единый интерфейс:

### Методы

#### `select_action(obs: np.ndarray, training: bool = True) -> int`
- Выбирает действие для данного наблюдения
- В режиме обучения: ε-жадная стратегия (ε-greedy)
- В режиме инференса: жадная политика
- Возвращает: индекс действия (0..action_dim-1)

#### `store_transition(obs, action, reward, next_obs, done)`
- Сохраняет опыт в реплей-буфер
- Вызывается после каждого шага в среде
- Параметры:
  - `obs`: текущее наблюдение (np.ndarray)
  - `action`: выполненное действие (int)
  - `reward`: полученная награда (float)
  - `next_obs`: следующее наблюдение (np.ndarray)
  - `done`: флаг завершения эпизода (bool)

#### `train_step() -> Dict[str, float]`
- Выполняет один шаг обучения
- Сэмплирует батч из реплей-буфера
- Обновляет Q-сеть
- Возвращает метрики: `{"loss": float, "q_mean": float, ...}`

#### `save(path: str)`
- Сохраняет чекпоинт модели
- Включает: Q-сеть, целевую сеть, состояние оптимизатора

#### `load(path: str)`
- Загружает модель из чекпоинта
- Восстанавливает: Q-сеть, целевую сеть, состояние оптимизатора

## Гиперпараметры

### Основные параметры

| Параметр | Значение по умолчанию | Описание |
|----------|-----------------------|----------|
| `learning_rate` | 2.5e-4 | Скорость обучения для оптимизатора Adam |
| `gamma` | 0.99 | Фактор дисконтирования (0-1) |
| `tau` | 1.0 | Коэффициент мягкого обновления (soft update) (0-1) |
| `buffer_size` | 10000 | Ёмкость реплей-буфера |
| `batch_size` | 128 | Размер обучающего батча |
| `target_network_frequency` | 500 | Шаги между обновлениями целевой сети |

### Параметры исследования (Exploration)

| Параметр | Значение по умолчанию | Описание |
|----------|-----------------------|----------|
| `start_epsilon` | 1.0 | Начальная вероятность исследования |
| `end_epsilon` | 0.05 | Конечная вероятность исследования |
| `exploration_fraction` | 0.5 | Доля шагов для уменьшения ε |

### Параметры архитектуры

| Параметр | Значение по умолчанию | Описание |
|----------|-----------------------|----------|
| `hidden_dims` | (120, 84) | Размеры скрытых слоёв |
| `dueling` (DQN) | False | Использовать архитектуру dueling |
| `n_atoms` (C51) | 51 | Количество атомов распределения |
| `v_min` (C51) | -10.0 | Минимальное значение поддержки |
| `v_max` (C51) | 10.0 | Максимальное значение поддержки |

## Шаблоны использования

### Шаблон 1: Цикл обучения

```python
import numpy as np
from src.agents import DuelingDoubleDQN

# Создание агента
agent = DuelingDoubleDQN(
    observation_shape=(200,),
    action_dim=5,
)

# Цикл обучения
for episode in range(1000):
    obs, _ = env.reset()
    done = False
    
    while not done:
        # Выбор действия
        action = agent.select_action(obs, training=True)
        
        # Шаг в среде
        next_obs, reward, terminated, truncated, info = env.step(action)
        done = terminated or truncated
        
        # Сохраняем переход
        agent.store_transition(obs, action, reward, next_obs, done)
        
        # Обучение
        metrics = agent.train_step()
        
        obs = next_obs
    
    if episode % 100 == 0:
        print(f"Episode {episode}: metrics={metrics}")

# Сохранение финальной модели
agent.save("models/trained_agent.pt")
```

### Шаблон 2: Инференс на данных ЭКГ

```python
from src.agents import C51DQN
import torch

# Загружаем обученного агента
agent = C51DQN(observation_shape=(200,), action_dim=5)
agent.load("models/trained_agent.pt")

# Классификация одной записи ЭКГ
ecg_signal = load_ecg_signal("patient_001.npy")  # Форма: (200,)
action = agent.select_action(ecg_signal, training=False)
class_name = ECG_CLASSES[action]
print(f"Классификация: {class_name}")

# Батч-инференс
ecg_batch = load_ecg_batch("batch.npy")  # Форма: (32, 200)
with torch.no_grad():
    x = torch.from_numpy(ecg_batch).to(agent.device).flatten(1)
    q_values, pmfs = agent.q_network(x)
    predictions = torch.argmax(q_values, dim=1).cpu().numpy()
    confidence = pmfs.max(dim=2)[0].cpu().numpy().mean(axis=1)

for pred, conf in zip(predictions, confidence):
    print(f"Класс: {pred}, Доверие: {conf:.3f}")
```

### Шаблон 3: Сравнение агентов

```python
from src.agents import DQN, DoubleDQN, DuelingDoubleDQN, C51DQN

agents = {
    "DQN": DQN(observation_shape=(200,), action_dim=5),
    "DoubleDQN": DoubleDQN(observation_shape=(200,), action_dim=5),
    "DuelingDoubleDQN": DuelingDoubleDQN(observation_shape=(200,), action_dim=5),
    "C51DQN": C51DQN(observation_shape=(200,), action_dim=5),
}

# Обучаем всех агентов
for step in range(10000):
    obs = env.reset()
    # ... взаимодействие со средой ...
    
    for name, agent in agents.items():
        action = agent.select_action(obs, training=True)
        # ... шаг в среде ...
        agent.store_transition(obs, action, reward, next_obs, done)
        metrics = agent.train_step()
```

## Детали реализации

### Реплей-буфер
- Кольцевой буфер, хранящий переходы
- Эффективное хранение на базе numpy
- Поддерживает любую форму наблюдений
- Автоматическое управление устройством (device)

### Архитектуры сетей

#### Стандартная Q-сеть
```
Input → Linear → ReLU → Linear → ReLU → Linear → Output
```

#### DuelingQNetwork
```
Input → Общие слои
    ├→ Поток значения (Value) → Linear → ReLU → Linear → Scalar
    └→ Поток преимущества (Advantage) → Linear → ReLU → Linear → Actions
    
Выход = Value + (Advantages - mean(Advantages))
```

#### C51QNetwork
```
Input → Общие слои → Linear → Softmax → PMF на действие
Выход = (PMF * Атомы).sum() для каждого действия
```

### Динамика обучения

1. **Сбор опыта**: Сохраняем (obs, action, reward, next_obs, done)
2. **Сэмплинг батча**: Случайный батч из реплей-буфера
3. **TD-цель**: `r + γ * max Q(s', a') * (1 - done)`
4. **Обновление Q**: MSE между TD-целью и Q(s, a)
5. **Обновление цели**: Периодически обновляем целевую сеть

## Советы по производительности

1. **Тонкая настройка гиперпараметров**:
   - Начните с значений по умолчанию
   - Уменьшите `learning_rate`, если обучение нестабильно
   - Увеличьте `buffer_size` для большей диверсификации данных
   - Настройте `target_network_frequency` в зависимости от скорости сходимости

2. **Предобработка данных ЭКГ**:
   - Нормализуйте в диапазон [-1, 1] или [0, 1]
   - Обеспечьте консистентную длину сигнала
   - Обработайте пропущенные значения перед подачей в агент

3. **Исследование vs эксплуатация**:
   - Увеличьте `exploration_fraction` для более длительного исследования
   - Уменьшите `end_epsilon` для большей эксплуатации
   - Используйте `training=False` при оценке

4. **Управление памятью**:
   - Следите за размером буфера относительно доступной RAM
   - Уменьшите `batch_size`, если не хватает памяти
   - Используйте GPU при наличии (автоматическое обнаружение)

## Устранение неполадок

### Обучение не сходится
- Попробуйте `C51DQN` (обычно стабильнее)
- Увеличьте `buffer_size`
- Уменьшите `learning_rate`
- Проверьте, правильно ли масштабируются награды

### Модель переобучается
- Увеличьте `exploration_fraction`
- Используйте раннюю остановку на валидации
- Добавьте регуляризацию (пока не реализовано)
- Увеличьте разнообразие буфера

### GPU — недостаточно памяти
- Уменьшите `batch_size`
- Уменьшите `buffer_size`
- Используйте меньшие `hidden_dims`
- Попробуйте DQN вместо DuelingDoubleDQN

## Ссылки

- Mnih и соавт. (2015): "Human-level control through deep reinforcement learning" [DQN]
- Van Hasselt и соавт. (2015): "Deep Reinforcement Learning with Double Q-learning" [DoubleDQN]
- Wang и соавт. (2015): "Dueling Network Architectures for Deep Reinforcement Learning" [DuelingDQN]
- Bellemare и соавт. (2017): "A Distributional Perspective on Reinforcement Learning" [C51/Distributional DQN]

## Примеры

Смотрите `examples.py` для полных примеров, включая:
- Базовый цикл обучения
- Батч-инференс
- Сравнение агентов
- Сохранение/загрузку модели

Запустить примеры:

```bash
python src/agents/examples.py
```

## Заметки автора

Адаптировано из [cleanrl](https://github.com/vwxyzjn/cleanrl) (John Leider, João G.M. Araújo и соавторы).

Модификации для ECG AI Assistant:
- Переведено из сценарно-ориентированной реализации в объектно-ориентированную (OOP)
- Адаптировано под переменные формы наблюдений (1D сигналы)
- Добавлены методы, специфичные для инференса
- Интеграция с существующей архитектурой агентов
