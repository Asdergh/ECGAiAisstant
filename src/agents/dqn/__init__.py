"""Пакет DQN-агентов.

Экспортирует основные классы и сети из модулей DQN, DQN_Variants и DQG.
"""

from .DQN import (
    DQN,
    QNetwork,
    DuelingQNetwork,
    ReplayBuffer,
)
from .DQN_Variants import (
    DoubleDQN,
    DuelingDoubleDQN,
)
from .DQG import (
    C51DQN,
    C51QNetwork,
)

__all__ = [
    "DQN",
    "DoubleDQN",
    "DuelingDoubleDQN",
    "C51DQN",
    "QNetwork",
    "DuelingQNetwork",
    "C51QNetwork",
    "ReplayBuffer",
]
