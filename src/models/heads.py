import torch
import torch.nn as nn

from typing import Optional


class SemanticHeadConfig:
    """Простой объект конфигурации для semantic head.

    * input_dim — размерность входного вектора признаков (например, размер CLS-токена)
    * num_classes — количество выходных классов для задачи распознавания
    * hidden_dim — (опционально) размер скрытого слоя, если требуется более сложная голова. Если не указано, используется input_dim.
    * activation — функция активации для скрытого слоя (по умолчанию "relu
    """
    def __init__(
        self,
        input_dim: int,
        num_classes: int,
        hidden_dim: Optional[int] = None,
        activation: str = "relu",
    ):
        self.input_dim = input_dim
        self.num_classes = num_classes
        self.hidden_dim = hidden_dim or input_dim
        self.activation = activation


class SemanticHead(nn.Module):
    """Голова (head), применяемая к CLS-токену для задач распознавания/классификации.

    Использование::

        cfg = SemanticHeadConfig(input_dim=768, num_classes=10)
        head = SemanticHead(cfg)
        cls_token = torch.randn(B, C)
        logits = head(cls_token)

    Модуль состоит из одного или двух линейных слоёв с функцией активации между ними. 
    Если cfg.hidden_dim == cfg.input_dim, то промежуточный слой пропускается.
    """

    def __init__(self, cfg: SemanticHeadConfig) -> None:
        super().__init__()
        self.cfg = cfg
        layers = []
        if cfg.hidden_dim != cfg.input_dim:
            layers.append(nn.Linear(cfg.input_dim, cfg.hidden_dim))
            layers.append(getattr(nn, cfg.activation.capitalize())())
            layers.append(nn.Linear(cfg.hidden_dim, cfg.num_classes))
        else:
            layers.append(nn.Linear(cfg.input_dim, cfg.num_classes))
        self.net = nn.Sequential(*layers)

    def forward(self, cls_tokens: torch.Tensor) -> torch.Tensor:
        # Ожидаемая размерность: (B, C)
        return self.net(cls_tokens)


class PolicyHead(nn.Module):
    """Голова (head) для сети политики в PPO, выдаёт логиты действий."""

    def __init__(self, input_dim: int, num_actions: int):
        super().__init__()
        self.net = nn.Linear(input_dim, num_actions)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.net(features)


class ValueHead(nn.Module):
    """Голова (head) для сети ценности в PPO, выдаёт оценку значения."""

    def __init__(self, input_dim: int):
        super().__init__()
        self.net = nn.Linear(input_dim, 1)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.net(features).squeeze(-1)
