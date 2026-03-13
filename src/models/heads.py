import torch
import torch.nn as nn

from typing import Optional


class SemanticHeadConfig:
    """Simple configuration object for semantic head.

    * ``input_dim`` -- dimension of incoming feature vector (e.g. CLS size)
    * ``num_classes`` -- number of output classes for recognition task
    * ``hidden_dim`` -- optional hidden layer size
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
    """Head applied on top of CLS token for recognition/classification.

    Usage::

        cfg = SemanticHeadConfig(input_dim=768, num_classes=10)
        head = SemanticHead(cfg)
        cls_token = torch.randn(B, C)
        logits = head(cls_token)

    The module consists of one or two linear layers with an activation in
    between. If ``cfg.hidden_dim`` == ``cfg.input_dim`` then the middle
    layer is skipped.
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
        # expect shape (B,C)
        return self.net(cls_tokens)
