import torch
import torch.nn as nn
from dataclasses import dataclass
from typing import Optional

from transformers import AutoModel, AutoConfig

from .registry import register_encoder, register_config, get_activation
from ..types import *


@register_config("hf")
@dataclass
class HFEncoderConfig:
    # Конфигурация для энкодера на основе модели HuggingFace.
    # Поля специально сделаны похожими на конфиги других энкодеров,
    # чтобы FusionEncoder мог автоматически определить размеры проекций.
    name: Optional[str] = "hf"
    hf_model_name: Optional[str] = "google/vit-base-patch16-224-in21k"
    pretrained: Optional[bool] = True
    data_domain: Optional[str] = "visual"  # тип данных: "visual" (изображения) или "temporal"
    use_cls: Optional[bool] = False           # сохраниать CLS токен на выходе
    hiden_features_size: Optional[int] = None  # будет автоматически заполнено из конфигурации HF модели
    out_features_size: Optional[int] = None    # размер выходного признакового пространства (если нужна проекция)
    projection_size: Optional[int] = 128       # размер скрытого слоя внутри проекционной головы
    activation_fn: Optional[str] = "relu"


@register_encoder("hf")
class HFEncoder(nn.Module):
    """
    Обёртка вокруг HuggingFace AutoModel.

    Конфигурация задаёт:
    - какую модель загрузить из HuggingFace
    - нужно ли загружать предобученные веса
    - нужно ли добавлять линейную проекцию на выходе

    Метод forward возвращает последовательность признаков
    с формой тензора (B, L, C):

    B — batch size  
    L — длина последовательности токенов  
    C — размер признаков

    Если cfg.pretrained=True, веса модели автоматически
    скачиваются при первом создании энкодера.
    """

    def __init__(self, cfg: HFEncoderConfig) -> None:
        super().__init__()
        self.cfg = cfg

        # Загружаем конфигурацию HuggingFace модели
        hf_cfg = AutoConfig.from_pretrained(cfg.hf_model_name)

        # Если нужны hidden states — их можно включить здесь
        # hf_cfg.output_hidden_states = True

        if cfg.pretrained:
            # Загружаем модель с предобученными весами
            self.backbone = AutoModel.from_pretrained(
                cfg.hf_model_name,
                config=hf_cfg,
            )
        else:
            # Создаём модель со случайной инициализацией
            self.backbone = AutoModel.from_config(hf_cfg)

        # Определяем размер скрытого пространства модели
        # (у разных моделей параметр может называться по-разному)
        hidden_size = getattr(hf_cfg, "hidden_size", None) or getattr(hf_cfg, "d_model", None)

        # Сохраняем этот размер в конфигурацию,
        # чтобы его могли использовать другие компоненты (например FusionEncoder)
        if cfg.hiden_features_size is None:
            cfg.hiden_features_size = hidden_size

        # Если задан выходной размер, добавляем проекционную голову
        if cfg.out_features_size is not None:
            self.proj = nn.Sequential(
                nn.Linear(hidden_size, cfg.projection_size),
                get_activation(cfg.activation_fn),
                nn.Linear(cfg.projection_size, cfg.out_features_size),
            )

            self.out_dim = cfg.out_features_size

            # Обновляем размер признаков в конфиге
            cfg.hiden_features_size = cfg.out_features_size
        else:
            # Если проекция не нужна — используем размер backbone
            self.proj = None
            self.out_dim = hidden_size

    def forward(self, x: SequenceTensor) -> SequenceTensor:
        """
        Проверяем формат входного тензора и приводим его к виду,
        который ожидает HuggingFace модель.

        Для vision-моделей ожидается тензор:
            (B, C, H, W)

        Если вход соответствует изображению:
        - при одном канале (grayscale) дублируем его до 3 каналов
        - при необходимости изменяем размер изображения
        """
        if x.ndim == 4:

            # Если изображение одноканальное (например спектрограмма),
            # дублируем канал, чтобы получить формат RGB
            if x.size(1) == 1:
                x = x.repeat(1, 3, 1, 1)

            # Проверяем, какой размер изображения ожидает модель
            expected = None

            if hasattr(self.backbone.config, "image_size"):
                expected = self.backbone.config.image_size

            elif hasattr(self.backbone.config, "vision_config") and hasattr(
                self.backbone.config.vision_config, "image_size"
            ):
                expected = self.backbone.config.vision_config.image_size

            # Если размер отличается — масштабируем изображение
            if expected is not None:
                if isinstance(expected, int):
                    expected = (expected, expected)

                h, w = x.shape[-2:]

                if (h, w) != tuple(expected):
                    x = torch.nn.functional.interpolate(
                        x,
                        size=expected,
                        mode="bilinear",
                        align_corners=False,
                    )

        # Прогоняем вход через backbone
        output = self.backbone(x)

        # Получаем последовательность токенов
        tokens = output.last_hidden_state

        # Во многих vision-моделях первый токен — это CLS токен.
        # Он содержит глобальное представление изображения.
        # Если мы тренируем семантическую голову, CLS нужен - не удаляем.
        if tokens.ndim == 3 and tokens.size(1) > 1:
            if not self.cfg.use_cls:
                """
                Мы не знаем точное число ожидаемых патчей,
                но если CLS токен присутствует, он обычно
                стоит на позиции 0, поэтому безопасно его убрать.
                """
                tokens = tokens[:, 1:]

        # Если задана проекционная голова — применяем её
        if self.proj is not None:
            tokens = self.proj(tokens)

        return tokens