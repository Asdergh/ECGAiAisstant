"""Вспомогательные функции для настройки конфигурации модели
и быстрой проверки корректности работы.

Изначально файл был пустым; здесь добавлены несколько функций,
полезных во время разработки:

* `make_default_fusion_config` — создаёт базовую конфигурацию
  для `FusionEncoder` (в памяти или на диске), чтобы набор
  используемых энкодеров был явно определён.

* `run_sanity_tests` — создаёт экземпляры энкодеров, подаёт
  на них случайные тензоры и выводит формы выходов и количество
  параметров. Это повторяет тестовый код, который раньше
  находился в `encoder.py`, но теперь его можно запускать
  из CLI или импортировать в скрипты.

Идея в том, что можно выполнить
`python -m models.config`
и протестировать код изолированно,
не запуская остальную часть приложения.
"""

import os
from typing import Optional

import torch
from omegaconf import OmegaConf

from .encoders import (
    FusionEncoder,
    FusionManager,
    VITTransformerConfig,
    RecurrentEncoderConfig,
    HFEncoderConfig,
)


def make_default_fusion_config(path: Optional[str] = None) -> OmegaConf:
    """Создаёт или сохраняет простую YAML-конфигурацию для использования
с :class:`FusionEncoder`.

Если параметр ``path`` указан и указывает на директорию,
конфигурация будет записана туда; в противном случае
возвращается объект OmegaConf.

Итоговая конфигурация включает три зарегистрированных энкодера
(``vit``, ``lstm`` и ``hf``), что позволяет экспериментировать
с разными backbone-моделями без изменения Python-кода.
    """

    mgr = FusionManager()
    mgr.build_config()  # `_encoders_cfg` заполняется конфигурациями всех зарегистрированных энкодеров
    cfg = {
        "base": OmegaConf.structured(mgr._base),
        "encoders": {
            name: OmegaConf.structured(conf) for name, conf in mgr._encoders_cfg.items()
        },
    }
    oc = OmegaConf.create(cfg)

    if path is not None:
        os.makedirs(path, exist_ok=True)
        OmegaConf.save(oc, os.path.join(path, "fusion.yaml"))
    return oc


def run_sanity_tests():
    # Запускаем fusion-энкодер на тестовых данных и выводим основные параметры
    print("building default fusion encoder")
    model = FusionEncoder()
    print(model)
    total = sum(p.numel() for p in model.parameters())
    print(f"parameter count: {total:,}")

    # небольшие случайные тензоры
    seq = torch.randn(2, 1000, 128)
    img = torch.randn(2, 1, 224, 448)
    out = model(seq, img)
    print("output shape", out.shape)


if __name__ == "__main__":
    # Запускаем базовые тесты и при необходимости сохраняем конфигурацию на диск для ручной проверки
    run_sanity_tests()
    print("creating example config file in ./cfg_example")
    make_default_fusion_config("cfg_example")
