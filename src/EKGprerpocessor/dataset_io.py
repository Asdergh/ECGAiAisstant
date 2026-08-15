"""Загрузка записей ЭКГ из пары файлов ``.mat + .hea``.

Этот модуль является слоем ввода данных. Он ничего не знает о графическом
интерфейсе и не выполняет медицинский анализ. Его задача — найти файлы,
прочитать заголовок WFDB, извлечь числовой массив из MATLAB-файла и вернуть
сигнал в едином формате ``[Время, Каналы]``.

Для будущего UI публичными точками входа являются:

* :func:`discover_mat_records` — показать пользователю найденные записи;
* :func:`resolve_mat_pair` — проверить выбранный пользователем файл;
* :func:`load_mat_record` — загрузить выбранную запись в :class:`ECGRecord`.

Функции, название которых начинается с ``_``, внутренние. UI не должен
вызывать их напрямую: их интерфейс может меняться без предупреждения.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Optional

import numpy as np
import wfdb
from scipy.io import loadmat


@dataclass(frozen=True)
class ECGRecord:
    """Загруженная и подготовленная запись ЭКГ.

    Attributes:
        name: Имя записи без расширения, например ``JS00001``.
        signals: Сигнал в физических единицах, форма ``[Time, Channels]``.
        sampling_rate: Частота дискретизации в герцах.
        channel_names: Названия отведений в том же порядке, что и каналы.
        units: Единицы измерения каналов, обычно ``mV``.
        mat_path: Полный путь к исходному MATLAB-файлу.
        hea_path: Полный путь к заголовку WFDB.
        metadata: Метаданные из комментариев ``#Age``, ``#Sex``, ``#Dx``.

    Объект неизменяемый (``frozen=True``), поэтому UI может безопасно передать
    его в обработчик, не опасаясь случайного изменения исходной записи.
    """

    name: str
    signals: np.ndarray
    sampling_rate: int
    channel_names: list[str]
    units: list[str]
    mat_path: Path
    hea_path: Path
    metadata: dict[str, str]


def _header_metadata(header: object) -> dict[str, str]:
    """Извлечь пары ``ключ: значение`` из комментариев заголовка WFDB.

    Например, комментарий ``#Age: 85`` превращается в
    ``{"age": "85"}``. Ключи переводятся в нижний регистр, чтобы код UI не
    зависел от написания ``Age``/``AGE``/``age`` в конкретном датасете.

    Args:
        header: Объект заголовка, возвращённый ``wfdb.rdheader``.

    Returns:
        Словарь строковых метаданных. Строки без двоеточия игнорируются.
    """
    result: dict[str, str] = {}
    for raw_comment in getattr(header, "comments", None) or []:
        comment = str(raw_comment).lstrip("#").strip()
        if ":" not in comment:
            continue
        key, value = comment.split(":", 1)
        normalized = key.strip().lower()
        if normalized:
            result[normalized] = value.strip()
    return result


def discover_mat_records(folder: Path, recursive: bool = False) -> list[tuple[Path, Path]]:
    """Найти в папке все полные пары ``.mat + .hea``.

    Запись считается полной, только если имена файлов без расширения совпадают,
    например ``JS00001.mat`` и ``JS00001.hea``. Регистр расширений не важен.

    Args:
        folder: Папка датасета.
        recursive: Если ``True``, искать также во всех вложенных папках.

    Returns:
        Отсортированный список кортежей ``(mat_path, hea_path)``. Неполные
        пары не возвращаются. Для UI длина списка равна числу доступных записей.
    """
    folder = folder.resolve()
    iterator: Iterable[Path] = folder.rglob("*") if recursive else folder.iterdir()
    files = [path for path in iterator if path.is_file()]
    headers = {
        (path.parent.resolve(), path.stem.lower()): path
        for path in files
        if path.suffix.lower() == ".hea"
    }
    pairs = []
    for mat_path in files:
        if mat_path.suffix.lower() != ".mat":
            continue
        hea_path = headers.get((mat_path.parent.resolve(), mat_path.stem.lower()))
        if hea_path is not None:
            pairs.append((mat_path, hea_path))
    return sorted(pairs, key=lambda pair: str(pair[0]).lower())


def resolve_mat_pair(record: str | Path) -> tuple[Path, Path]:
    """Получить полные пути пары по имени или одному из файлов записи.

    Пользователь может выбрать ``JS00001.mat``, ``JS00001.hea`` или указать
    путь ``JS00001`` без расширения. Функция всегда проверит наличие обоих
    обязательных файлов.

    Args:
        record: Путь к ``.mat``, ``.hea`` либо основа имени без расширения.

    Returns:
        Кортеж абсолютных путей ``(mat_path, hea_path)``.

    Raises:
        FileNotFoundError: Если отсутствует хотя бы один файл пары. Текст
        исключения можно показать пользователю в окне UI.
    """
    path = Path(record).expanduser()
    stem = path.with_suffix("") if path.suffix.lower() in {".mat", ".hea"} else path
    mat_path = stem.with_suffix(".mat")
    hea_path = stem.with_suffix(".hea")
    if not mat_path.is_file() or not hea_path.is_file():
        missing = [str(p) for p in (mat_path, hea_path) if not p.is_file()]
        raise FileNotFoundError("Не найдена полная пара .mat + .hea: " + ", ".join(missing))
    return mat_path.resolve(), hea_path.resolve()


def _select_signal_array(content: dict[str, object]) -> np.ndarray:
    """Выбрать из содержимого ``.mat`` наиболее вероятный массив ЭКГ.

    Сначала проверяются типичные имена переменных: ``val``, ``data``,
    ``signal``, ``signals`` и ``ecg``. Если их нет, выбирается самый большой
    числовой 1D/2D-массив. Служебные MATLAB-поля с ``__`` игнорируются.

    Args:
        content: Словарь, полученный через ``scipy.io.loadmat``.

    Returns:
        Найденный числовой массив без изменения его ориентации.

    Raises:
        ValueError: Если подходящего числового массива нет.
    """
    visible = {key: value for key, value in content.items() if not key.startswith("__")}
    by_lower = {key.lower(): value for key, value in visible.items()}
    for preferred in ("val", "data", "signal", "signals", "ecg"):
        value = by_lower.get(preferred)
        if isinstance(value, np.ndarray) and np.issubdtype(value.dtype, np.number):
            return value

    candidates = [
        value
        for value in visible.values()
        if isinstance(value, np.ndarray)
        and np.issubdtype(value.dtype, np.number)
        and value.ndim in (1, 2)
    ]
    if not candidates:
        names = ", ".join(sorted(visible)) or "нет пользовательских переменных"
        raise ValueError(f"В .mat не найден числовой массив ЭКГ. Переменные: {names}")
    return max(candidates, key=lambda array: array.size)


def _time_first(values: np.ndarray, expected_channels: int) -> np.ndarray:
    """Привести сигнал к единой форме ``[Time, Channels]``.

    MATLAB-датасеты часто хранят ЭКГ как ``[Channels, Time]``. Остальной код
    проекта и будущий UI используют противоположную форму: первая ось — время,
    вторая — канал. Число каналов из ``.hea`` помогает определить ориентацию.

    Args:
        values: Исходный одномерный или двумерный массив.
        expected_channels: Число каналов из заголовка; ``0``, если неизвестно.

    Returns:
        Двумерный массив формы ``[Time, Channels]``. Одноканальный 1D-сигнал
        превращается в ``[Time, 1]``.

    Raises:
        ValueError: Если после ``squeeze`` массив имеет больше двух измерений.
    """
    values = np.asarray(values).squeeze()
    if values.ndim == 1:
        return values[:, None]
    if values.ndim != 2:
        raise ValueError(f"Ожидался 1D/2D-массив ЭКГ, получена форма {values.shape}")

    if expected_channels > 0:
        if values.shape[1] == expected_channels:
            return values
        if values.shape[0] == expected_channels:
            return values.T
        if expected_channels == 1:
            return values.reshape(-1, 1)

    # MATLAB ECG datasets normally store [Channels, Time].
    if values.shape[0] <= 32 and values.shape[0] < values.shape[1]:
        return values.T
    return values


def _metadata_list(raw: object, count: int, prefix: str) -> list[str]:
    """Нормализовать список названий каналов или единиц измерения.

    Если в заголовке значений меньше, чем фактических каналов, недостающие
    элементы получают имена вроде ``channel_3`` или ``unit_3``. Благодаря этому
    UI всегда получает список той же длины, что и число каналов сигнала.
    """
    values = list(raw) if raw is not None else []
    result = [str(value) for value in values[:count]]
    result.extend(f"{prefix}_{index}" for index in range(len(result), count))
    return result


def load_mat_record(
    mat_path: Path,
    hea_path: Path,
    duration: Optional[float] = None,
) -> ECGRecord:
    """Загрузить и откалибровать одну запись ``.mat + .hea``.

    Последовательность работы:

    1. Читает частоту, число каналов, усиление и комментарии из ``.hea``.
    2. Читает MATLAB-файл и выбирает массив ЭКГ.
    3. Приводит массив к форме ``[Time, Channels]``.
    4. Переводит цифровые значения в физические по формуле
       ``(digital - baseline) / adc_gain``.
    5. При необходимости оставляет только первые ``duration`` секунд.
    6. Возвращает единый объект :class:`ECGRecord`.

    Args:
        mat_path: Путь к MATLAB-файлу сигнала.
        hea_path: Путь к соответствующему заголовку WFDB.
        duration: Максимальная длительность в секундах. ``None`` означает всю
            запись.

    Returns:
        Готовая запись с сигналом ``[Time, Channels]`` и метаданными.

    Raises:
        ValueError: При неподдерживаемом MAT v7.3, неверном числе каналов или
            слишком короткой записи. Эти сообщения пригодны для UI.
    """
    # Заголовок читается по пути без расширения: именно такой интерфейс у WFDB.
    header = wfdb.rdheader(str(hea_path.with_suffix("")))
    try:
        content = loadmat(mat_path)
    except NotImplementedError as error:
        raise ValueError(
            f"{mat_path.name} сохранён как MATLAB v7.3/HDF5; scipy.io.loadmat его не читает"
        ) from error

    # Выбираем ЭКГ и разворачиваем её так, чтобы время всегда было первой осью.
    raw = _select_signal_array(content)
    expected_channels = int(getattr(header, "n_sig", 0) or 0)
    signals = _time_first(raw, expected_channels).astype(float, copy=False)

    if expected_channels and signals.shape[1] != expected_channels:
        raise ValueError(
            f"В {mat_path.name} найдено {signals.shape[1]} каналов, "
            f"а в {hea_path.name} указано {expected_channels}"
        )

    # adc_gain и baseline задаются отдельно для каждого отведения.
    raw_gains = getattr(header, "adc_gain", None)
    raw_baselines = getattr(header, "baseline", None)
    gains = np.asarray([] if raw_gains is None else raw_gains, dtype=float)
    baselines = np.asarray([] if raw_baselines is None else raw_baselines, dtype=float)
    if gains.size == signals.shape[1]:
        valid = np.isfinite(gains) & (gains != 0)
        if baselines.size != signals.shape[1]:
            baselines = np.zeros(signals.shape[1], dtype=float)
        signals[:, valid] = (
            signals[:, valid] - baselines[None, valid]
        ) / gains[None, valid]

    # Ограничение длительности делается после калибровки и не меняет fs.
    sampling_rate = int(round(float(header.fs)))
    if duration is not None and duration > 0:
        signals = signals[: min(signals.shape[0], int(round(duration * sampling_rate)))]
    if signals.shape[0] < 16:
        raise ValueError(f"Запись {mat_path.name} слишком короткая: {signals.shape[0]} отсчётов")

    channel_names = _metadata_list(getattr(header, "sig_name", None), signals.shape[1], "channel")
    units = _metadata_list(getattr(header, "units", None), signals.shape[1], "unit")
    return ECGRecord(
        name=mat_path.stem,
        signals=signals,
        sampling_rate=sampling_rate,
        channel_names=channel_names,
        units=units,
        mat_path=mat_path,
        hea_path=hea_path,
        metadata=_header_metadata(header),
    )