"""Командный сценарий и слой сохранения результатов ЭКГ-проекта.

Файл связывает загрузчик ``dataset_io.py`` и алгоритм ``preprocessor.py``:

``выбор записи → загрузка → обработка → CSV/NPZ/PNG → общая сводка``.

Для будущего UI полезны функции ``load_requested_record`` и ``process_record``.
Функция ``main`` предназначена только для командной строки: UI не должен
подменять ``sys.argv`` или вызывать её напрямую.
"""

from __future__ import annotations

import argparse
import csv
import re
from pathlib import Path
from typing import Optional

import matplotlib.pyplot as plt
import neurokit2 as nk
import numpy as np

from dataset_io import ECGRecord, discover_mat_records, load_mat_record, resolve_mat_pair
from preprocessor import Preprocessor, PreprocessorOutput


SEGMENT_LABELS = {
    "P_wave": "P-волна",
    "QRS_complex": "QRS-комплекс",
    "T_wave": "T-волна",
    "PQ_interval": "PQ-интервал",
    "ST_segment": "ST-сегмент",
    "QT_interval": "QT-интервал",
    "RR_interval": "RR-интервал",
}

SEGMENT_COLORS = {
    "P_wave": "#5DADE2",
    "QRS_complex": "#E74C3C",
    "T_wave": "#58D68D",
    "PQ_interval": "#AF7AC5",
    "ST_segment": "#F5B041",
    "QT_interval": "#85929E",
    "RR_interval": "#D5D8DC",
}


def _safe_name(name: str) -> str:
    """Сделать безопасное имя папки из имени записи.

    Все неподходящие символы заменяются подчёркиванием. Это не медицинская
    обработка, а защита файловой системы при создании ``results/<record>``.
    """
    return re.sub(r"[^A-Za-zА-Яа-я0-9_.-]+", "_", name).strip("._") or "record"


def load_wfdb_record(record: str, duration: Optional[float]) -> ECGRecord:
    """Загрузить обычную запись WFDB ``.dat + .hea``.

    Эта функция сохраняет поддержку датасетов, где сигнал расположен не в
    ``.mat``, а в бинарном ``.dat``. Библиотека WFDB сразу возвращает физические
    значения ``p_signal``, поэтому дополнительная калибровка здесь не нужна.

    Args:
        record: Путь к ``.dat``, ``.hea`` или основа имени записи.
        duration: Максимальная длительность в секундах; ``None`` — вся запись.

    Returns:
        Унифицированный :class:`ECGRecord` формы ``[Time, Channels]``.
    """
    import wfdb

    path = Path(record).expanduser()
    stem = path.with_suffix("") if path.suffix.lower() in {".dat", ".hea"} else path
    loaded = wfdb.rdrecord(str(stem))
    signals = np.asarray(loaded.p_signal, dtype=float)
    fs = int(round(float(loaded.fs)))
    if duration is not None and duration > 0:
        signals = signals[: min(signals.shape[0], int(round(duration * fs)))]
    names = list(loaded.sig_name or [f"channel_{i}" for i in range(signals.shape[1])])
    units = list(loaded.units or ["unknown" for _ in range(signals.shape[1])])
    return ECGRecord(
        name=stem.name,
        signals=signals,
        sampling_rate=fs,
        channel_names=names,
        units=units,
        mat_path=stem.with_suffix(".dat"),
        hea_path=stem.with_suffix(".hea"),
        metadata={
            str(key).lower(): str(value)
            for key, value in (
                comment.split(":", 1)
                for comment in (loaded.comments or [])
                if ":" in comment
            )
        },
    )


def load_requested_record(record: str, duration: Optional[float]) -> ECGRecord:
    """Автоматически выбрать загрузчик для файла, указанного пользователем.

    Args:
        record: Путь из поля выбора файла в UI или аргумента ``--record``.
        duration: Число обрабатываемых секунд; ``None`` — вся запись.

    Returns:
        Загруженный :class:`ECGRecord`.

    Алгоритм предпочитает пару ``.mat + .hea``, если рядом найден ``.mat``;
    иначе передаёт запись стандартному загрузчику WFDB ``.dat + .hea``.
    Это удобная единая точка входа для кнопки UI «Открыть запись».
    """
    path = Path(record).expanduser()
    stem = path.with_suffix("") if path.suffix else path
    if path.suffix.lower() == ".mat" or stem.with_suffix(".mat").is_file():
        mat_path, hea_path = resolve_mat_pair(path)
        return load_mat_record(mat_path, hea_path, duration)
    if path.suffix.lower() == ".hea" and stem.with_suffix(".mat").is_file():
        mat_path, hea_path = resolve_mat_pair(path)
        return load_mat_record(mat_path, hea_path, duration)
    return load_wfdb_record(record, duration)


def synthetic_record(duration: float, channels: int) -> ECGRecord:
    """Создать синтетическую ЭКГ для демонстрации без датасета.

    Args:
        duration: Длительность тестового сигнала в секундах.
        channels: Число искусственных каналов.

    Returns:
        :class:`ECGRecord` с частотой 250 Гц и небольшим различным шумом в
        каждом канале.

    В UI эту функцию можно связать с кнопкой «Демо». Для медицинских выводов
    синтетическая запись не используется.
    """
    fs = 250
    base = nk.ecg_simulate(
        duration=duration,
        sampling_rate=fs,
        heart_rate=70,
        random_state=42,
    )
    rng = np.random.default_rng(42)
    generated = [base + rng.normal(0, 0.008 * (i + 1), base.size) for i in range(channels)]
    signals = np.stack(generated, axis=-1)
    return ECGRecord(
        name="synthetic",
        signals=signals,
        sampling_rate=fs,
        channel_names=[f"synthetic_{i}" for i in range(channels)],
        units=["a.u." for _ in range(channels)],
        mat_path=Path("synthetic.mat"),
        hea_path=Path("synthetic.hea"),
        metadata={},
    )


def save_statistics(output: PreprocessorOutput, path: Path) -> None:
    """Сохранить агрегированные признаки всех каналов в CSV.

    Args:
        output: Результат полного анализа.
        path: Путь файла ``feature_statistics.csv``.

    Таблица содержит канал, название признака, количество значений, медиану,
    минимум и максимум. Кодировка ``utf-8-sig`` позволяет открыть русский текст
    в Excel. UI может показать те же данные напрямую из ``output`` без CSV.
    """
    with path.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["channel", "feature", "count", "median", "minimum", "maximum"])
        for channel, features in output.feature_statistics.items():
            for feature, stats in features.items():
                writer.writerow(
                    [channel, feature, *[stats[key] for key in ("count", "median", "minimum", "maximum")]]
                )


def save_segments_table(
    output: PreprocessorOutput,
    fs: int,
    channel_names: list[str],
    path: Path,
) -> None:
    """Сохранить каждую выделенную часть ЭКГ отдельной строкой CSV.

    Args:
        output: Результат обработки записи.
        fs: Частота дискретизации в герцах.
        channel_names: Читаемые имена отведений, например ``I`` или ``V2``.
        path: Путь файла ``ecg_segments.csv``.

    Начальные и конечные позиции сохраняются одновременно в отсчётах и
    секундах. Поле ``end_sample_exclusive`` означает стандартный Python-срез
    ``signal[start:end]``. Эта таблица подходит для UI-экрана «Сегменты».
    """
    with path.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(
            [
                "channel",
                "channel_name",
                "beat_index",
                "segment",
                "segment_ru",
                "start_sample",
                "end_sample_exclusive",
                "start_time_s",
                "end_time_s",
                "duration_s",
                "expected_band_low_hz",
                "expected_band_high_hz",
                "dominant_frequency_hz",
                "band_power",
                "median",
                "minimum",
                "maximum",
            ]
        )
        for channel_index, channel_name in enumerate(channel_names):
            channel = f"channel_{channel_index}"
            for segment_name, metrics in output.segment_frequency_features[channel].items():
                low, high = output.segment_frequency_bands_hz[segment_name]
                for row_index in range(metrics["beat_index"].size):
                    start = int(metrics["start_sample"][row_index])
                    end = int(metrics["end_sample"][row_index])
                    writer.writerow(
                        [
                            channel,
                            channel_name,
                            int(metrics["beat_index"][row_index]),
                            segment_name,
                            SEGMENT_LABELS[segment_name],
                            start,
                            end,
                            start / fs,
                            end / fs,
                            metrics["duration_s"][row_index],
                            low,
                            high,
                            metrics["dominant_frequency_hz"][row_index],
                            metrics["band_power"][row_index],
                            metrics["median"][row_index],
                            metrics["minimum"][row_index],
                            metrics["maximum"][row_index],
                        ]
                    )


def _padded_parts(signal_values: np.ndarray, boundaries: np.ndarray) -> np.ndarray:
    """Вырезать сегменты и дополнить их справа значениями ``NaN``.

    P-волны и интервалы имеют разную длину, поэтому их нельзя непосредственно
    объединить в прямоугольный NumPy-массив. Функция создаёт форму
    ``[Segments, MaxLength]``, сохраняя реальные значения слева.
    """
    parts = [signal_values[start:end] for _, start, end in boundaries if end > start]
    if not parts:
        return np.empty((0, 0), dtype=float)
    result = np.full((len(parts), max(part.size for part in parts)), np.nan, dtype=float)
    for index, part in enumerate(parts):
        result[index, : part.size] = part
    return result


def save_segment_arrays(output: PreprocessorOutput, fs: int, path: Path) -> None:
    """Сохранить сигналы, границы и вырезанные сегменты в сжатый NPZ.

    Args:
        output: Полный результат предобработки.
        fs: Частота дискретизации записи.
        path: Путь файла ``ecg_segments.npz``.

    NPZ нужен для повторного машинного анализа без повторного запуска
    NeuroKit2. UI обычно использует объект ``output`` в памяти, но может открыть
    NPZ при повторном просмотре ранее обработанной записи.
    """
    payload: dict[str, np.ndarray] = {
        "sampling_rate_hz": np.asarray([fs], dtype=float),
        "raw_signal": output.svalues,
        "clean_signal": output.clean_svalues,
        "reconstructed_signal": output.reconstructed_svalues,
    }
    for channel_index in range(output.clean_svalues.shape[1]):
        channel = f"channel_{channel_index}"
        for segment_name, boundaries in output.segment_boundaries[channel].items():
            prefix = f"{channel}__{segment_name}"
            payload[f"{prefix}__boundaries"] = boundaries
            payload[f"{prefix}__samples"] = _padded_parts(
                output.clean_svalues[:, channel_index], boundaries
            )
    np.savez_compressed(path, **payload)


def save_channel_plot(
    output: PreprocessorOutput,
    fs: int,
    channel: int,
    channel_name: str,
    path: Path,
) -> None:
    """Построить итоговую диагностическую иллюстрацию одного канала.

    Args:
        output: Результат анализа.
        fs: Частота дискретизации, необходимая для оси времени.
        channel: Числовой индекс канала.
        channel_name: Название отведения для заголовка.
        path: Путь выходного PNG.

    Изображение содержит четыре панели: исходная/очищенная ЭКГ,
    STFT-спектрограмма, сравнение до/после ISTFT и цветную разметку P–QRS–T/ST.
    Для интерактивного UI лучше строить эти панели из массивов ``output``, а PNG
    оставить для экспорта отчёта.
    """
    # Ось времени одна для исходного, очищенного и восстановленного сигналов.
    time = np.arange(output.svalues.shape[0]) / fs
    fig, axes = plt.subplots(4, 1, figsize=(14, 13))
    axes[0].plot(time, output.svalues[:, channel], label="Исходный", alpha=0.65)
    axes[0].plot(time, output.clean_svalues[:, channel], label="Очищенный", linewidth=1)
    axes[0].set(
        title=f"Канал {channel}: {channel_name} — исходная и очищенная ЭКГ",
        xlabel="Время, с",
        ylabel="Амплитуда",
    )
    axes[0].legend()

    # Спектрограмма хранится как [Time, Frequency, Channel], поэтому нужна .T.
    axes[1].pcolormesh(
        output.spectrogram_times,
        output.frequencies,
        10 * np.log10(output.spectrograms[:, :, channel].T + 1e-12),
        shading="auto",
    )
    axes[1].set(title="STFT-спектрограмма", xlabel="Время, с", ylabel="Частота, Гц")

    axes[2].plot(time, output.clean_svalues[:, channel], label="До STFT", alpha=0.75)
    axes[2].plot(time, output.reconstructed_svalues[:, channel], "--", label="После ISTFT")
    axes[2].set(
        title=f"Восстановление, RMSE={output.reconstruction_rmse[channel]:.3e}",
        xlabel="Время, с",
        ylabel="Амплитуда",
    )
    axes[2].legend()

    # Цветная разметка ограничена первыми 10 секундами для читаемости PNG.
    display_seconds = min(10.0, time[-1] if time.size else 0.0)
    axes[3].plot(time, output.clean_svalues[:, channel], color="black", linewidth=0.8)
    shown_labels: set[str] = set()
    for segment_name in ("P_wave", "QRS_complex", "T_wave", "ST_segment"):
        for _, start, end in output.segment_boundaries[f"channel_{channel}"][segment_name]:
            if start / fs > display_seconds:
                break
            label = SEGMENT_LABELS[segment_name] if segment_name not in shown_labels else None
            axes[3].axvspan(
                start / fs,
                end / fs,
                alpha=0.28,
                color=SEGMENT_COLORS[segment_name],
                label=label,
            )
            shown_labels.add(segment_name)
    axes[3].set(
        title="Автоматическое разделение P–QRS–T и ST (первые 10 секунд)",
        xlabel="Время, с",
        ylabel="Амплитуда",
        xlim=(0, display_seconds if display_seconds > 0 else 1),
    )
    if shown_labels:
        axes[3].legend(ncol=4, loc="upper right")
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def process_record(record: ECGRecord, output_root: Path) -> dict[str, object]:
    """Обработать запись и сохранить полный комплект результатов.

    Args:
        record: Загруженная запись из ``dataset_io``.
        output_root: Корневая папка результатов.

    Returns:
        Словарь одной строки сводки: статус, размеры записи, число найденных
        сегментов, Age/Sex/Dx и путь к результатам. Формат подходит для таблицы
        истории обработок в UI.

    Это наиболее удобная готовая функция для кнопки «Анализировать»: она сама
    создаёт ``Preprocessor``, запускает расчёты и экспортирует CSV/NPZ/PNG.
    Поскольку анализ и построение 12 PNG могут занять время, UI должен запускать
    её в рабочем потоке, а не в главном потоке окна.
    """
    ecg, fs = record.signals, record.sampling_rate
    # Параметры STFT выбираются автоматически по длине и частоте записи.
    segment = min(256, len(ecg))
    processor = Preprocessor(
        sampling_rate=fs,
        nperseg=segment,
        noverlap=max(0, segment // 2),
        max_frequency=min(100.0, fs / 2.0),
    )
    output = processor(ecg)

    # Каждая запись получает собственную папку, чтобы результаты не смешивались.
    result_dir = output_root / _safe_name(record.name)
    result_dir.mkdir(parents=True, exist_ok=True)
    save_statistics(output, result_dir / "feature_statistics.csv")
    save_segments_table(output, fs, record.channel_names, result_dir / "ecg_segments.csv")
    save_segment_arrays(output, fs, result_dir / "ecg_segments.npz")
    for channel in range(ecg.shape[1]):
        save_channel_plot(
            output,
            fs,
            channel,
            record.channel_names[channel],
            result_dir / f"channel_{channel}.png",
        )

    # Считаем все найденные части по всем каналам для общей сводки.
    segment_count = sum(
        boundaries.shape[0]
        for channel_segments in output.segment_boundaries.values()
        for boundaries in channel_segments.values()
    )
    print(f"[{record.name}] Вход: {output.svalues.shape}; частота: {fs} Гц")
    print(f"[{record.name}] Найдено частей ЭКГ: {segment_count}")
    print(f"[{record.name}] STFT: {output.spectrograms.shape}; Wavelet: {output.wavelet_spectrogram.shape}")
    print(f"[{record.name}] Результаты: {result_dir.resolve()}")
    return {
        "record": record.name,
        "status": "ok",
        "samples": ecg.shape[0],
        "channels": ecg.shape[1],
        "sampling_rate_hz": fs,
        "segments": segment_count,
        "age": record.metadata.get("age", ""),
        "sex": record.metadata.get("sex", ""),
        "diagnosis_codes": record.metadata.get("dx", ""),
        "result_folder": str(result_dir.resolve()),
        "error": "",
    }


def save_batch_summary(rows: list[dict[str, object]], path: Path) -> None:
    """Сохранить общую сводку успешных и ошибочных записей датасета.

    Args:
        rows: Список словарей, возвращённых ``process_record`` или созданных
            обработчиком ошибок.
        path: Путь ``batch_summary.csv``.

    Фиксированный порядок колонок делает файл предсказуемым для Excel и
    будущего UI-экрана со списком результатов.
    """
    fieldnames = [
        "record",
        "status",
        "samples",
        "channels",
        "sampling_rate_hz",
        "segments",
        "age",
        "sex",
        "diagnosis_codes",
        "result_folder",
        "error",
    ]
    with path.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    """Разобрать аргументы CLI и пакетно обработать выбранные записи.

    Последовательность:

    1. Прочитать параметры командной строки.
    2. Загрузить одну указанную запись либо найти все пары в папке.
    3. Если файлов нет, создать демонстрационную ЭКГ.
    4. Обработать записи независимо, не останавливая пакет из-за одной ошибки.
    5. Сохранить ``batch_summary.csv`` и вернуть ненулевой код, если не удалось
       обработать ни одной записи.

    Для UI эту функцию вызывать не следует. Интерфейс должен напрямую связать
    свои кнопки с ``discover_mat_records``, ``load_requested_record`` и
    ``process_record``.
    """
    parser = argparse.ArgumentParser(
        description="Автопоиск .mat + .hea, многоканальная обработка и сегментация ЭКГ"
    )
    parser.add_argument(
        "--record",
        help="Одна запись: путь к .mat, .hea или имя без расширения; также поддерживается WFDB .dat",
    )
    parser.add_argument(
        "--input",
        help="Папка датасета. По умолчанию — папка, где находится main.py",
    )
    parser.add_argument("--recursive", action="store_true", help="Искать пары также во вложенных папках")
    parser.add_argument("--duration", type=float, default=30.0, help="Секунд из каждой записи (0 = вся запись)")
    parser.add_argument("--limit", type=int, help="Обработать только первые N найденных записей")
    parser.add_argument("--channels", type=int, default=3, help="Каналы синтетического примера")
    parser.add_argument("--output", default="results", help="Каталог результатов")
    args = parser.parse_args()

    # Ноль в CLI означает отсутствие ограничения длительности.
    duration = None if args.duration <= 0 else args.duration
    output_root = Path(args.output).expanduser().resolve()
    output_root.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, object]] = []

    # Режим одной записи и режим обхода папки используют общий формат ECGRecord.
    if args.record:
        records = [load_requested_record(args.record, duration)]
    else:
        input_dir = (
            Path(args.input).expanduser().resolve()
            if args.input
            else Path(__file__).resolve().parent
        )
        pairs = discover_mat_records(input_dir, recursive=args.recursive)
        if args.limit is not None:
            pairs = pairs[: max(args.limit, 0)]
        if pairs:
            print(f"Найдено пар .mat + .hea: {len(pairs)} в {input_dir}")
            records = []
            for mat_path, hea_path in pairs:
                try:
                    records.append(load_mat_record(mat_path, hea_path, duration))
                except Exception as error:  # continue through a dataset and report the bad record
                    print(f"[{mat_path.stem}] Ошибка загрузки: {error}")
                    rows.append(
                        {
                            "record": mat_path.stem,
                            "status": "load_error",
                            "samples": "",
                            "channels": "",
                            "sampling_rate_hz": "",
                            "segments": "",
                            "age": "",
                            "sex": "",
                            "diagnosis_codes": "",
                            "result_folder": "",
                            "error": str(error),
                        }
                    )
        else:
            print(
                f"В {input_dir} не найдено пар .mat + .hea; "
                "запускается синтетический пример."
            )
            records = [synthetic_record(args.duration if args.duration > 0 else 30.0, args.channels)]

    # Ошибка одной записи фиксируется в сводке, но не останавливает весь датасет.
    for record in records:
        try:
            rows.append(process_record(record, output_root))
        except Exception as error:  # one damaged channel must not stop the whole dataset
            print(f"[{record.name}] Ошибка обработки: {error}")
            rows.append(
                {
                    "record": record.name,
                    "status": "process_error",
                    "samples": record.signals.shape[0],
                    "channels": record.signals.shape[1],
                    "sampling_rate_hz": record.sampling_rate,
                    "segments": "",
                    "age": record.metadata.get("age", ""),
                    "sex": record.metadata.get("sex", ""),
                    "diagnosis_codes": record.metadata.get("dx", ""),
                    "result_folder": "",
                    "error": str(error),
                }
            )

    save_batch_summary(rows, output_root / "batch_summary.csv")
    successful = sum(row["status"] == "ok" for row in rows)
    print(f"Готово: успешно {successful} из {len(rows)}. Сводка: {output_root / 'batch_summary.csv'}")
    if rows and successful == 0:
        raise SystemExit(1)


if __name__ == "__main__":
    main()