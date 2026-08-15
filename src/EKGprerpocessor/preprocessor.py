"""Медицинская и спектральная предобработка многоканальной ЭКГ.

Модуль принимает только числовой массив и не читает файлы. Такое разделение
важно для UI: интерфейс сначала загружает запись через ``dataset_io.py``, затем
передаёт ``record.signals`` в :class:`Preprocessor` и получает один объект
:class:`PreprocessorOutput` со всеми результатами.

Публичные точки входа для UI:

* ``Preprocessor(...)`` — создать обработчик с параметрами записи;
* ``processor.process_signals(signals)`` — выполнить полный анализ;
* ``processor(signals)`` — короткая форма того же вызова.

Остальные методы являются этапами алгоритма. Методы с начальным ``_`` считаются
внутренними и не должны вызываться экраном UI напрямую.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Optional, Tuple

import neurokit2 as nk
import numpy as np
import pywt
from scipy import signal
from scipy.integrate import trapezoid
from skimage.exposure import equalize_hist


@dataclass
class PreprocessorOutput:
    """Контейнер всех результатов обработки одной записи.

    Словари верхнего уровня используют ключи ``channel_0``, ``channel_1`` и
    далее. Все сигнальные массивы используют последнюю ось для каналов.

    Attributes:
        feature_timestamps: Индексы P/Q/R/S/T-пиков, начал и окончаний волн.
        feature_values: Длительности, амплитуды, ЧСС и частотные признаки.
        feature_statistics: ``count/median/minimum/maximum`` каждого признака.
        segment_boundaries: Строки ``[beat, start, end_exclusive]`` для частей
            P, QRS, T, PQ, ST, QT и RR.
        segment_frequency_features: Подробные признаки каждого фрагмента.
        segment_frequency_bands_hz: Ожидаемые частотные полосы сегментов.
        svalues: Проверенный исходный сигнал ``[Time, Channels]``.
        clean_svalues: Очищенный сигнал той же формы.
        spectrograms: Мощность STFT ``[TimeBins, FreqBins, Channels]``.
        complex_stft: Комплексные коэффициенты STFT с фазой.
        wavelet_spectrogram: Мощность CWT, приведённая к форме спектрограммы.
        equalized_spectrogram: Контрастно-нормализованная STFT для отображения.
        reconstructed_svalues: Сигнал после обратного ISTFT.
        frequencies: Ось частот спектрограмм, Гц.
        spectrogram_times: Ось времени спектрограмм, секунды.
        reconstruction_rmse: Ошибка STFT → ISTFT отдельно по каждому каналу.

    Для UI этот объект является источником графиков, таблиц и показателей. Поля
    могут содержать ``None`` только при ручном создании объекта; после вызова
    ``process_signals`` они заполнены.
    """

    feature_timestamps: Dict[str, Dict[str, np.ndarray]]
    feature_values: Dict[str, Dict[str, np.ndarray]]
    feature_statistics: Dict[str, Dict[str, Dict[str, float]]]
    segment_boundaries: Dict[str, Dict[str, np.ndarray]]
    segment_frequency_features: Dict[str, Dict[str, Dict[str, np.ndarray]]]
    segment_frequency_bands_hz: Dict[str, Tuple[float, float]]
    svalues: Optional[np.ndarray] = None
    clean_svalues: Optional[np.ndarray] = None
    spectrograms: Optional[np.ndarray] = None
    complex_stft: Optional[np.ndarray] = None
    wavelet_spectrogram: Optional[np.ndarray] = None
    equalized_spectrogram: Optional[np.ndarray] = None
    reconstructed_svalues: Optional[np.ndarray] = None
    frequencies: Optional[np.ndarray] = None
    spectrogram_times: Optional[np.ndarray] = None
    reconstruction_rmse: Optional[np.ndarray] = None


class Preprocessor:
    """Полностью обработать одно- или многоканальную ЭКГ.

    Каждый канал анализируется независимо, поскольку функции NeuroKit2 и SciPy
    работают с одномерным сигналом. Затем результаты объединяются по оси
    каналов. Ожидаемая форма входа — ``[Time, Channels]``.
    """

    SEGMENT_FREQUENCY_BANDS_HZ: Dict[str, Tuple[float, float]] = {
        "P_wave": (8.0, 10.0),
        "QRS_complex": (10.0, 40.0),
        "T_wave": (5.0, 8.0),
        "PQ_interval": (5.0, 10.0),
        "ST_segment": (0.5, 5.0),
        "QT_interval": (1.0, 5.0),
        "RR_interval": (0.5, 3.0),
    }

    def __init__(
        self,
        sampling_rate: int,
        nperseg: int = 256,
        noverlap: int = 128,
        max_frequency: float = 40.0,
    ) -> None:
        """Настроить параметры временно-частотного анализа.

        Args:
            sampling_rate: Частота дискретизации ЭКГ в герцах.
            nperseg: Размер окна STFT в отсчётах.
            noverlap: Перекрытие соседних окон STFT в отсчётах.
            max_frequency: Верхняя частота, сохраняемая для анализа и UI.

        Raises:
            ValueError: Если частота неположительная или перекрытие окна
                несовместимо с ``nperseg``.

        Для UI значения обычно берутся автоматически из ``ECGRecord``; давать
        пользователю менять их стоит только в расширенных настройках.
        """
        if sampling_rate <= 0:
            raise ValueError("sampling_rate must be positive")
        if not 0 <= noverlap < nperseg:
            raise ValueError("Expected 0 <= noverlap < nperseg")
        self.sampling_rate = int(sampling_rate)
        self.nperseg = int(nperseg)
        self.noverlap = int(noverlap)
        self.max_frequency = min(float(max_frequency), self.sampling_rate / 2.0)

    @staticmethod
    def _validate(svalues: np.ndarray) -> np.ndarray:
        """Проверить сигнал и привести его к двумерной форме.

        Args:
            svalues: Сигнал ``[Time]`` либо ``[Time, Channels]``.

        Returns:
            Массив ``float`` формы ``[Time, Channels]``. Одномерный вход
            автоматически становится одноканальным.

        Raises:
            ValueError: Для неверной размерности, короткой записи, ``NaN`` или
                бесконечных значений. UI может показать это как ошибку файла.
        """
        values = np.asarray(svalues, dtype=float)
        if values.ndim == 1:
            values = values[:, None]
        if values.ndim != 2:
            raise ValueError("svalues must have shape (time, channels)")
        if values.shape[0] < 16 or values.shape[1] < 1:
            raise ValueError("ECG must contain at least 16 samples and one channel")
        if not np.isfinite(values).all():
            raise ValueError("ECG contains NaN or infinite values")
        return values

    @staticmethod
    def _finite_indices(values: Any) -> np.ndarray:
        """Оставить только конечные индексы, найденные NeuroKit2.

        NeuroKit2 заполняет ненайденные точки значением ``NaN``. Эта функция
        удаляет такие элементы и возвращает целочисленные индексы отсчётов.
        """
        arr = np.asarray(values if values is not None else [], dtype=float).reshape(-1)
        return arr[np.isfinite(arr)].astype(int)

    @staticmethod
    def _amplitudes(ecg: np.ndarray, indices: Any) -> np.ndarray:
        """Получить амплитуды ЭКГ в найденных точках.

        Некорректные и выходящие за границы индексы безопасно отбрасываются.
        Например, так формируются ``P_amplitude`` и ``R_amplitude``.
        """
        idx = Preprocessor._finite_indices(indices)
        idx = idx[(idx >= 0) & (idx < ecg.size)]
        return ecg[idx]

    @staticmethod
    def _aligned_wave(waves: Dict[str, Any], name: str, size: int) -> np.ndarray:
        """Выровнять массив границ волны относительно массива R-пиков.

        Args:
            waves: Словарь результата ``nk.ecg_delineate``.
            name: Имя поля NeuroKit2, например ``ECG_P_Onsets``.
            size: Число R-пиков и ожидаемая длина результата.

        Returns:
            Массив длины ``size``. Недостающие значения заполнены ``NaN``.
            Выравнивание позволяет сопоставить границы одному сердечному циклу.
        """
        result = np.full(size, np.nan, dtype=float)
        raw = np.asarray(waves.get(name, []), dtype=float).reshape(-1)
        result[: min(size, raw.size)] = raw[:size]
        return result

    @staticmethod
    def _segment_pairs(starts: np.ndarray, ends: np.ndarray, size: int) -> np.ndarray:
        """Собрать корректные пары начала и конца сегмента ЭКГ.

        Args:
            starts: Начальные индексы сегментов, выровненные по ударам.
            ends: Конечные индексы сегментов.
            size: Полная длина канала в отсчётах.

        Returns:
            Массив формы ``[Segments, 3]`` со столбцами
            ``beat_index, start, end_exclusive``. Ненайденные и неправильные
            границы отбрасываются.
        """
        count = min(starts.size, ends.size)
        rows = []
        for beat_index in range(count):
            start = starts[beat_index]
            end = ends[beat_index]
            if np.isfinite(start) and np.isfinite(end):
                left, right = int(start), int(end)
                if 0 <= left < right <= size:
                    rows.append((beat_index, left, right))
        return np.asarray(rows, dtype=int).reshape(-1, 3)

    def _frequency_features(
        self,
        channel: np.ndarray,
        boundaries: np.ndarray,
        frequency_band: Tuple[float, float],
    ) -> Dict[str, np.ndarray]:
        """Рассчитать признаки каждого уже выделенного фрагмента ЭКГ.

        Для каждого P/QRS/T/PQ/ST/QT/RR-фрагмента строится периодограмма.
        Доминирующая частота ищется в общем допустимом диапазоне, а ``band_power``
        интегрируется только в ожидаемой полосе конкретного сегмента.

        Args:
            channel: Очищенный одномерный канал ЭКГ.
            boundaries: Границы ``[beat, start, end_exclusive]``.
            frequency_band: Ожидаемая полоса ``(low_hz, high_hz)``.

        Returns:
            Словарь одинаковых по длине массивов: номер удара, границы,
            длительность, доминирующая частота, мощность полосы и амплитудные
            статистики. Из него UI может построить таблицу по ударам.
        """
        values: Dict[str, list[float]] = {
            "beat_index": [],
            "start_sample": [],
            "end_sample": [],
            "duration_s": [],
            "dominant_frequency_hz": [],
            "band_power": [],
            "median": [],
            "minimum": [],
            "maximum": [],
        }
        low, high = frequency_band
        high = min(high, self.sampling_rate / 2.0)
        # Каждый сегмент анализируется отдельно, чтобы не смешивать разные удары.
        for beat_index, start, end in boundaries:
            part = channel[start:end]
            if part.size < 2:
                continue
            # Zero-padding увеличивает плотность частотной сетки коротких волн.
            nfft = max(256, 2 ** int(np.ceil(np.log2(part.size))) * 4)
            frequencies, power = signal.periodogram(
                part,
                fs=self.sampling_rate,
                window="hann",
                detrend="constant",
                nfft=nfft,
                scaling="density",
            )
            useful = (frequencies >= 0.5) & (frequencies <= self.max_frequency)
            dominant = (
                float(frequencies[useful][np.argmax(power[useful])])
                if np.any(useful)
                else float("nan")
            )
            band = (frequencies >= low) & (frequencies <= high)
            band_power = (
                float(trapezoid(power[band], frequencies[band]))
                if np.count_nonzero(band) >= 2
                else float("nan")
            )
            values["beat_index"].append(float(beat_index))
            values["start_sample"].append(float(start))
            values["end_sample"].append(float(end))
            values["duration_s"].append(float((end - start) / self.sampling_rate))
            values["dominant_frequency_hz"].append(dominant)
            values["band_power"].append(band_power)
            values["median"].append(float(np.median(part)))
            values["minimum"].append(float(np.min(part)))
            values["maximum"].append(float(np.max(part)))
        return {name: np.asarray(raw, dtype=float) for name, raw in values.items()}

    def _features_one_channel(
        self, channel: np.ndarray
    ) -> Tuple[
        np.ndarray,
        Dict[str, np.ndarray],
        Dict[str, np.ndarray],
        Dict[str, np.ndarray],
        Dict[str, Dict[str, np.ndarray]],
    ]:
        """Очистить и морфологически разобрать один канал ЭКГ.

        Алгоритм выполняет пять этапов: фильтрацию, поиск R-пиков, DWT-разметку
        волн, построение границ сегментов и вычисление признаков.

        Args:
            channel: Одномерный сигнал одного отведения.

        Returns:
            Кортеж ``(clean, timestamps, values, segments, segment_features)``:

            * ``clean`` — очищенный канал;
            * ``timestamps`` — индексы характерных точек;
            * ``values`` — признаки уровня канала;
            * ``segments`` — границы частей ЭКГ;
            * ``segment_features`` — признаки каждого отдельного фрагмента.

        Если DWT-разметка не удалась, функция не прерывает весь датасет: R-пики
        остаются, а зависимые от P/QRS/T результаты будут пустыми.
        """
        # Шаг 1: подавление дрейфа изолинии и высокочастотного шума.
        clean = nk.ecg_clean(channel, sampling_rate=self.sampling_rate, method="neurokit")
        # Шаг 2: R-пики являются опорными точками каждого сердечного цикла.
        _, peaks = nk.ecg_peaks(clean, sampling_rate=self.sampling_rate)
        r_peaks = np.asarray(peaks.get("ECG_R_Peaks", []), dtype=int)

        # Шаг 3: DWT ищет P/Q/S/T и начала/окончания волн вокруг R-пиков.
        waves: Dict[str, Any] = {}
        if r_peaks.size >= 3:
            try:
                _, waves = nk.ecg_delineate(
                    clean,
                    r_peaks,
                    sampling_rate=self.sampling_rate,
                    method="dwt",
                )
            except (ValueError, IndexError, TypeError):
                waves = {}

        # Отдельный словарь удобен для нанесения маркеров на интерактивный график UI.
        timestamps = {
            "R_peaks": r_peaks,
            "P_peaks": self._finite_indices(waves.get("ECG_P_Peaks")),
            "Q_peaks": self._finite_indices(waves.get("ECG_Q_Peaks")),
            "S_peaks": self._finite_indices(waves.get("ECG_S_Peaks")),
            "T_peaks": self._finite_indices(waves.get("ECG_T_Peaks")),
            "P_onsets": self._finite_indices(waves.get("ECG_P_Onsets")),
            "P_offsets": self._finite_indices(waves.get("ECG_P_Offsets")),
            "R_onsets": self._finite_indices(waves.get("ECG_R_Onsets")),
            "R_offsets": self._finite_indices(waves.get("ECG_R_Offsets")),
            "T_onsets": self._finite_indices(waves.get("ECG_T_Onsets")),
            "T_offsets": self._finite_indices(waves.get("ECG_T_Offsets")),
        }

        wave_count = r_peaks.size
        p_onsets = self._aligned_wave(waves, "ECG_P_Onsets", wave_count)
        p_offsets = self._aligned_wave(waves, "ECG_P_Offsets", wave_count)
        r_onsets = self._aligned_wave(waves, "ECG_R_Onsets", wave_count)
        r_offsets = self._aligned_wave(waves, "ECG_R_Offsets", wave_count)
        t_onsets = self._aligned_wave(waves, "ECG_T_Onsets", wave_count)
        t_offsets = self._aligned_wave(waves, "ECG_T_Offsets", wave_count)

        # Шаг 4: формируем медицинские интервалы из найденных границ.
        segments = {
            "P_wave": self._segment_pairs(p_onsets, p_offsets, clean.size),
            "QRS_complex": self._segment_pairs(r_onsets, r_offsets, clean.size),
            "T_wave": self._segment_pairs(t_onsets, t_offsets, clean.size),
            "PQ_interval": self._segment_pairs(p_onsets, r_onsets, clean.size),
            "ST_segment": self._segment_pairs(r_offsets, t_onsets, clean.size),
            "QT_interval": self._segment_pairs(r_onsets, t_offsets, clean.size),
            "RR_interval": (
                np.column_stack(
                    [
                        np.arange(max(r_peaks.size - 1, 0), dtype=int),
                        r_peaks[:-1],
                        r_peaks[1:],
                    ]
                ).reshape(-1, 3)
                if r_peaks.size > 1
                else np.empty((0, 3), dtype=int)
            ),
        }
        # Шаг 5: анализируем амплитуду и спектр внутри каждого сегмента.
        segment_features = {
            name: self._frequency_features(
                clean,
                boundaries,
                self.SEGMENT_FREQUENCY_BANDS_HZ[name],
            )
            for name, boundaries in segments.items()
        }

        values = {
            "RR_s": segment_features["RR_interval"]["duration_s"],
            "PQ_s": segment_features["PQ_interval"]["duration_s"],
            "QRS_s": segment_features["QRS_complex"]["duration_s"],
            "QT_s": segment_features["QT_interval"]["duration_s"],
            "ST_level": segment_features["ST_segment"]["median"],
            "P_amplitude": self._amplitudes(clean, waves.get("ECG_P_Peaks")),
            "R_amplitude": self._amplitudes(clean, r_peaks),
            "T_amplitude": self._amplitudes(clean, waves.get("ECG_T_Peaks")),
        }
        rr = values["RR_s"]
        values["heart_rate_bpm"] = 60.0 / rr[rr > 0] if rr.size else np.array([])
        for segment_name, metrics in segment_features.items():
            values[f"{segment_name}_dominant_frequency_hz"] = metrics[
                "dominant_frequency_hz"
            ]
            values[f"{segment_name}_band_power"] = metrics["band_power"]
        return clean, timestamps, values, segments, segment_features

    @staticmethod
    def _statistics(values: Dict[str, np.ndarray]) -> Dict[str, Dict[str, float]]:
        """Свернуть массивы признаков одного канала в четыре статистики.

        ``NaN`` и бесконечности исключаются. Для пустого признака возвращается
        ``count=0`` и ``NaN`` в остальных полях. Такой единый формат удобно
        показывать в сравнительной таблице каналов UI.
        """
        result: Dict[str, Dict[str, float]] = {}
        for name, raw in values.items():
            x = np.asarray(raw, dtype=float)
            x = x[np.isfinite(x)]
            result[name] = {
                "count": float(x.size),
                "median": float(np.median(x)) if x.size else float("nan"),
                "minimum": float(np.min(x)) if x.size else float("nan"),
                "maximum": float(np.max(x)) if x.size else float("nan"),
            }
        return result

    def features(
        self, svalues: np.ndarray
    ) -> Tuple[
        np.ndarray,
        Dict[str, Dict[str, np.ndarray]],
        Dict[str, Dict[str, np.ndarray]],
        Dict[str, Dict[str, np.ndarray]],
        Dict[str, Dict[str, Dict[str, np.ndarray]]],
    ]:
        """Извлечь морфологические признаки из всех каналов.

        Args:
            svalues: Уже проверенный сигнал ``[Time, Channels]``.

        Returns:
            Очищенный многоканальный сигнал и четыре словаря результатов,
            сгруппированных по ключам ``channel_N``.

        Метод последовательно вызывает ``_features_one_channel`` для каждого
        отведения, после чего объединяет очищенные каналы через ``np.stack``.
        UI обычно вызывает не этот промежуточный метод, а ``process_signals``.
        """
        clean_channels = []
        all_timestamps: Dict[str, Dict[str, np.ndarray]] = {}
        all_values: Dict[str, Dict[str, np.ndarray]] = {}
        all_segments: Dict[str, Dict[str, np.ndarray]] = {}
        all_segment_features: Dict[str, Dict[str, Dict[str, np.ndarray]]] = {}
        for channel_index in range(svalues.shape[1]):
            clean, timestamps, values, segments, segment_features = self._features_one_channel(
                svalues[:, channel_index]
            )
            key = f"channel_{channel_index}"
            clean_channels.append(clean)
            all_timestamps[key] = timestamps
            all_values[key] = values
            all_segments[key] = segments
            all_segment_features[key] = segment_features
        return (
            np.stack(clean_channels, axis=-1),
            all_timestamps,
            all_values,
            all_segments,
            all_segment_features,
        )

    def _spectrogram_one_channel(
        self, channel: np.ndarray
    ) -> Tuple[
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
    ]:
        """Построить STFT/CWT и восстановить один канал через ISTFT.

        Args:
            channel: Очищенный одномерный канал ЭКГ.

        Returns:
            Семь массивов: мощность STFT, комплексная STFT, мощность CWT,
            эквализованная STFT, восстановленный сигнал, ось частот и ось
            времени. Спектрограммы ориентированы как ``[TimeBins, FreqBins]``.

        Комплексная STFT сохраняется отдельно, потому что только она содержит
        фазу, необходимую для точного обратного преобразования.
        """
        # Для короткой записи размер окна автоматически уменьшается.
        segment = min(self.nperseg, channel.size)
        overlap = min(self.noverlap, segment - 1)
        frequencies, times, zxx = signal.stft(
            channel,
            fs=self.sampling_rate,
            nperseg=segment,
            noverlap=overlap,
            boundary="zeros",
            padded=True,
        )
        # В UI показывается только медицински интересующая часть частотной оси.
        keep = frequencies <= self.max_frequency
        displayed_zxx = zxx[keep]
        power = (np.abs(displayed_zxx) ** 2).T

        # ISTFT использует полную (не обрезанную) комплексную матрицу zxx.
        _, restored = signal.istft(
            zxx,
            fs=self.sampling_rate,
            nperseg=segment,
            noverlap=overlap,
            boundary=True,
        )
        restored = restored[: channel.size]
        if restored.size < channel.size:
            restored = np.pad(restored, (0, channel.size - restored.size))

        # CWT вычисляется на частотах, совпадающих с отображаемой сеткой STFT.
        target_frequencies = frequencies[keep]
        positive = np.maximum(target_frequencies, self.sampling_rate / channel.size)
        scales = pywt.central_frequency("morl") * self.sampling_rate / positive
        cwt, _ = pywt.cwt(channel, scales, "morl", sampling_period=1 / self.sampling_rate)
        sample_positions = np.clip(np.rint(times * self.sampling_rate).astype(int), 0, channel.size - 1)
        wavelet = (np.abs(cwt[:, sample_positions]) ** 2).T

        # Эквализация улучшает контраст изображения, но не меняет исходный сигнал.
        db = 10.0 * np.log10(power + 1e-12)
        equalized = equalize_hist(db)
        return power, displayed_zxx.T, wavelet, equalized, restored, target_frequencies, times

    def spectrogram(
        self, clean_svalues: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Выполнить спектральный анализ всех каналов и объединить результаты.

        Args:
            clean_svalues: Очищенная ЭКГ ``[Time, Channels]``.

        Returns:
            STFT, комплексная STFT, CWT и эквализованная STFT формы
            ``[TimeBins, FreqBins, Channels]``; восстановленный сигнал
            ``[Time, Channels]``; общие оси частот и времени.

        Все каналы имеют одну длину и одинаковые параметры STFT, поэтому их
        спектрограммы можно безопасно объединить по последней оси.
        """
        powers, complexes, wavelets, equalized, restored = [], [], [], [], []
        frequencies = times = None
        for channel_index in range(clean_svalues.shape[1]):
            power, zxx, wavelet, eq, reconstructed, frequencies, times = (
                self._spectrogram_one_channel(clean_svalues[:, channel_index])
            )
            powers.append(power)
            complexes.append(zxx)
            wavelets.append(wavelet)
            equalized.append(eq)
            restored.append(reconstructed)
        return (
            np.stack(powers, axis=-1),
            np.stack(complexes, axis=-1),
            np.stack(wavelets, axis=-1),
            np.stack(equalized, axis=-1),
            np.stack(restored, axis=-1),
            np.asarray(frequencies),
            np.asarray(times),
        )

    def process_signals(self, svalues: np.ndarray) -> PreprocessorOutput:
        """Запустить полный конвейер обработки — главная функция для UI.

        Args:
            svalues: Исходная ЭКГ формы ``[Time]`` или ``[Time, Channels]``.

        Returns:
            :class:`PreprocessorOutput` со всеми сигналами, сегментами,
            признаками, спектрограммами и ошибкой восстановления.

        Raises:
            ValueError: Если входной массив не прошёл проверку.

        UI может запускать эту функцию в фоновом потоке, показывать индикатор
        прогресса, а после завершения передавать отдельные поля результата на
        экраны «Сигнал», «Сегменты», «Спектр» и «Статистика».
        """
        # 1. Проверка формы и качества входных значений.
        values = self._validate(svalues)
        # 2. Очистка, разметка P–QRS–T и вычисление медицинских признаков.
        clean, timestamps, feature_values, segments, segment_features = self.features(values)
        # 3. STFT, CWT, эквализация и обратное восстановление каждого канала.
        spect, complex_stft, wavelet, equalized, restored, frequencies, times = (
            self.spectrogram(clean)
        )
        # 4. Компактные статистики нужны для сравнения отведений в таблице.
        statistics = {
            channel: self._statistics(channel_values)
            for channel, channel_values in feature_values.items()
        }
        # 5. RMSE проверяет техническую корректность пары STFT/ISTFT.
        rmse = np.sqrt(np.mean((clean - restored) ** 2, axis=0))
        return PreprocessorOutput(
            feature_timestamps=timestamps,
            feature_values=feature_values,
            feature_statistics=statistics,
            segment_boundaries=segments,
            segment_frequency_features=segment_features,
            segment_frequency_bands_hz=dict(self.SEGMENT_FREQUENCY_BANDS_HZ),
            svalues=values,
            clean_svalues=clean,
            spectrograms=spect,
            complex_stft=complex_stft,
            wavelet_spectrogram=wavelet,
            equalized_spectrogram=equalized,
            reconstructed_svalues=restored,
            frequencies=frequencies,
            spectrogram_times=times,
            reconstruction_rmse=rmse,
        )

    def __call__(self, svalues: np.ndarray) -> PreprocessorOutput:
        """Короткая запись вызова ``process_signals``.

        ``processor(signals)`` полностью эквивалентно
        ``processor.process_signals(signals)``. Для UI явный второй вариант
        обычно понятнее, но оба возвращают одинаковый результат.
        """
        return self.process_signals(svalues)