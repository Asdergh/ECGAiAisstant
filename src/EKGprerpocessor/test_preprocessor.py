import neurokit2 as nk
import numpy as np
from scipy.io import savemat

from dataset_io import discover_mat_records, load_mat_record
from preprocessor import Preprocessor


def test_multichannel_shapes_and_reconstruction() -> None:
    fs = 250
    x = nk.ecg_simulate(duration=20, sampling_rate=fs, heart_rate=70, random_state=7)
    values = np.stack([x, x * 0.8], axis=-1)
    result = Preprocessor(fs)(values)

    assert result.clean_svalues.shape == values.shape
    assert result.reconstructed_svalues.shape == values.shape
    assert result.spectrograms.shape == result.wavelet_spectrogram.shape
    assert result.spectrograms.shape == result.equalized_spectrogram.shape
    assert result.spectrograms.shape[-1] == 2
    assert np.max(result.reconstruction_rmse) < 1e-10
    assert "RR_s" in result.feature_statistics["channel_0"]
    assert set(result.segment_boundaries["channel_0"]) == {
        "P_wave",
        "QRS_complex",
        "T_wave",
        "PQ_interval",
        "ST_segment",
        "QT_interval",
        "RR_interval",
    }
    assert result.segment_boundaries["channel_0"]["QRS_complex"].shape[1] == 3
    assert "band_power" in result.segment_frequency_features["channel_0"]["QRS_complex"]


def test_one_dimensional_input_becomes_one_channel() -> None:
    fs = 250
    x = nk.ecg_simulate(duration=15, sampling_rate=fs, random_state=11)
    result = Preprocessor(fs)(x)
    assert result.svalues.shape == (x.size, 1)


def test_mat_hea_discovery_loading_orientation_and_calibration(tmp_path) -> None:
    raw = np.arange(2000, dtype=np.int16).reshape(2, 1000)
    mat_path = tmp_path / "sample.mat"
    hea_path = tmp_path / "sample.hea"
    savemat(mat_path, {"val": raw})
    hea_path.write_text(
        "sample 2 250 1000\n"
        "sample.mat 16 1000/mV 16 0 0 0 0 I\n"
        "sample.mat 16 2000/mV 16 0 0 0 0 II\n",
        encoding="ascii",
    )

    pairs = discover_mat_records(tmp_path)
    assert pairs == [(mat_path, hea_path)]

    record = load_mat_record(mat_path, hea_path, duration=2.0)
    assert record.signals.shape == (500, 2)
    assert record.sampling_rate == 250
    assert record.channel_names == ["I", "II"]
    np.testing.assert_allclose(record.signals[10], [raw[0, 10] / 1000, raw[1, 10] / 2000])
