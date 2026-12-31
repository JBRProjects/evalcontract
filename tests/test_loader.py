"""Loader tests on tiny synthetic files (no real-data training)."""

import numpy as np
import pandas as pd
import pytest
from scipy.io import savemat

from evalcontract.loader import load_dataset_windows, load_signal


def _row(**kw):
    base = {
        "recording_id": "x", "dataset": "cwru", "label": "healthy",
        "bearing_id": "b", "condition": "0", "repetition": 1,
        "source_file": "97.mat", "fault_size": np.nan,
    }
    base.update(kw)
    return pd.Series(base)


def test_cwru_processed_cache_takes_precedence(tmp_path):
    proc = tmp_path / "cwru" / "97.npz"
    proc.parent.mkdir(parents=True)
    np.savez_compressed(proc, data=np.arange(5000, dtype=np.float32))
    row = _row()
    signal = load_signal(row, raw_root=tmp_path, processed_root=tmp_path)
    assert len(signal) == 5000


def test_cwru_raw_normal_resampled_and_fault_not(tmp_path):
    raw = tmp_path / "cwru"
    raw.mkdir()
    savemat(raw / "97.mat", {"X097_DE_time": np.arange(4800.0).reshape(-1, 1)})
    signal = load_signal(_row(), raw_root=tmp_path, processed_root=tmp_path / "none")
    assert len(signal) == 1200  # 48 kHz -> 12 kHz

    savemat(raw / "105.mat", {"X105_DE_time": np.arange(4800.0).reshape(-1, 1)})
    fault_row = _row(label="inner", source_file="105.mat", recording_id="cwru_105")
    signal = load_signal(fault_row, raw_root=tmp_path, processed_root=tmp_path / "none")
    assert len(signal) == 4800  # already 12 kHz


def test_hust_uses_data_variable_not_fs_shaft_frequency(tmp_path):
    raw = tmp_path / "hust"
    raw.mkdir()
    savemat(raw / "N400.mat", {"data": np.arange(10000.0).reshape(-1, 1), "fs": np.array([[25.0]])})
    row = _row(dataset="hust", label="healthy", source_file="N400.mat", recording_id="N400")
    signal = load_signal(row, raw_root=tmp_path, processed_root=tmp_path / "none")
    assert len(signal) == 10000


def test_pu_processed_npz_by_recording_stem(tmp_path):
    proc = tmp_path / "pu" / "KA01.npz"
    proc.parent.mkdir(parents=True)
    np.savez_compressed(proc, N15_M07_F10_KA01_1=np.arange(7000, dtype=np.float32))
    row = _row(
        dataset="pu", label="outer", bearing_id="KA01",
        recording_id="N15_M07_F10_KA01_1", source_file="N15_M07_F10_KA01_1.mat",
    )
    signal = load_signal(row, raw_root=tmp_path, processed_root=tmp_path)
    assert len(signal) == 7000


def test_pu_missing_processed_cache_raises_with_staging_hint(tmp_path):
    row = _row(dataset="pu", label="outer", bearing_id="KA01",
               recording_id="N15_M07_F10_KA01_1", source_file="N15_M07_F10_KA01_1.mat")
    with pytest.raises(FileNotFoundError, match="stage_pu"):
        load_signal(row, raw_root=tmp_path, processed_root=tmp_path)


def test_load_dataset_windows_end_to_end(tmp_path):
    raw = tmp_path / "hust"
    raw.mkdir()
    savemat(raw / "N400.mat", {"data": np.arange(10000.0).reshape(-1, 1), "fs": np.array([[25.0]])})
    manifest = pd.DataFrame(
        [_row(dataset="hust", label="healthy", source_file="N400.mat", recording_id="N400").to_dict()]
    )
    X, windows = load_dataset_windows(
        manifest, raw_root=tmp_path, processed_root=tmp_path / "none",
        window_lengths={"hust": 2048}, overlap_fraction=0.5,
    )
    # starts 0..7168 step 1024 -> 8 windows
    assert X.shape == (8, 2048)
    assert set(windows["recording_id"]) == {"N400"}
    assert windows["start"].max() + 2048 <= 10000
