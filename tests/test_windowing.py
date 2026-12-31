"""Windowing tests: counts, starts, overlap semantics, recording isolation."""

import numpy as np
import pandas as pd
import pytest

from evalcontract.windowing import build_windows_for_manifest, make_windows, window_starts


def test_window_starts_formula_and_partial_drop():
    starts = window_starts(10000, 2048, 0.5)
    # step 1024; last start 7168 ends at 9216; remainder dropped
    assert starts.tolist() == [0, 1024, 2048, 3072, 4096, 5120, 6144, 7168]


def test_no_windows_when_signal_shorter_than_window():
    X, starts = make_windows(np.arange(1000.0), window_length=2048, overlap_fraction=0.5)
    assert X.shape == (0, 2048)
    assert len(starts) == 0


def test_zero_overlap_windows_are_disjoint_and_reconstruct():
    signal = np.arange(4096.0)
    X, starts = make_windows(signal, window_length=2048, overlap_fraction=0.0)
    assert starts.tolist() == [0, 2048]
    assert np.array_equal(X[0], signal[:2048])
    assert np.array_equal(X[1], signal[2048:])


def test_half_overlap_shares_exactly_half():
    signal = np.arange(3072.0)
    X, _ = make_windows(signal, window_length=2048, overlap_fraction=0.5)
    assert X.shape == (2, 2048)
    assert np.array_equal(X[0][1024:], X[1][:1024])


@pytest.mark.parametrize("overlap", [-0.1, 1.0, 1.5])
def test_invalid_overlap_raises(overlap):
    with pytest.raises(ValueError):
        make_windows(np.arange(3000.0), window_length=100, overlap_fraction=overlap)


def test_build_windows_for_manifest_keeps_recording_metadata():
    manifest = pd.DataFrame(
        [
            {"recording_id": "r0", "dataset": "cwru", "label": "inner",
             "bearing_id": "b0", "condition": "0", "repetition": 1},
            {"recording_id": "r1", "dataset": "cwru", "label": "ball",
             "bearing_id": "b1", "condition": "1", "repetition": 1},
        ]
    )
    signals = {"r0": np.arange(3000.0), "r1": np.arange(2500.0)}
    X, windows = build_windows_for_manifest(
        manifest, signals, window_lengths={"cwru": 2048}, overlap_fraction=0.5
    )
    # r0: starts 0, 1024 -> 2 windows (second ends 3072 > 3000? no: 1024+2048=3072>3000 -> 1)
    # r1: start 0 only -> 1 window. Total 2.
    assert X.shape == (2, 2048)
    assert windows["recording_id"].tolist() == ["r0", "r1"]
    assert windows["start"].tolist() == [0, 0]
    assert windows["label"].tolist() == ["inner", "ball"]
    assert windows["window_id"].tolist() == ["r0_w0", "r1_w0"]
