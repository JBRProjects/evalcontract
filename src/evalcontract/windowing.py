"""Window extraction from single-recording signals.

Windows never cross a recording boundary (each recording is windowed
separately); the final partial window is dropped. Step size is
``round(window_length * (1 - overlap_fraction))`` clamped to >= 1.
"""

import numpy as np
import pandas as pd

_PASSTHROUGH = [
    "recording_id", "dataset", "damage_source", "label",
    "bearing_id", "condition", "repetition", "fault_size",
]


def _validate(window_length: int, overlap_fraction: float) -> int:
    if window_length <= 0:
        raise ValueError(f"window_length must be positive, got {window_length}")
    if not 0.0 <= overlap_fraction < 1.0:
        raise ValueError(f"overlap_fraction must be in [0, 1), got {overlap_fraction}")
    return max(1, round(window_length * (1.0 - overlap_fraction)))


def window_starts(n_samples: int, window_length: int, overlap_fraction: float = 0.5) -> np.ndarray:
    step = _validate(window_length, overlap_fraction)
    if n_samples < window_length:
        return np.empty(0, dtype=int)
    return np.arange(0, n_samples - window_length + 1, step, dtype=int)


def make_windows(signal, *, window_length: int, overlap_fraction: float = 0.5):
    """Return (windows array (n, window_length), starts array) for one signal."""
    signal = np.asarray(signal).ravel()
    starts = window_starts(len(signal), window_length, overlap_fraction)
    if len(starts) == 0:
        return np.empty((0, window_length), dtype=signal.dtype), starts
    windows = np.stack([signal[s:s + window_length] for s in starts])
    return windows, starts


def build_windows_for_manifest(
    manifest: pd.DataFrame,
    signals: dict,
    *,
    window_lengths: dict,
    overlap_fraction: float = 0.5,
):
    """Window every recording in ``manifest`` using ``signals[recording_id]``.

    Returns (X, windows_df) where windows_df has ``window_id`` and ``start``
    plus whichever manifest metadata columns are present.
    """
    blocks = []
    meta_rows = []
    first_length = None
    for _, row in manifest.iterrows():
        recording_id = str(row["recording_id"])
        dataset = str(row["dataset"])
        if recording_id not in signals:
            raise KeyError(f"no signal supplied for recording {recording_id!r}")
        length = window_lengths[dataset]
        first_length = length if first_length is None else first_length
        windows, starts = make_windows(
            signals[recording_id], window_length=length,
            overlap_fraction=overlap_fraction,
        )
        blocks.append(windows)
        for i, start in enumerate(starts):
            meta = {"window_id": f"{recording_id}_w{i}", "start": int(start)}
            for col in _PASSTHROUGH:
                if col in manifest.columns:
                    meta[col] = row[col]
            meta_rows.append(meta)
    if blocks and any(len(b) for b in blocks):
        X = np.vstack([b for b in blocks if len(b)])
    else:
        X = np.empty((0, first_length or 0))
    return X, pd.DataFrame(meta_rows)
