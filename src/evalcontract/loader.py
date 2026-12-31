"""Load single-recording signals for manifest rows.

Sources (raw_dir / processed_dir layout mirrors data/raw, data/processed):
- CWRU: processed drive-end cache `processed/cwru/<num>.npz` if present
  (normal files already resampled 48 kHz -> 12 kHz at staging); otherwise
  raw `raw/cwru/<num>.mat` variable ``X<num>_DE_time``, with healthy
  (48 kHz) files resampled x1/4 here. Fault files are 12 kHz as recorded.
- PU: processed per-bearing cache `processed/pu/<CODE>.npz`, keyed by
  recording stem (vibration channel only, staged by scripts/stage_pu.py).
- HUST: raw `raw/hust/<file>.mat` variable ``data`` (steady-state
  vibration, 51.2 kHz). NB: HUST's ``fs`` variable is shaft frequency
  in Hz, not the sampling rate — never use it as fs.

Window lengths are the preregistration §7 (D3) matched-duration values.
No classifier training happens here.
"""

from pathlib import Path

import numpy as np
from scipy.io import loadmat
from scipy.signal import resample_poly

SAMPLING_RATES = {"cwru": 12000, "pu": 64000, "hust": 51200}
WINDOW_LENGTHS = {"cwru": 2048, "pu": 10923, "hust": 8738}
DEFAULT_OVERLAP = 0.5


def _cwru_number(source_file: str) -> int:
    stem = Path(source_file).stem
    digits = "".join(ch for ch in stem if ch.isdigit())
    return int(digits)


def load_signal(row, *, raw_root, processed_root) -> np.ndarray:
    dataset = str(row["dataset"])
    recording_id = str(row["recording_id"])
    raw_root = Path(raw_root)
    processed_root = Path(processed_root)

    if dataset == "cwru":
        num = _cwru_number(str(row["source_file"]))
        cached = processed_root / "cwru" / f"{num}.npz"
        if cached.exists():
            with np.load(cached) as z:
                return np.asarray(z["data"]).ravel()
        raw_path = raw_root / "cwru" / str(row["source_file"])
        data = loadmat(raw_path)
        signal = np.asarray(data[f"X{num:03d}_DE_time"]).ravel().astype(float)
        if str(row["label"]) == "healthy":
            # Normal baseline is 48 kHz; fault files are already 12 kHz.
            signal = resample_poly(signal, 1, 4)
        return signal

    if dataset == "pu":
        bearing = str(row["bearing_id"])
        cached = processed_root / "pu" / f"{bearing}.npz"
        if not cached.exists():
            raise FileNotFoundError(
                f"PU recording {recording_id}: processed cache {cached} missing; "
                "stage PU files with scripts/stage_pu.py first"
            )
        key = Path(str(row["source_file"])).stem
        with np.load(cached) as z:
            return np.asarray(z[key]).ravel()

    if dataset == "hust":
        raw_path = raw_root / "hust" / str(row["source_file"])
        data = loadmat(raw_path)
        return np.asarray(data["data"]).ravel()

    raise ValueError(f"unknown dataset {dataset!r}")


def load_dataset_windows(
    manifest,
    *,
    raw_root,
    processed_root,
    overlap_fraction: float = DEFAULT_OVERLAP,
    window_lengths: dict | None = None,
):
    """Load every recording in ``manifest`` and window it per §7 lengths."""
    from evalcontract.windowing import build_windows_for_manifest

    lengths = dict(WINDOW_LENGTHS)
    if window_lengths:
        lengths.update(window_lengths)
    signals = {
        str(row["recording_id"]): load_signal(
            row, raw_root=raw_root, processed_root=processed_root
        )
        for _, row in manifest.iterrows()
    }
    return build_windows_for_manifest(
        manifest, signals, window_lengths=lengths, overlap_fraction=overlap_fraction
    )
