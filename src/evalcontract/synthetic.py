"""Synthetic generator + retrieval diagnostics for Step-4 validation.

Windows nest in recordings, recordings in bearing x condition x repetition,
bearings carry one label — the same nesting as the PU manifest. Each window
feature vector (24 dims) is a sum of three disjoint-subspace signatures plus
noise, with separately controllable strengths:

    x = fault[label] * fault_strength
      + bearing[bearing_id] * s_bearing
      + recording[recording_id] * s_recording
      + N(0, noise)                       (dims 0-7 / 8-15 / 16-23)

Signature vectors are always drawn (unit scale) from the seeded RNG and only
then scaled, so changing a strength changes exactly one subspace. Pass
criteria for the validation run are frozen in docs/synthetic_criteria.md.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd

LABELS = ("healthy", "inner", "outer")
SUBSPACE_DIM = 8


@dataclass(frozen=True)
class SyntheticConfig:
    seed: int = 20261229
    bearings_per_label: int = 4
    conditions: tuple[str, ...] = ("C0", "C1", "C2")
    repetitions: tuple[int, ...] = (1, 2)
    windows_per_recording: int = 30
    fault_strength: float = 0.6
    noise: float = 1.0


def synthetic_manifest(config: SyntheticConfig) -> pd.DataFrame:
    rows = []
    for label in LABELS:
        for b in range(config.bearings_per_label):
            bearing = f"{label}_{b}"
            for condition in config.conditions:
                for rep in config.repetitions:
                    rows.append(
                        {
                            "recording_id": f"{bearing}|{condition}|{rep}",
                            "dataset": "pu",
                            "damage_source": "healthy" if label == "healthy" else "natural",
                            "label": label,
                            "bearing_id": bearing,
                            "condition": condition,
                            "repetition": rep,
                            "fault_size": np.nan,
                        }
                    )
    return pd.DataFrame(rows)


def generate_windows(
    manifest: pd.DataFrame,
    *,
    s_bearing: float,
    s_recording: float,
    config: SyntheticConfig,
) -> tuple[pd.DataFrame, np.ndarray]:
    """Return (window-level manifest, feature matrix) for one strength setting."""
    rng = np.random.default_rng(config.seed)
    labels = sorted(manifest["label"].unique())
    bearings = sorted(manifest["bearing_id"].unique())
    recordings = sorted(manifest["recording_id"].unique())
    fault_sig = {
        label: rng.standard_normal(SUBSPACE_DIM) for label in labels
    }
    bearing_sig = {
        bearing: rng.standard_normal(SUBSPACE_DIM) for bearing in bearings
    }
    recording_sig = {
        recording: rng.standard_normal(SUBSPACE_DIM) for recording in recordings
    }

    bearing_label = manifest.groupby("bearing_id")["label"].first().to_dict()
    rows = []
    vectors = []
    for _, rec in manifest.iterrows():
        base = np.concatenate(
            [
                fault_sig[rec["label"]] * config.fault_strength,
                bearing_sig[rec["bearing_id"]] * s_bearing,
                recording_sig[rec["recording_id"]] * s_recording,
            ]
        )
        noise = rng.standard_normal(
            (config.windows_per_recording, 3 * SUBSPACE_DIM)
        ) * config.noise
        block = base + noise
        vectors.append(block)
        for w in range(config.windows_per_recording):
            rows.append(
                {
                    "window_id": f"{rec['recording_id']}_w{w}",
                    "recording_id": rec["recording_id"],
                    "dataset": rec["dataset"],
                    "damage_source": rec["damage_source"],
                    "label": rec["label"],
                    "bearing_id": rec["bearing_id"],
                    "condition": rec["condition"],
                    "repetition": rec["repetition"],
                    "fault_size": np.nan,
                }
            )
    windows = pd.DataFrame(rows)
    assert set(bearing_label.values()) == set(labels)
    return windows, np.vstack(vectors)

from .diagnostics import retrieval_stats  # re-export (shared impl)

__all__ = ["SyntheticConfig", "generate_windows", "retrieval_stats", "synthetic_manifest"]
