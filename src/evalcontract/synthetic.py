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
from sklearn.neighbors import NearestNeighbors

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


def retrieval_stats(
    train_X: np.ndarray,
    train_recording: np.ndarray,
    train_bearing: np.ndarray,
    test_X: np.ndarray,
    test_recording: np.ndarray,
    test_bearing: np.ndarray,
) -> dict:
    """Exposure / retrievability / chance / leak-risk per grouping level.

    Nearest neighbour is Euclidean in the (already standardized) feature
    space. ``r`` is NaN when no test window is exposed at that level;
    ``R = exposure * r`` is 0 then.
    """
    nn = NearestNeighbors(n_neighbors=1).fit(train_X)
    _, neighbour_idx = nn.kneighbors(test_X)
    neighbour_idx = neighbour_idx[:, 0]
    train_recording = np.asarray(train_recording)
    train_bearing = np.asarray(train_bearing)
    test_recording = np.asarray(test_recording)
    test_bearing = np.asarray(test_bearing)

    def level_stats(train_unit, test_unit):
        same_unit_train = np.array(
            [np.sum(train_unit == unit) for unit in test_unit], dtype=float
        )
        exposed = same_unit_train > 0
        exposure = float(np.mean(exposed)) if len(test_unit) else 0.0
        if not exposed.any():
            return exposure, float("nan"), float("nan"), 0.0, exposed
        retrieved = train_unit[neighbour_idx] == test_unit
        r = float(np.mean(retrieved[exposed]))
        chance = float(np.mean(same_unit_train[exposed] / len(train_unit)))
        return exposure, r, chance, exposure * r, exposed

    rec_exposure, r_rec, chance_rec, risk_rec, rec_exposed = level_stats(
        train_recording, test_recording
    )
    bear_exposure, r_bear, chance_bear, risk_bear, _ = level_stats(
        train_bearing, test_bearing
    )

    # Within-bearing chance for recording retrieval: among exposed test
    # windows, share of same-bearing train windows from the same recording.
    if rec_exposed.any():
        within = []
        for unit, bearing in zip(test_recording[rec_exposed], test_bearing[rec_exposed]):
            same_bearing = train_bearing == bearing
            within.append(
                np.sum(train_recording[same_bearing] == unit) / np.sum(same_bearing)
            )
        chance_rec_within_bearing = float(np.mean(within))
    else:
        chance_rec_within_bearing = float("nan")

    return {
        "exposure_recording": rec_exposure,
        "r_recording": r_rec,
        "chance_recording": chance_rec,
        "R_recording": risk_rec,
        "chance_recording_within_bearing": chance_rec_within_bearing,
        "exposure_bearing": bear_exposure,
        "r_bearing": r_bear,
        "chance_bearing": chance_bear,
        "R_bearing": risk_bear,
    }
