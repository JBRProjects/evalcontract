"""Recording-level splitters for the pre-registered contrasts.

A *manifest* is a pandas DataFrame with one row per recording and columns
``recording_id, dataset, label, bearing_id, condition, repetition`` plus
optional ``damage_source`` (PU) and ``fault_size`` (CWRU). Splitters return
recording-id tuples for the leaky and grouped ("clean") sides of a contrast
with a **matched training set**: ``leaky_train == clean_train`` by
construction, so the gap Delta cannot be attributed to different training
data (PREREGISTRATION.md section 2).

Contrast IDs (section 5): C1/C2 CWRU, Pn1-Pn3 PU natural, Pa1-Pa3 PU
artificial, H1/H2 HUST. The window-random contrasts are flagged
``window_level``: their leaky test set is drawn from the *same recordings*
as training at window level (see :func:`window_random_split`), which is
where the leakage actually occurs.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd

_REQUIRED = ("recording_id", "dataset", "label", "bearing_id", "condition", "repetition")


@dataclass(frozen=True)
class ContrastSplit:
    contrast_id: str
    leaky_train: tuple[str, ...]
    leaky_test: tuple[str, ...]
    clean_train: tuple[str, ...]
    clean_test: tuple[str, ...]
    window_level: bool = False
    clean_bearing_disjoint: bool = True


def assert_no_group_overlap(train_groups, test_groups) -> None:
    overlap = set(train_groups) & set(test_groups)
    assert not overlap, f"group overlap between train and test: {sorted(overlap)[:5]}"


def window_random_split(labels, *, seed: int = 0, test_fraction: float = 0.3):
    """Stratified random window-level split. Returns positional indices."""
    labels = np.asarray(labels)
    rng = np.random.default_rng(seed)
    train_idx: list[int] = []
    test_idx: list[int] = []
    for label in np.unique(labels):
        idx = np.flatnonzero(labels == label)
        idx = idx[rng.permutation(len(idx))]
        n_test = round(len(idx) * test_fraction)
        n_test = min(max(n_test, 1), len(idx) - 1) if len(idx) > 1 else 0
        test_idx.extend(idx[:n_test].tolist())
        train_idx.extend(idx[n_test:].tolist())
    return (
        np.array(sorted(train_idx), dtype=int),
        np.array(sorted(test_idx), dtype=int),
    )


def _check_manifest(manifest: pd.DataFrame) -> None:
    missing = [c for c in _REQUIRED if c not in manifest.columns]
    if missing:
        raise ValueError(f"manifest missing required columns: {missing}")
    if manifest["recording_id"].duplicated().any():
        raise ValueError("manifest recording_id values must be unique")


def _ids(frame: pd.DataFrame) -> tuple[str, ...]:
    return tuple(frame["recording_id"].astype(str))


def _partition_bearings(
    manifest: pd.DataFrame, *, seed: int, test_fraction: float = 0.34
) -> tuple[set[str], set[str]]:
    """Stratified bearing-level partition: (train_bearings, test_bearings)."""
    rng = np.random.default_rng(seed)
    bearing_label = (
        manifest.groupby("bearing_id")["label"].first().astype(str)
    )
    train_bearings: set[str] = set()
    test_bearings: set[str] = set()
    for label, bearings in bearing_label.groupby(bearing_label):
        codes = np.array(sorted(bearings.index.astype(str)))
        codes = codes[rng.permutation(len(codes))]
        if len(codes) < 2:
            raise ValueError(f"label {label!r} has fewer than 2 bearings; cannot split")
        n_test = round(len(codes) * test_fraction)
        n_test = min(max(n_test, 1), len(codes) - 1)
        test_bearings.update(codes[:n_test].tolist())
        train_bearings.update(codes[n_test:].tolist())
    return train_bearings, test_bearings


def _partition_cwru_bearings(
    manifest: pd.DataFrame, *, seed: int
) -> tuple[set[str], set[str]]:
    """Fault-size grouped partition for CWRU faulty classes.

    One fault size per faulty label is held out (the bearing-disjoint
    reference). The single healthy bearing cannot be partitioned this way
    and is handled by condition in :func:`make_contrast_split`.
    """
    rng = np.random.default_rng(seed)
    faulty = manifest[manifest["label"] != "healthy"]
    bearing_label = faulty.groupby("bearing_id")["label"].first().astype(str)
    train_bearings: set[str] = set()
    test_bearings: set[str] = set()
    for label, bearings in bearing_label.groupby(bearing_label):
        codes = np.array(sorted(bearings.index.astype(str)))
        codes = codes[rng.permutation(len(codes))]
        test_bearings.update(codes[:1].tolist())
        train_bearings.update(codes[1:].tolist())
    return train_bearings, test_bearings


def _require_classes(frame: pd.DataFrame, where: str) -> None:
    if frame["label"].nunique() < 2:
        raise ValueError(f"{where} side must contain at least 2 classes")


def _make(
    manifest: pd.DataFrame,
    contrast_id: str,
    kind: str,
    *,
    seed: int,
    held_condition: str | None,
    clean_bearing_disjoint: bool = True,
) -> ContrastSplit:
    is_cwru = manifest["dataset"].iloc[0] == "cwru"
    if is_cwru:
        train_bearings, test_bearings = _partition_cwru_bearings(manifest, seed=seed)
        healthy_bearing = "DE_healthy"
    else:
        train_bearings, test_bearings = _partition_bearings(manifest, seed=seed)

    conditions = sorted(manifest["condition"].astype(str).unique())
    if kind in ("condition",) and len(conditions) < 2:
        raise ValueError(f"{contrast_id}: need at least 2 conditions, got {conditions}")
    held = held_condition or conditions[-1]

    def sel(bearings: set[str], *, cond=None, cond_excluded=None, reps=None) -> pd.DataFrame:
        frame = manifest[manifest["bearing_id"].isin(bearings)]
        if cond is not None:
            frame = frame[frame["condition"].astype(str) == str(cond)]
        if cond_excluded is not None:
            frame = frame[frame["condition"].astype(str) != str(cond_excluded)]
        if reps is not None:
            frame = frame[frame["repetition"].isin(reps)]
        return frame

    if kind == "window":
        train_frame = sel(train_bearings)
        clean_test_frame = sel(test_bearings)
        leaky_test_ids = _ids(train_frame)
        window_level = True
        if is_cwru:
            healthy_train = manifest[
                (manifest["bearing_id"] == healthy_bearing)
                & (manifest["condition"].astype(str) != held)
            ]
            healthy_test = manifest[
                (manifest["bearing_id"] == healthy_bearing)
                & (manifest["condition"].astype(str) == held)
            ]
            train_frame = pd.concat([train_frame, healthy_train])
            clean_test_frame = pd.concat([clean_test_frame, healthy_test])
            leaky_test_ids = _ids(train_frame)
    elif kind == "condition":
        train_frame = sel(train_bearings, cond_excluded=held)
        leaky_test_frame = sel(train_bearings, cond=held)
        clean_test_frame = sel(test_bearings, cond=held)
        window_level = False
        if is_cwru:
            healthy_train = manifest[
                (manifest["bearing_id"] == healthy_bearing)
                & (manifest["condition"].astype(str) != held)
            ]
            healthy_test = manifest[
                (manifest["bearing_id"] == healthy_bearing)
                & (manifest["condition"].astype(str) == held)
            ]
            train_frame = pd.concat([train_frame, healthy_train])
            leaky_test_frame = pd.concat([leaky_test_frame, healthy_test])
            clean_test_frame = pd.concat([clean_test_frame, healthy_test])
        leaky_test_ids = _ids(leaky_test_frame)
    elif kind == "repetition":
        reps = sorted(manifest["repetition"].unique())
        if len(reps) < 2:
            raise ValueError(f"{contrast_id}: need at least 2 repetitions, got {reps}")
        n_held = max(1, round(len(reps) * 0.25))
        held_reps = reps[-n_held:]
        train_reps = [r for r in reps if r not in held_reps]
        train_frame = sel(train_bearings, reps=train_reps)
        leaky_test_frame = sel(train_bearings, reps=held_reps)
        clean_test_frame = sel(test_bearings, reps=held_reps)
        window_level = False
        leaky_test_ids = _ids(leaky_test_frame)
    else:  # pragma: no cover
        raise ValueError(f"unknown contrast kind {kind!r}")

    train_ids = _ids(train_frame)
    _require_classes(train_frame, "train")
    _require_classes(clean_test_frame, "clean test")
    return ContrastSplit(
        contrast_id=contrast_id,
        leaky_train=train_ids,
        leaky_test=leaky_test_ids,
        clean_train=train_ids,
        clean_test=_ids(clean_test_frame),
        window_level=window_level,
        clean_bearing_disjoint=clean_bearing_disjoint,
    )


_CONTRAST_KIND = {
    "C1": "window",
    "C2": "condition",
    "Pn1": "window",
    "Pn2": "condition",
    "Pn3": "repetition",
    "Pa1": "window",
    "Pa2": "condition",
    "Pa3": "repetition",
    "H1": "window",
    "H2": "condition",
}


def make_contrast_split(
    manifest: pd.DataFrame,
    contrast_id: str,
    *,
    seed: int = 0,
    held_condition: str | None = None,
) -> ContrastSplit:
    """Build the matched leaky/clean split for one PREREGISTRATION section-5 contrast."""
    _check_manifest(manifest)
    if contrast_id not in _CONTRAST_KIND:
        raise ValueError(
            f"unknown contrast {contrast_id!r}; expected one of {sorted(_CONTRAST_KIND)}"
        )
    kind = _CONTRAST_KIND[contrast_id]

    if contrast_id.startswith("C"):
        subset = manifest[manifest["dataset"] == "cwru"]
        return _make(
            subset, contrast_id, kind, seed=seed,
            held_condition=held_condition, clean_bearing_disjoint=False,
        )
    if contrast_id.startswith("P"):
        source = "natural" if contrast_id.startswith("Pn") else "artificial"
        if "damage_source" not in manifest.columns:
            raise ValueError(f"{contrast_id}: manifest needs a damage_source column")
        subset = manifest[
            (manifest["dataset"] == "pu")
            & (manifest["damage_source"].isin([source, "healthy"]))
        ]
        if subset.empty:
            raise ValueError(f"{contrast_id}: no PU rows with damage_source={source!r}")
        return _make(subset, contrast_id, kind, seed=seed, held_condition=held_condition)
    subset = manifest[manifest["dataset"] == "hust"]
    return _make(subset, contrast_id, kind, seed=seed, held_condition=held_condition)
