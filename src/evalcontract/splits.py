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
    train_bearings: set[str] | None = None,
    test_bearings: set[str] | None = None,
    held_repetitions=None,
    healthy_mode: str = "exclude",
) -> ContrastSplit:
    is_cwru = manifest["dataset"].iloc[0] == "cwru"
    if is_cwru and healthy_mode == "exclude":
        # Primary C1/C2 are faulty-only 3-class (Vieira et al. sec. 3.4: the
        # Matania et al. exclusion of healthy samples) — the single healthy
        # bearing cannot be split bearing-disjointly on one channel.
        manifest = manifest[manifest["label"] != "healthy"]
    if train_bearings is None or test_bearings is None:
        if is_cwru:
            train_bearings, test_bearings = _partition_cwru_bearings(manifest, seed=seed)
        else:
            train_bearings, test_bearings = _partition_bearings(manifest, seed=seed)
    healthy_bearing = "DE_healthy"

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
        if is_cwru and healthy_mode == "include":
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
        if is_cwru and healthy_mode == "include":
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
        if held_repetitions is None:
            n_held = max(1, round(len(reps) * 0.25))
            held_reps = reps[-n_held:]
        else:
            held_reps = list(held_repetitions)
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
    healthy: str = "exclude",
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
            held_condition=held_condition,
            clean_bearing_disjoint=(healthy == "exclude"),
            healthy_mode=healthy,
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


def _subset_for_contrast(frame: pd.DataFrame, contrast_id: str) -> pd.DataFrame:
    if contrast_id.startswith("C"):
        return frame[frame["dataset"] == "cwru"]
    if contrast_id.startswith("P"):
        source = "natural" if contrast_id.startswith("Pn") else "artificial"
        if "damage_source" not in frame.columns:
            raise ValueError(f"{contrast_id}: frame needs a damage_source column")
        return frame[
            (frame["dataset"] == "pu")
            & (frame["damage_source"].isin([source, "healthy"]))
        ]
    return frame[frame["dataset"] == "hust"]


def _bearing_folds(frame: pd.DataFrame) -> list[tuple[set[str], set[str]]]:
    """Round-robin bearing folds: every bearing is held out exactly once.

    Bearings are sorted within each label and assigned cyclically to
    ``F = min bearings-per-label`` folds, so every fold's test side contains
    every label. For CWRU the folds run over faulty bearings (fault sizes);
    the healthy bearing is handled by condition rotation.
    """
    is_cwru = frame["dataset"].iloc[0] == "cwru"
    usable = frame[frame["label"] != "healthy"] if is_cwru else frame
    bearing_label = usable.groupby("bearing_id")["label"].first().astype(str)
    per_label = {
        label: sorted(group.index.astype(str)) for label, group in bearing_label.groupby(bearing_label)
    }
    n_folds = min(len(codes) for codes in per_label.values())
    folds = []
    for f in range(n_folds):
        test: set[str] = set()
        for codes in per_label.values():
            test.update(code for i, code in enumerate(codes) if i % n_folds == f)
        folds.append((set(bearing_label.index.astype(str)) - test, test))
    return folds


def iter_contrast_splits(
    manifest: pd.DataFrame, contrast_id: str, *, seed: int = 0, healthy: str = "exclude"
):
    """Yield every rotation of a contrast (recording level).

    Rotations are bearing folds (each bearing held out exactly once) crossed
    with each held condition (condition contrasts), each held healthy load
    (CWRU window contrasts), or each held repetition (repetition contrasts).
    No seed chooses the held-out bearings/conditions; ``seed`` only affects
    the single-split fallback in :func:`make_contrast_split`.
    """
    _check_manifest(manifest)
    if contrast_id not in _CONTRAST_KIND:
        raise ValueError(
            f"unknown contrast {contrast_id!r}; expected one of {sorted(_CONTRAST_KIND)}"
        )
    kind = _CONTRAST_KIND[contrast_id]
    subset = _subset_for_contrast(manifest, contrast_id)
    if subset.empty:
        raise ValueError(f"{contrast_id}: empty manifest subset")
    is_cwru = contrast_id.startswith("C")
    conditions = sorted(subset["condition"].astype(str).unique())
    if kind == "condition":
        held_options: list = conditions
        rep_options: list = [None]
    elif kind == "repetition":
        held_options = [None]
        rep_options = sorted(subset["repetition"].unique())
    else:  # window
        held_options = conditions if (is_cwru and healthy == "include") else [None]
        rep_options = [None]
    for train_bearings, test_bearings in _bearing_folds(subset):
        for held in held_options:
            for rep in rep_options:
                yield _make(
                    subset, contrast_id, kind, seed=seed, held_condition=held,
                    clean_bearing_disjoint=(not is_cwru) or healthy == "exclude",
                    train_bearings=train_bearings, test_bearings=test_bearings,
                    held_repetitions=([rep] if rep is not None else None),
                    healthy_mode=healthy,
                )


def enumerate_contrast_splits(
    manifest: pd.DataFrame, contrast_id: str, *, seed: int = 0, healthy: str = "exclude"
) -> list[ContrastSplit]:
    """List form of :func:`iter_contrast_splits` (all rotations)."""
    return list(iter_contrast_splits(manifest, contrast_id, seed=seed, healthy=healthy))


@dataclass(frozen=True)
class WindowContrastSplit:
    """One rotation of a window-level contrast, at window granularity.

    ``leaky_train`` and ``clean_train`` are the *identical* training windows;
    ``leaky_test_windows`` are held-out windows from those same recordings
    (disjoint window ids); ``clean_test_windows`` are all windows of the
    held-out bearings (CWRU: plus healthy windows at the held load).
    """

    contrast_id: str
    train_windows: tuple[str, ...]
    leaky_train: tuple[str, ...]
    clean_train: tuple[str, ...]
    leaky_test_windows: tuple[str, ...]
    clean_test_windows: tuple[str, ...]
    held_bearings: tuple[str, ...]
    held_condition: str | None = None


def iter_window_contrast_splits(
    windows: pd.DataFrame,
    contrast_id: str,
    *,
    seed: int = 0,
    test_fraction: float = 0.3,
    healthy: str = "exclude",
):
    """Yield every bearing-fold rotation of a window contrast (C1/Pn1/Pa1/H1).

    ``windows`` is a window-level frame with ``window_id`` plus the manifest
    columns. Within each rotation the training windows are split once
    (stratified, seed derived from the rotation ordinal) into the shared
    training set and the leaky test windows from the same recordings.
    """
    if contrast_id not in _CONTRAST_KIND or _CONTRAST_KIND[contrast_id] != "window":
        raise ValueError(f"{contrast_id!r} is not a window contrast")
    if "window_id" not in windows.columns:
        raise ValueError("windows frame needs a window_id column")
    subset = _subset_for_contrast(windows, contrast_id)
    if subset.empty:
        raise ValueError(f"{contrast_id}: empty windows subset")
    is_cwru = contrast_id.startswith("C")
    if is_cwru and healthy == "exclude":
        subset = subset[subset["label"] != "healthy"]
    conditions = sorted(subset["condition"].astype(str).unique())
    held_options: list = conditions if (is_cwru and healthy == "include") else [None]
    ordinal = 0
    for train_bearings, test_bearings in _bearing_folds(subset):
        for held in held_options:
            train_pool = subset[subset["bearing_id"].isin(train_bearings)]
            clean_pool = subset[subset["bearing_id"].isin(test_bearings)]
            held_bearings = set(test_bearings)
            if is_cwru and healthy == "include":
                healthy = subset[subset["bearing_id"] == "DE_healthy"]
                train_pool = pd.concat(
                    [train_pool, healthy[healthy["condition"].astype(str) != held]]
                )
                clean_pool = pd.concat(
                    [clean_pool, healthy[healthy["condition"].astype(str) == held]]
                )
                held_bearings.add("DE_healthy")
            train_pool = train_pool.reset_index(drop=True)
            # Stratify by recording: every leaky recording also contributes
            # training windows, as in pooled window-level splitting.
            tr_pos, te_pos = window_random_split(
                train_pool["recording_id"].to_numpy(),
                seed=seed + ordinal,
                test_fraction=test_fraction,
            )
            ordinal += 1
            window_ids = train_pool["window_id"].astype(str)
            train_windows = tuple(window_ids.iloc[tr_pos])
            yield WindowContrastSplit(
                contrast_id=contrast_id,
                train_windows=train_windows,
                leaky_train=train_windows,
                clean_train=train_windows,
                leaky_test_windows=tuple(window_ids.iloc[te_pos]),
                clean_test_windows=tuple(clean_pool["window_id"].astype(str)),
                held_bearings=tuple(sorted(held_bearings)),
                held_condition=held,
            )
