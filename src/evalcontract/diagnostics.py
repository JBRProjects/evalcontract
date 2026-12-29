"""Shared retrieval diagnostics for synthetic and real data.

``retrieval_stats`` is the single implementation used by both the synthetic
validation (``evalcontract.synthetic`` re-exports it) and the real-data
analysis. Primary definition (preregistration v3): nearest neighbour
searched only among same-label training windows; retrievability is the
label-conditional normalized excess
``(r - chance|label) / (1 - chance|label)``; leak risk
``R = exposure * excess`` per grouping level (recording, bearing).
Raw r, global chance, and unnormalized differences are also returned.
"""

import math

import numpy as np
from sklearn.neighbors import NearestNeighbors


def retrieval_stats(
    train_X: np.ndarray,
    train_recording: np.ndarray,
    train_bearing: np.ndarray,
    test_X: np.ndarray,
    test_recording: np.ndarray,
    test_bearing: np.ndarray,
    train_label: np.ndarray | None = None,
    test_label: np.ndarray | None = None,
) -> dict:
    """Exposure / retrievability / chance / leak-risk per grouping level.

    Nearest neighbour is Euclidean in the (already standardized) feature
    space. ``r`` is NaN when no test window is exposed at that level;
    ``R = exposure * r`` is 0 then.

    When labels are given, the neighbour search is restricted to
    same-label training windows and returns label-conditional normalized
    excess retrievability:
    ``excess_level = (r_level - chance_level_given_label) /
    (1 - chance_level_given_label)``, where the conditional chance for a
    test window is the share of same-label training windows from the same
    unit. This is the primary definition from synthetic-criteria v3: a
    bearing implies its label, so both the search pool and the null must
    condition on label (v1 C0 global-chance failure; v2 unnormalized excess
    still ranged with the per-level chance). ``R_excess`` is
    ``exposure * excess``; raw (unnormalized) differences are returned as
    ``excess_raw_*``.
    """
    train_recording = np.asarray(train_recording)
    train_bearing = np.asarray(train_bearing)
    test_recording = np.asarray(test_recording)
    test_bearing = np.asarray(test_bearing)
    _train_label_pre = None if train_label is None else np.asarray(train_label)
    _test_label_pre = None if test_label is None else np.asarray(test_label)

    def _neighbour_indices():
        # v3: search restricted to same-label training windows when labels
        # are given; unlabelled calls keep the global search (back-compat).
        out = np.full(len(test_X), -1, dtype=int)
        if _train_label_pre is None:
            _, idx = NearestNeighbors(n_neighbors=1).fit(train_X).kneighbors(test_X)
            return idx[:, 0]
        for label in np.unique(_test_label_pre):
            train_sel = np.flatnonzero(_train_label_pre == label)
            test_sel = np.flatnonzero(_test_label_pre == label)
            if len(train_sel) == 0:
                continue
            _, idx = (
                NearestNeighbors(n_neighbors=1).fit(train_X[train_sel]).kneighbors(test_X[test_sel])
            )
            out[test_sel] = train_sel[idx[:, 0]]
        return out

    neighbour_idx = _neighbour_indices()

    train_label_arr = None if train_label is None else np.asarray(train_label)
    test_label_arr = None if test_label is None else np.asarray(test_label)

    def level_stats(train_unit, test_unit):
        same_unit_train = np.array(
            [np.sum(train_unit == unit) for unit in test_unit], dtype=float
        )
        exposed = same_unit_train > 0
        exposure = float(np.mean(exposed)) if len(test_unit) else 0.0
        if not exposed.any():
            return exposure, float("nan"), float("nan"), 0.0, exposed, float("nan")
        retrieved = (neighbour_idx >= 0) & (
            train_unit[np.maximum(neighbour_idx, 0)] == test_unit
        )
        r = float(np.mean(retrieved[exposed]))
        chance = float(np.mean(same_unit_train[exposed] / len(train_unit)))
        if train_label_arr is None:
            chance_label = float("nan")
        else:
            cond = []
            for unit, label in zip(test_unit[exposed], test_label_arr[exposed]):
                same_label = train_label_arr == label
                cond.append(
                    np.sum(same_label & (train_unit == unit)) / np.sum(same_label)
                )
            chance_label = float(np.mean(cond))
        return exposure, r, chance, exposure * r, exposed, chance_label

    (
        rec_exposure, r_rec, chance_rec, risk_rec, rec_exposed, chance_rec_label,
    ) = level_stats(train_recording, test_recording)
    (
        bear_exposure, r_bear, chance_bear, risk_bear, _, chance_bear_label,
    ) = level_stats(train_bearing, test_bearing)
    def _normalized_excess(r, chance_label):
        if math.isnan(chance_label):  # no labels or no exposure
            return float("nan"), float("nan")
        raw = r - chance_label
        if chance_label >= 1.0:
            return 0.0, raw
        return raw / (1.0 - chance_label), raw

    excess_rec, excess_rec_raw = _normalized_excess(r_rec, chance_rec_label)
    excess_bear, excess_bear_raw = _normalized_excess(r_bear, chance_bear_label)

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
        "chance_recording_given_label": chance_rec_label,
        "excess_recording": excess_rec,
        "excess_raw_recording": excess_rec_raw,
        "R_recording": risk_rec,
        "R_excess_recording": 0.0 if rec_exposure == 0 else rec_exposure * excess_rec,
        "chance_recording_within_bearing": chance_rec_within_bearing,
        "exposure_bearing": bear_exposure,
        "r_bearing": r_bear,
        "chance_bearing": chance_bear,
        "chance_bearing_given_label": chance_bear_label,
        "excess_bearing": excess_bear,
        "excess_raw_bearing": excess_bear_raw,
        "R_bearing": risk_bear,
        "R_excess_bearing": 0.0 if bear_exposure == 0 else bear_exposure * excess_bear,
    }
