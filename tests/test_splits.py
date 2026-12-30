"""Leakage tests for the contrast splitters.

These tests are the Step-3 constructibility gate: every primary contrast in
PREREGISTRATION.md section 5 must be buildable from a recording-level
manifest, with the leakage structure it claims. Written before the splitter
implementation. No fault classifier is trained anywhere here.
"""

import numpy as np
import pandas as pd
import pytest

from evalcontract.splits import (
    assert_no_group_overlap,
    enumerate_contrast_splits,
    iter_window_contrast_splits,
    make_contrast_split,
    window_random_split,
)


def _pu_manifest() -> pd.DataFrame:
    """PU-like manifest: 3 labels, bearings per label, 4 conditions x 20 reps."""
    bearings = {
        "healthy": [f"K00{i}" for i in range(1, 7)],
        "outer": ["KA04", "KA15", "KA16", "KA22", "KA30"],
        "inner": ["KI04", "KI14", "KI16", "KI17", "KI18", "KI21"],
    }
    conditions = ["N15_M07_F10", "N09_M07_F10", "N15_M01_F10", "N15_M07_F04"]
    rows = []
    for label, codes in bearings.items():
        for code in codes:
            for cond in conditions:
                for rep in range(1, 21):
                    rows.append(
                        {
                            "recording_id": f"{cond}_{code}_{rep}",
                            "dataset": "pu",
                            "damage_source": "natural",
                            "label": label,
                            "bearing_id": code,
                            "condition": cond,
                            "repetition": rep,
                            "fault_size": np.nan,
                        }
                    )
    return pd.DataFrame(rows)


def _hust_manifest() -> pd.DataFrame:
    """HUST-like manifest: one specimen per label x size, ball missing size 4."""
    specimens = {
        "healthy": ["N4", "N5", "N6", "N7", "N8"],
        "inner": ["I4", "I5", "I6", "I7", "I8"],
        "outer": ["O4", "O5", "O6", "O7", "O8"],
        "ball": ["B5", "B6", "B7", "B8"],
    }
    rows = []
    for label, codes in specimens.items():
        for code in codes:
            for load in ("00", "02", "04"):
                rows.append(
                    {
                        "recording_id": f"{code}{load}",
                        "dataset": "hust",
                        "damage_source": "artificial",
                        "label": label,
                        "bearing_id": code,
                        "condition": load,
                        "repetition": 1,
                        "fault_size": code[1],
                    }
                )
    return pd.DataFrame(rows)


def _cwru_manifest() -> pd.DataFrame:
    """CWRU-like manifest: faulty bearings = type x size, healthy = one bearing."""
    rows = []
    for label in ("inner", "ball", "outer"):
        for size in ("0.007", "0.014", "0.021"):
            bearing = f"DE_{label}_{size}"
            for load in range(4):
                rows.append(
                    {
                        "recording_id": f"{label}_{size}_{load}",
                        "dataset": "cwru",
                        "damage_source": "artificial",
                        "label": label,
                        "bearing_id": bearing,
                        "condition": str(load),
                        "repetition": 1,
                        "fault_size": size,
                    }
                )
    for load in range(4):
        rows.append(
            {
                "recording_id": f"normal_{load}",
                "dataset": "cwru",
                "damage_source": "artificial",
                "label": "healthy",
                "bearing_id": "DE_healthy",
                "condition": str(load),
                "repetition": 1,
                "fault_size": np.nan,
            }
        )
    return pd.DataFrame(rows)


def _by_id(manifest: pd.DataFrame, recording_ids) -> pd.DataFrame:
    return manifest.set_index("recording_id").loc[list(recording_ids)]


# ---------------------------------------------------------------- PU contrasts


def test_pu_condition_contrast_matched_train_and_leakage_structure():
    manifest = _pu_manifest()
    split = make_contrast_split(manifest, "Pn2", seed=0)
    train = _by_id(manifest, split.clean_train)
    leaky_test = _by_id(manifest, split.leaky_test)
    clean_test = _by_id(manifest, split.clean_test)

    # Matched training sets: identical recordings on both sides.
    assert set(split.leaky_train) == set(split.clean_train)
    # Clean side: no bearing appears in both train and test.
    assert_no_group_overlap(train["bearing_id"], clean_test["bearing_id"])
    assert split.clean_bearing_disjoint
    # Leaky side: same bearings as train, but only the held-out condition.
    assert set(leaky_test["bearing_id"]) == set(train["bearing_id"])
    assert set(leaky_test["condition"]).isdisjoint(set(train["condition"]))
    assert len(set(leaky_test["condition"])) == 1
    # Every class present on both sides.
    for frame in (train, leaky_test, clean_test):
        assert set(frame["label"]) == {"healthy", "inner", "outer"}


def test_pu_repetition_contrast_leaks_bearing_and_condition():
    manifest = _pu_manifest()
    split = make_contrast_split(manifest, "Pn3", seed=0)
    train = _by_id(manifest, split.clean_train)
    leaky_test = _by_id(manifest, split.leaky_test)
    clean_test = _by_id(manifest, split.clean_test)

    assert set(split.leaky_train) == set(split.clean_train)
    assert_no_group_overlap(train["bearing_id"], clean_test["bearing_id"])
    assert set(leaky_test["repetition"]).isdisjoint(set(train["repetition"]))
    train_combos = set(zip(train["bearing_id"], train["condition"]))
    leaky_combos = set(zip(leaky_test["bearing_id"], leaky_test["condition"]))
    assert leaky_combos <= train_combos


def test_pu_window_contrast_shares_recordings_only_on_leaky_side():
    manifest = _pu_manifest()
    split = make_contrast_split(manifest, "Pn1", seed=0)
    assert split.window_level
    assert set(split.leaky_test) <= set(split.leaky_train)
    train = _by_id(manifest, split.clean_train)
    clean_test = _by_id(manifest, split.clean_test)
    assert_no_group_overlap(train["bearing_id"], clean_test["bearing_id"])
    assert set(split.leaky_train) == set(split.clean_train)


def test_pu_artificial_subset_uses_only_artificial_bearings():
    manifest = _pu_manifest()
    manifest["damage_source"] = "artificial"
    manifest.loc[manifest["bearing_id"].str.startswith("KA04"), "damage_source"] = "x"
    split = make_contrast_split(manifest, "Pa2", seed=0)
    train = _by_id(manifest, split.clean_train)
    assert (train["damage_source"] == "artificial").all()


# ------------------------------------------------------------- HUST contrasts


def test_hust_condition_contrast_matched_and_bearing_disjoint_clean():
    manifest = _hust_manifest()
    split = make_contrast_split(manifest, "H2", seed=0)
    train = _by_id(manifest, split.clean_train)
    leaky_test = _by_id(manifest, split.leaky_test)
    clean_test = _by_id(manifest, split.clean_test)
    assert set(split.leaky_train) == set(split.clean_train)
    assert_no_group_overlap(train["bearing_id"], clean_test["bearing_id"])
    assert set(leaky_test["bearing_id"]) == set(train["bearing_id"])
    for frame in (train, leaky_test, clean_test):
        assert set(frame["label"]) == {"healthy", "inner", "outer", "ball"}


def test_hust_has_no_repetition_contrast():
    with pytest.raises(ValueError, match="unknown contrast"):
        make_contrast_split(_hust_manifest(), "H3", seed=0)


# ------------------------------------------------------------- CWRU contrasts


def test_cwru_window_contrast_clean_side_is_fault_size_disjoint():
    manifest = _cwru_manifest()
    split = make_contrast_split(manifest, "C1", seed=0)
    train = _by_id(manifest, split.clean_train)
    clean_test = _by_id(manifest, split.clean_test)
    leaky_test = _by_id(manifest, split.leaky_test)
    # Primary C1 is faulty-only 3-class: no healthy recordings anywhere.
    for frame in (train, clean_test, leaky_test):
        assert set(frame["label"]) == {"inner", "ball", "outer"}
    assert split.clean_bearing_disjoint
    assert_no_group_overlap(
        train["bearing_id"], clean_test["bearing_id"]
    )
    # One held-out fault size per faulty type on the clean side.
    for label in ("inner", "ball", "outer"):
        assert len(set(clean_test.loc[clean_test["label"] == label, "fault_size"])) == 1
        assert len(set(train.loc[train["label"] == label, "fault_size"])) == 2


def test_cwru_healthy_version_is_sensitivity_only():
    manifest = _cwru_manifest()
    split = make_contrast_split(manifest, "C1", seed=0, healthy="include")
    train = _by_id(manifest, split.clean_train)
    clean_test = _by_id(manifest, split.clean_test)
    assert "healthy" in set(train["label"]) | set(clean_test["label"])
    # Single healthy bearing cannot be disjoint: flagged, not hidden.
    assert not split.clean_bearing_disjoint
    faulty_train = train[train["label"] != "healthy"]
    faulty_test = clean_test[clean_test["label"] != "healthy"]
    assert_no_group_overlap(faulty_train["bearing_id"], faulty_test["bearing_id"])


def test_cwru_condition_contrast_matched_train():
    manifest = _cwru_manifest()
    split = make_contrast_split(manifest, "C2", seed=0)
    assert set(split.leaky_train) == set(split.clean_train)
    train = _by_id(manifest, split.clean_train)
    leaky_test = _by_id(manifest, split.leaky_test)
    assert set(leaky_test["condition"]).isdisjoint(set(train["condition"]))
    assert len(set(leaky_test["condition"])) == 1


def test_unknown_contrast_and_missing_condition_variation_raise():
    with pytest.raises(ValueError, match="unknown contrast"):
        make_contrast_split(_pu_manifest(), "X9", seed=0)
    manifest = _pu_manifest()
    manifest = manifest[manifest["condition"] == "N15_M07_F10"]
    with pytest.raises(ValueError, match="condition"):
        make_contrast_split(manifest, "Pn2", seed=0)


# ------------------------------------------------------------ window splitter


def test_window_random_split_disjoint_complete_deterministic_stratified():
    labels = np.array(["a"] * 100 + ["b"] * 100)
    train_idx, test_idx = window_random_split(labels, seed=0, test_fraction=0.3)
    assert set(train_idx).isdisjoint(set(test_idx))
    assert set(train_idx) | set(test_idx) == set(range(200))
    train2, test2 = window_random_split(labels, seed=0, test_fraction=0.3)
    assert np.array_equal(train_idx, train2)
    assert np.array_equal(test_idx, test2)
    assert abs(np.mean(labels[test_idx] == "a") - 0.5) < 0.1


def test_assert_no_group_overlap_fails_on_overlap():
    with pytest.raises(AssertionError):
        assert_no_group_overlap(["b1", "b2"], ["b2", "b3"])


# ------------------------------------------- rotation enumeration (Step 3 fix)


def _windows_from_manifest(manifest: pd.DataFrame, windows_per_recording=5) -> pd.DataFrame:
    rows = []
    for _, rec in manifest.iterrows():
        for w in range(windows_per_recording):
            rows.append(
                {
                    "window_id": f"{rec['recording_id']}_w{w}",
                    "recording_id": rec["recording_id"],
                    "dataset": rec["dataset"],
                    "damage_source": rec.get("damage_source", ""),
                    "label": rec["label"],
                    "bearing_id": rec["bearing_id"],
                    "condition": rec["condition"],
                    "repetition": rec["repetition"],
                    "fault_size": rec.get("fault_size", np.nan),
                }
            )
    return pd.DataFrame(rows)


def test_enumerate_condition_contrast_rotates_all_bearings_and_conditions():
    manifest = _pu_manifest()
    splits = enumerate_contrast_splits(manifest, "Pn2")
    assert len(splits) > 1
    by_id = manifest.set_index("recording_id")
    held_conditions = set()
    bearings_held = set()
    for split in splits:
        assert set(split.leaky_train) == set(split.clean_train)
        train = by_id.loc[list(split.clean_train)]
        clean_test = by_id.loc[list(split.clean_test)]
        assert_no_group_overlap(train["bearing_id"], clean_test["bearing_id"])
        held_conditions.update(clean_test["condition"].astype(str))
        bearings_held.update(clean_test["bearing_id"].astype(str))
    # Every condition is held out in some rotation; every bearing too.
    assert held_conditions == set(manifest["condition"].astype(str))
    assert bearings_held == set(manifest["bearing_id"].astype(str))


def test_enumerate_window_contrast_rotates_bearings():
    manifest = _pu_manifest()
    splits = enumerate_contrast_splits(manifest, "Pn1")
    assert len(splits) > 1
    by_id = manifest.set_index("recording_id")
    held = set()
    for split in splits:
        assert split.window_level
        clean_test = by_id.loc[list(split.clean_test)]
        held.update(clean_test["bearing_id"].astype(str))
    assert held == set(manifest["bearing_id"].astype(str))


def test_window_contrast_shares_identical_train_and_no_leaky_test_window_in_train():
    windows = _windows_from_manifest(_pu_manifest())
    splits = list(iter_window_contrast_splits(windows, "Pn1", seed=0))
    assert len(splits) > 1
    by_id = windows.set_index("window_id")
    held_bearings = set()
    for split in splits:
        # Identical training windows on both arms.
        assert split.leaky_train == split.clean_train
        # No leaky test window is in training (window-level disjointness).
        assert set(split.leaky_test_windows).isdisjoint(set(split.train_windows)), (
            "leaky test window found in training windows"
        )
        assert set(split.clean_test_windows).isdisjoint(set(split.train_windows))
        # Leaky side shares recordings/bearings with train; clean side shares none.
        train = by_id.loc[list(split.train_windows)]
        leaky_test = by_id.loc[list(split.leaky_test_windows)]
        clean_test = by_id.loc[list(split.clean_test_windows)]
        assert set(leaky_test["recording_id"]) <= set(train["recording_id"])
        assert_no_group_overlap(train["bearing_id"], clean_test["bearing_id"])
        held_bearings.update(clean_test["bearing_id"].astype(str))
    assert held_bearings == set(windows["bearing_id"].astype(str))


def test_cwru_window_primary_is_faulty_only_with_fault_rotation_count():
    windows = _windows_from_manifest(_cwru_manifest())
    splits = list(iter_window_contrast_splits(windows, "C1", seed=0))
    # Fault-size folds only (3 sizes); no healthy-load rotation in primary.
    assert len(splits) == 3
    by_id = windows.set_index("window_id")
    for split in splits:
        assert set(split.leaky_train) == set(split.train_windows)
        assert set(split.leaky_test_windows).isdisjoint(set(split.train_windows))
        labels = set(by_id.loc[list(split.train_windows), "label"])
        assert labels == {"inner", "ball", "outer"}


def test_window_contrast_only_for_window_contrasts():
    windows = _windows_from_manifest(_hust_manifest())
    with pytest.raises(ValueError, match="window contrast"):
        list(iter_window_contrast_splits(windows, "H2", seed=0))
