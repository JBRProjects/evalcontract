"""Generator/diagnostic unit tests (fast, tiny config; full sweep is the
Step-4 run script, judged against docs/synthetic_criteria.md)."""

import numpy as np

from evalcontract import diagnostics as shared_diagnostics
from evalcontract import synthetic as synthetic_module
from evalcontract.synthetic import (
    SyntheticConfig,
    generate_windows,
    retrieval_stats,
    synthetic_manifest,
)

SMALL = SyntheticConfig(
    seed=20261229, fault_strength=0.3,
    bearings_per_label=2, conditions=("C0", "C1"), repetitions=(1,),
    windows_per_recording=8,
)


def test_retrieval_stats_is_shared_diagnostics_implementation():
    assert synthetic_module.retrieval_stats is shared_diagnostics.retrieval_stats


def test_generator_deterministic_and_nested():
    manifest = synthetic_manifest(SMALL)
    windows_a, X_a = generate_windows(manifest, s_bearing=1.0, s_recording=0.5, config=SMALL)
    _windows_b, X_b = generate_windows(manifest, s_bearing=1.0, s_recording=0.5, config=SMALL)
    assert np.array_equal(X_a, X_b)
    assert X_a.shape == (len(windows_a), 24)
    # Every window's recording/bearing/label matches its parent recording.
    parent = manifest.set_index("recording_id")
    for _, w in windows_a.sample(20, random_state=0).iterrows():
        assert parent.loc[w["recording_id"], "bearing_id"] == w["bearing_id"]
        assert parent.loc[w["recording_id"], "label"] == w["label"]


def test_bearing_strength_changes_only_bearing_subspace():
    manifest = synthetic_manifest(SMALL)
    _, X0 = generate_windows(manifest, s_bearing=0.0, s_recording=1.0, config=SMALL)
    _, X2 = generate_windows(manifest, s_bearing=2.0, s_recording=1.0, config=SMALL)
    assert np.allclose(X0[:, :8], X2[:, :8])  # fault subspace unchanged
    assert np.allclose(X0[:, 16:], X2[:, 16:])  # recording subspace unchanged
    assert not np.allclose(X0[:, 8:16], X2[:, 8:16])


def test_retrieval_at_zero_signatures_near_chance_and_at_strong_bearing_high():
    manifest = synthetic_manifest(SMALL)
    windows, X0 = generate_windows(manifest, s_bearing=0.0, s_recording=0.0, config=SMALL)
    _, X4 = generate_windows(manifest, s_bearing=4.0, s_recording=0.0, config=SMALL)
    train_mask = windows["condition"].to_numpy() == "C0"
    test_mask = ~train_mask
    for X, strong in ((X0, False), (X4, True)):
        stats = retrieval_stats(
            X[train_mask],
            windows.loc[train_mask, "bearing_id"].to_numpy(),
            windows.loc[train_mask, "bearing_id"].to_numpy(),
            X[test_mask],
            windows.loc[test_mask, "bearing_id"].to_numpy(),
            windows.loc[test_mask, "bearing_id"].to_numpy(),
        )
        excess = stats["r_bearing"] - stats["chance_bearing"]
        if strong:
            assert excess > 0.3
        else:
            assert abs(excess) <= 0.2  # tiny fixture: loose bound, full run uses 0.05


def test_label_conditional_excess_strong_bearing():
    manifest = synthetic_manifest(SMALL)
    windows, X4 = generate_windows(manifest, s_bearing=4.0, s_recording=0.0, config=SMALL)
    train_mask = windows["condition"].to_numpy() == "C0"
    stats = retrieval_stats(
        X4[train_mask],
        windows.loc[train_mask, "bearing_id"].to_numpy(),
        windows.loc[train_mask, "bearing_id"].to_numpy(),
        X4[~train_mask],
        windows.loc[~train_mask, "bearing_id"].to_numpy(),
        windows.loc[~train_mask, "bearing_id"].to_numpy(),
        train_label=windows.loc[train_mask, "label"].to_numpy(),
        test_label=windows.loc[~train_mask, "label"].to_numpy(),
    )
    assert stats["excess_bearing"] > 0.3
    assert stats["R_excess_bearing"] > 0.3


def test_retrieval_is_label_restricted_and_excess_normalized():
    # Global NN for the test window is the inner/wrong-label window at 0.2;
    # the label-restricted NN is the healthy same-bearing window at 0.0.
    X_train = np.array([[0.0], [0.2], [10.0]])
    train_label = np.array(["healthy", "inner", "healthy"])
    train_bearing = np.array(["H1", "I1", "H2"])
    X_test = np.array([[0.19]])
    stats = retrieval_stats(
        X_train, train_bearing, train_bearing,
        X_test, np.array(["H1"]), np.array(["H1"]),
        train_label=train_label, test_label=np.array(["healthy"]),
    )
    # Restricted search finds H1: r=1; chance|label = 1/2; normalized excess 1.
    assert stats["r_bearing"] == 1.0
    assert stats["excess_bearing"] == 1.0
