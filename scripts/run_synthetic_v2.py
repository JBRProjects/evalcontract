#!/usr/bin/env python3
"""Synthetic validation v2 run: label-conditional excess retrievability.

Frozen by docs/synthetic_criteria_v2.md (committed before this run):
generator seed 20261230, window-split base seed 1000, original numeric
thresholds applied to the new excess. Primary classifier is logistic
regression (C0-C3). C2 is additionally run exploratory-only with a stump,
Random Forest, and SVM. Writes docs/synthetic_results_v2.md; the v1
criteria/results/script are untouched. No real-data training.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from evalcontract.splits import enumerate_contrast_splits, iter_window_contrast_splits
from evalcontract.synthetic import (
    SyntheticConfig,
    generate_windows,
    retrieval_stats,
    synthetic_manifest,
)

STRENGTHS = [0.0, 0.5, 1.0, 2.0, 4.0]
CONFIG = SyntheticConfig(seed=20261230)
WINDOW_SEED = 1000


def _make_model(name: str):
    if name == "logreg":
        return LogisticRegression(max_iter=1000)
    if name == "stump":
        return DecisionTreeClassifier(max_depth=1, random_state=0)
    if name == "rf":
        return RandomForestClassifier(n_estimators=200, random_state=0, n_jobs=1)
    if name == "svm":
        return SVC(kernel="rbf", C=1.0)
    raise ValueError(name)


def _eval_split(X, windows, train_pos, leaky_pos, clean_pos, model_name):
    y = windows["label"].to_numpy()
    scaler = StandardScaler().fit(X[train_pos])
    Xtr = scaler.transform(X[train_pos])
    model = _make_model(model_name).fit(Xtr, y[train_pos])
    labels = windows["label"].to_numpy()
    stats = retrieval_stats(
        Xtr,
        windows["recording_id"].to_numpy()[train_pos],
        windows["bearing_id"].to_numpy()[train_pos],
        scaler.transform(X[leaky_pos]),
        windows["recording_id"].to_numpy()[leaky_pos],
        windows["bearing_id"].to_numpy()[leaky_pos],
        train_label=labels[train_pos],
        test_label=labels[leaky_pos],
    )
    f1_leaky = f1_score(y[leaky_pos], model.predict(scaler.transform(X[leaky_pos])), average="macro")
    f1_clean = f1_score(y[clean_pos], model.predict(scaler.transform(X[clean_pos])), average="macro")
    return {**stats, "delta": f1_leaky - f1_clean}


def evaluate(s_bearing: float, s_recording: float, model_name: str = "logreg") -> dict:
    manifest = synthetic_manifest(CONFIG)
    windows, X = generate_windows(
        manifest, s_bearing=s_bearing, s_recording=s_recording, config=CONFIG
    )
    pos = {wid: i for i, wid in enumerate(windows["window_id"])}
    rec_pos = {
        rid: group.index.to_numpy()
        for rid, group in windows.groupby("recording_id")
    }

    def positions(ids):
        return np.array([pos[w] for w in ids], dtype=int)

    def recording_positions(ids):
        return np.concatenate([rec_pos[r] for r in ids])

    window_rows = [
        _eval_split(
            X, windows, positions(s.train_windows),
            positions(s.leaky_test_windows), positions(s.clean_test_windows),
            model_name,
        )
        for s in iter_window_contrast_splits(windows, "Pn1", seed=WINDOW_SEED)
    ]
    result = {"window": pd.DataFrame(window_rows).mean(numeric_only=True).to_dict()}
    if model_name == "logreg":
        condition_rows = [
            _eval_split(
                X, windows, recording_positions(s.clean_train),
                recording_positions(s.leaky_test), recording_positions(s.clean_test),
                model_name,
            )
            for s in enumerate_contrast_splits(manifest, "Pn2")
        ]
        result["condition"] = pd.DataFrame(condition_rows).mean(numeric_only=True).to_dict()
    return result


def _rho(a, b):
    return float(spearmanr(a, b).statistic)


def c2_check(delta_series, excess_series, endpoint_delta, endpoint_excess):
    return (
        _rho(STRENGTHS, excess_series) >= 0.9
        and _rho(STRENGTHS, delta_series) >= 0.9
        and endpoint_excess >= 0.30
        and endpoint_delta >= 0.10
    )


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    primary = {}
    primary[("bearing", 0.0)] = evaluate(0.0, 0.0)
    for s in STRENGTHS:
        if s == 0.0:
            continue
        primary[("bearing", s)] = evaluate(s, 0.0)
        primary[("recording", s)] = evaluate(0.0, s)
    primary[("recording", 0.0)] = primary[("bearing", 0.0)]
    bearing = [primary[("bearing", s)] for s in STRENGTHS]
    recording = [primary[("recording", s)] for s in STRENGTHS]

    lines = [
        "# Synthetic validation results v2 (label-conditional excess)",
        "",
        "Run: `scripts/run_synthetic_v2.py` vs frozen `docs/synthetic_criteria_v2.md`",
        "(committed before this run; thresholds unchanged from v1, applied to the",
        "new excess). Generator seed 20261230, window base seed 1000. Original v1",
        "criteria/results (`docs/synthetic_criteria.md`, `docs/synthetic_results.md`)",
        "are unchanged. Synthetic training only.",
        "",
        "| Sweep | s | Contrast | Δ | excess_rec | excess_bear | R_excess_rec | R_excess_bear |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for (kind, s), res in sorted(primary.items()):
        if kind == "recording" and s == 0.0:
            continue
        for contrast in ("window", "condition"):
            r = res[contrast]
            lines.append(
                f"| {kind} | {s} | {contrast} | {r['delta']:+.3f} "
                f"| {r['excess_recording']:+.3f} | {r['excess_bearing']:+.3f} "
                f"| {r['R_excess_recording']:+.3f} | {r['R_excess_bearing']:+.3f} |"
            )

    def check(name, ok, detail):
        lines.append(f"- **{name}: {'PASS' if ok else 'FAIL'}** — {detail}")

    lines += ["", "## Primary verdicts (logistic regression, frozen v2 criteria)", ""]
    ok, details = True, []
    for contrast in ("window", "condition"):
        zero = bearing[0][contrast]
        for level in ("recording", "bearing"):
            if zero[f"exposure_{level}"] > 0:
                details.append(f"{contrast}/{level} excess {zero[f'excess_{level}']:+.3f}")
                ok &= zero[f"excess_{level}"] <= 0.05
        details.append(f"{contrast} |Δ| {abs(zero['delta']):.3f}")
        ok &= abs(zero["delta"]) <= 0.02
    check("C0 signatures off (excess near chance, |Δ| near zero)", ok, "; ".join(details))

    for contrast in ("window", "condition"):
        eb = [r[contrast]["excess_bearing"] for r in bearing]
        db = [r[contrast]["delta"] for r in bearing]
        ok = (
            _rho(STRENGTHS, eb) >= 0.9 and _rho(STRENGTHS, db) >= 0.9
            and bearing[-1][contrast]["excess_bearing"] >= 0.30
            and bearing[-1][contrast]["delta"] >= 0.10
        )
        check(
            f"C1 bearing signature ({contrast})", ok,
            f"rho(s,excess_bearing)={_rho(STRENGTHS, eb):.2f}, rho(s,Δ)={_rho(STRENGTHS, db):.2f}, "
            f"s=4 excess={bearing[-1][contrast]['excess_bearing']:+.3f}, s=4 Δ={bearing[-1][contrast]['delta']:.3f}",
        )

    er = [r["window"]["excess_recording"] for r in recording]
    dw = [r["window"]["delta"] for r in recording]
    ok = c2_check(dw, er, recording[-1]["window"]["delta"], recording[-1]["window"]["excess_recording"]) and all(
        r["condition"]["exposure_recording"] == 0 for r in recording
    )
    check(
        "C2 recording signature, primary LR (window; condition exposure 0)", ok,
        f"rho(s,excess_recording)={_rho(STRENGTHS, er):.2f}, rho(s,Δ)={_rho(STRENGTHS, dw):.2f}, "
        f"s=4 excess={recording[-1]['window']['excess_recording']:+.3f}, s=4 Δ={recording[-1]['window']['delta']:.3f}",
    )

    sep_details, ok = [], True
    for contrast in ("window", "condition"):
        at2 = bearing[3][contrast]
        sep = at2["R_excess_bearing"] - at2["R_excess_recording"]
        sep_details.append(f"{contrast} R_excess_bearing-R_excess_recording {sep:+.3f}")
        ok &= sep >= 0.20
        if contrast == "window":
            margin = at2["r_recording"] - at2["chance_recording_within_bearing"]
            sep_details.append(f"window r_recording-within-bearing-chance {margin:+.3f}")
            ok &= margin <= 0.05
    check("C3 separation at s_bearing=2 (recording off)", ok, "; ".join(sep_details))

    lines += [
        "",
        "## Exploratory C2 by classifier (non-governing; same thresholds applied descriptively)",
        "",
        "| Model | rho(s,Δ) | s=4 Δ | s=4 excess_rec | Meets frozen C2 thresholds? |",
        "|---|---|---|---|---|",
    ]
    for model_name in ("stump", "rf", "svm"):
        deltas, excesses = [], []
        for s in STRENGTHS:
            res = evaluate(0.0, s, model_name=model_name)["window"]
            deltas.append(res["delta"])
            excesses.append(res["excess_recording"])
        ok = c2_check(deltas, excesses, deltas[-1], excesses[-1])
        lines.append(
            f"| {model_name} | {_rho(STRENGTHS, deltas):.2f} | {deltas[-1]:+.3f} | {excesses[-1]:+.3f} | {'yes' if ok else 'no'} |"
        )
    lines.append("")
    out = ROOT / "docs" / "synthetic_results_v2.md"
    out.write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
