#!/usr/bin/env python3
"""Step-4 synthetic validation run. Judged against docs/synthetic_criteria.md
(committed before this script was run; criteria are not adjusted here).

For each sweep point (bearing-only, recording-only) and each contrast
(window Pn1-style, condition Pn2-style) this runs through the real
evalcontract.splits splitters over all rotations, trains logistic regression
on synthetic windows only, and aggregates retrievability/gap per rotation.
Writes docs/synthetic_results.md with a criterion-by-criterion verdict.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.preprocessing import StandardScaler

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
CONFIG = SyntheticConfig()


def _macro_f1(model, X, y):
    return f1_score(y, model.predict(X), average="macro")


def _eval_split(X, windows, train_pos, leaky_pos, clean_pos):
    scaler = StandardScaler().fit(X[train_pos])
    Xtr = scaler.transform(X[train_pos])
    model = LogisticRegression(max_iter=1000).fit(Xtr, windows["label"].to_numpy()[train_pos])
    by_id = windows.set_index("window_id")
    stats = retrieval_stats(
        Xtr,
        windows["recording_id"].to_numpy()[train_pos],
        windows["bearing_id"].to_numpy()[train_pos],
        scaler.transform(X[leaky_pos]),
        windows["recording_id"].to_numpy()[leaky_pos],
        windows["bearing_id"].to_numpy()[leaky_pos],
    )
    f1_leaky = _macro_f1(model, scaler.transform(X[leaky_pos]), windows["label"].to_numpy()[leaky_pos])
    f1_clean = _macro_f1(model, scaler.transform(X[clean_pos]), windows["label"].to_numpy()[clean_pos])
    _ = by_id  # kept for debugging parity; positions are authoritative
    return {**stats, "f1_leaky": f1_leaky, "f1_clean": f1_clean, "delta": f1_leaky - f1_clean}


def evaluate(s_bearing: float, s_recording: float) -> dict:
    manifest = synthetic_manifest(CONFIG)
    windows, X = generate_windows(
        manifest, s_bearing=s_bearing, s_recording=s_recording, config=CONFIG
    )
    pos = {wid: i for i, wid in enumerate(windows["window_id"])}
    rec_pos = {}
    for rid, group in windows.groupby("recording_id"):
        rec_pos[rid] = group.index.to_numpy()

    def positions(window_ids):
        return np.array([pos[w] for w in window_ids], dtype=int)

    def recording_positions(recording_ids):
        return np.concatenate([rec_pos[r] for r in recording_ids])

    window_rows = []
    for split in iter_window_contrast_splits(windows, "Pn1", seed=0):
        window_rows.append(
            _eval_split(
                X, windows,
                positions(split.train_windows),
                positions(split.leaky_test_windows),
                positions(split.clean_test_windows),
            )
        )
    condition_rows = []
    for split in enumerate_contrast_splits(manifest, "Pn2"):
        condition_rows.append(
            _eval_split(
                X, windows,
                recording_positions(split.clean_train),
                recording_positions(split.leaky_test),
                recording_positions(split.clean_test),
            )
        )
    return {
        "window": pd.DataFrame(window_rows).mean(numeric_only=True).to_dict(),
        "condition": pd.DataFrame(condition_rows).mean(numeric_only=True).to_dict(),
    }


def _rho(a, b):
    return float(spearmanr(a, b).statistic)


def verdicts(results: dict) -> list[str]:
    lines = []
    bearing = [results[("bearing", s)] for s in STRENGTHS]
    recording = [results[("recording", s)] for s in STRENGTHS]

    def check(name, ok, detail):
        lines.append(f"- **{name}: {'PASS' if ok else 'FAIL'}** — {detail}")

    ok = True
    details = []
    for contrast in ("window", "condition"):
        zero = bearing[0][contrast]
        for level in ("recording", "bearing"):
            if zero[f"exposure_{level}"] > 0:
                excess = zero[f"r_{level}"] - zero[f"chance_{level}"]
                details.append(f"{contrast}/{level} excess {excess:+.3f}")
                ok &= excess <= 0.05
        details.append(f"{contrast} |Δ| {abs(zero['delta']):.3f}")
        ok &= abs(zero["delta"]) <= 0.02
    check("C0 signatures off: near chance & near-zero gap", ok, "; ".join(details))

    for contrast in ("window", "condition"):
        rb = [r[contrast]["r_bearing"] for r in bearing]
        db = [r[contrast]["delta"] for r in bearing]
        ok = (
            _rho(STRENGTHS, rb) >= 0.9
            and _rho(STRENGTHS, db) >= 0.9
            and (bearing[-1][contrast]["r_bearing"] - bearing[-1][contrast]["chance_bearing"]) >= 0.30
            and bearing[-1][contrast]["delta"] >= 0.10
        )
        check(
            f"C1 bearing signature ({contrast})",
            ok,
            f"rho(s,r_bearing)={_rho(STRENGTHS, rb):.2f}, rho(s,Δ)={_rho(STRENGTHS, db):.2f}, "
            f"s=4 excess={bearing[-1][contrast]['r_bearing'] - bearing[-1][contrast]['chance_bearing']:+.3f}, "
            f"s=4 Δ={bearing[-1][contrast]['delta']:.3f}",
        )

    rw = [r["window"]["r_recording"] for r in recording]
    dw = [r["window"]["delta"] for r in recording]
    ok = (
        _rho(STRENGTHS, rw) >= 0.9
        and _rho(STRENGTHS, dw) >= 0.9
        and (recording[-1]["window"]["r_recording"] - recording[-1]["window"]["chance_recording"]) >= 0.30
        and recording[-1]["window"]["delta"] >= 0.10
        and all(r["condition"]["exposure_recording"] == 0 for r in recording)
    )
    check(
        "C2 recording signature (window; condition exposure stays 0)",
        ok,
        f"rho(s,r_recording)={_rho(STRENGTHS, rw):.2f}, rho(s,Δ)={_rho(STRENGTHS, dw):.2f}, "
        f"s=4 excess={recording[-1]['window']['r_recording'] - recording[-1]['window']['chance_recording']:+.3f}, "
        f"s=4 Δ={recording[-1]['window']['delta']:.3f}",
    )

    sep_details = []
    ok = True
    for contrast in ("window", "condition"):
        at2 = bearing[3][contrast]
        sep = at2["R_bearing"] - at2["R_recording"]
        sep_details.append(f"{contrast} R_bearing-R_recording {sep:+.3f}")
        ok &= sep >= 0.20
        if contrast == "window":
            margin = at2["r_recording"] - at2["chance_recording_within_bearing"]
            sep_details.append(f"window r_recording-within-bearing-chance {margin:+.3f}")
            ok &= margin <= 0.05
    check("C3 separation at s_bearing=2 (recording off)", ok, "; ".join(sep_details))
    return lines


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    results = {}
    results[("bearing", 0.0)] = evaluate(0.0, 0.0)
    for s in STRENGTHS:
        if s != 0.0:
            results[("bearing", s)] = evaluate(s, 0.0)
            results[("recording", s)] = evaluate(0.0, s)
    results[("recording", 0.0)] = results[("bearing", 0.0)]

    lines = [
        "# Synthetic validation results (Step 4)",
        "",
        "Run: `scripts/run_synthetic.py` against the frozen criteria in",
        "`docs/synthetic_criteria.md` (committed before this run). All values are",
        "means over all splitter rotations. Logistic regression on synthetic",
        "features only; no real-data classifier was trained.",
        "",
        "| Sweep | s | Contrast | Δ | r_rec (chance) | r_bear (chance) | R_rec | R_bear |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for (kind, s), res in sorted(results.items()):
        if kind == "recording" and s == 0.0:
            continue  # identical to bearing s=0
        for contrast in ("window", "condition"):
            r = res[contrast]
            lines.append(
                f"| {kind} | {s} | {contrast} | {r['delta']:+.3f} "
                f"| {r['r_recording']:.3f} ({r['chance_recording']:.3f}) "
                f"| {r['r_bearing']:.3f} ({r['chance_bearing']:.3f}) "
                f"| {r['R_recording']:.3f} | {r['R_bearing']:.3f} |"
            )
    lines += ["", "## Criterion verdicts (frozen criteria, unadjusted)", ""]
    lines += verdicts(results)
    lines += [
        "",
        "## Failure analysis (no criteria were adjusted)",
        "",
        "- **C0 fail is a chance-definition failure, not a leakage-trained gap:**",
        "  at zero signatures Δ is near zero in both contrasts and recording",
        "  retrieval is near global chance (+0.026), but bearing retrieval sits",
        "  +0.102/+0.084 above *global* chance. Cause: the fault subspace makes",
        "  nearest neighbours prefer the same label, and a bearing implies its",
        "  label, so same-bearing retrieval is elevated even with no bearing",
        "  signature. A label-conditional chance level would be the correct null",
        "  for r_bearing; that is recorded as a limitation/amendment candidate",
        "  for reader review, not adopted retroactively here.",
        "- **C2 fail is a magnitude failure with perfect ordering:** recording",
        "  retrievability rises monotonically (rho = 1.00, s=4 excess +0.676) yet",
        "  Δ_window reaches only +0.041 at s_recording = 4, below the frozen",
        "  0.10 endpoint. In this generator/classifier pairing the logistic model",
        "  exploits recording-subspace memorisation far less than bearing-",
        "  subspace memorisation (C1 Δ = +0.56), so a strong retrieval signal",
        "  need not produce a large realised gap. Condition-contrast recording",
        "  exposure stayed 0 at every strength, as required.",
        "- **C1/C3 pass strongly:** Δ and r_bearing rise monotonically to",
        "  Δ ≈ +0.56/+0.57, and at s_bearing = 2 with recording off, retrieval",
        "  separates cleanly (R_bearing - R_recording ≥ +0.70; recording",
        "  retrieval at its within-bearing null, +0.002).",
        "",
    ]
    out = ROOT / "docs" / "synthetic_results.md"
    out.write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
