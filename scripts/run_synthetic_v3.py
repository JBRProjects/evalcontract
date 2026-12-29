#!/usr/bin/env python3
"""Synthetic validation v3 run. Frozen by docs/synthetic_criteria_v3.md
(committed before this run): label-restricted NN search, normalized excess,
|excess| <= 0.05 near-chance, C0 judged on the mean of 20 seeds
(41001-41020), C1-C3 on primary seed 41001, all other thresholds unchanged
from v2. Writes docs/synthetic_results_v3.md; v1/v2 records untouched.
Synthetic training only.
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
PRIMARY_SEED = 41001
C0_SEEDS = list(range(41001, 41021))
PRIMARY_WINDOW_SEED = 2000


def _eval_split(X, windows, train_pos, leaky_pos, clean_pos):
    y = windows["label"].to_numpy()
    scaler = StandardScaler().fit(X[train_pos])
    Xtr = scaler.transform(X[train_pos])
    model = LogisticRegression(max_iter=1000).fit(Xtr, y[train_pos])
    stats = retrieval_stats(
        Xtr,
        windows["recording_id"].to_numpy()[train_pos],
        windows["bearing_id"].to_numpy()[train_pos],
        scaler.transform(X[leaky_pos]),
        windows["recording_id"].to_numpy()[leaky_pos],
        windows["bearing_id"].to_numpy()[leaky_pos],
        train_label=y[train_pos],
        test_label=y[leaky_pos],
    )
    f1_leaky = f1_score(y[leaky_pos], model.predict(scaler.transform(X[leaky_pos])), average="macro")
    f1_clean = f1_score(y[clean_pos], model.predict(scaler.transform(X[clean_pos])), average="macro")
    return {**stats, "delta": f1_leaky - f1_clean}


def evaluate(s_bearing: float, s_recording: float, seed: int, window_seed: int) -> dict:
    config = SyntheticConfig(seed=seed)
    manifest = synthetic_manifest(config)
    windows, X = generate_windows(
        manifest, s_bearing=s_bearing, s_recording=s_recording, config=config
    )
    pos = {wid: i for i, wid in enumerate(windows["window_id"])}
    rec_pos = {rid: g.index.to_numpy() for rid, g in windows.groupby("recording_id")}

    def positions(ids):
        return np.array([pos[w] for w in ids], dtype=int)

    def recording_positions(ids):
        return np.concatenate([rec_pos[r] for r in ids])

    window_rows = [
        _eval_split(
            X, windows, positions(s.train_windows),
            positions(s.leaky_test_windows), positions(s.clean_test_windows),
        )
        for s in iter_window_contrast_splits(windows, "Pn1", seed=window_seed)
    ]
    condition_rows = [
        _eval_split(
            X, windows, recording_positions(s.clean_train),
            recording_positions(s.leaky_test), recording_positions(s.clean_test),
        )
        for s in enumerate_contrast_splits(manifest, "Pn2")
    ]
    return {
        "window": pd.DataFrame(window_rows).mean(numeric_only=True).to_dict(),
        "condition": pd.DataFrame(condition_rows).mean(numeric_only=True).to_dict(),
    }


def _rho(a, b):
    return float(spearmanr(a, b).statistic)


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    # --- C0: zero signatures over 20 seeds (judged on seed means) ---
    c0_rows = []
    for i, seed in enumerate(C0_SEEDS):
        res = evaluate(0.0, 0.0, seed=seed, window_seed=PRIMARY_WINDOW_SEED + i)
        c0_rows.append(
            {
                "seed": seed,
                "window_excess_recording": res["window"]["excess_recording"],
                "window_excess_bearing": res["window"]["excess_bearing"],
                "window_delta": res["window"]["delta"],
                "condition_excess_bearing": res["condition"]["excess_bearing"],
                "condition_delta": res["condition"]["delta"],
            }
        )
    c0 = pd.DataFrame(c0_rows)

    # --- C1-C3 sweeps on the primary seed ---
    primary = {("bearing", 0.0): evaluate(0.0, 0.0, PRIMARY_SEED, PRIMARY_WINDOW_SEED)}
    for s in STRENGTHS:
        if s == 0.0:
            continue
        primary[("bearing", s)] = evaluate(s, 0.0, PRIMARY_SEED, PRIMARY_WINDOW_SEED)
        primary[("recording", s)] = evaluate(0.0, s, PRIMARY_SEED, PRIMARY_WINDOW_SEED)
    primary[("recording", 0.0)] = primary[("bearing", 0.0)]
    bearing = [primary[("bearing", s)] for s in STRENGTHS]
    recording = [primary[("recording", s)] for s in STRENGTHS]

    lines = [
        "# Synthetic validation results v3 (label-restricted, normalized excess)",
        "",
        "Run: `scripts/run_synthetic_v3.py` vs frozen `docs/synthetic_criteria_v3.md`",
        "(committed before this run). v1/v2 criteria and results unchanged.",
        "Synthetic training only (logistic regression).",
        "",
        "## C0: zero signatures, mean of 20 seeds (41001-41020)",
        "",
        "| Seed | Window Δ | Window excess_rec | Window excess_bear | Condition Δ | Condition excess_bear |",
        "|---|---|---|---|---|---|",
    ]
    for _, r in c0.iterrows():
        lines.append(
            f"| {int(r['seed'])} | {r['window_delta']:+.3f} | {r['window_excess_recording']:+.3f} "
            f"| {r['window_excess_bearing']:+.3f} | {r['condition_delta']:+.3f} | {r['condition_excess_bearing']:+.3f} |"
        )
    lines.append(
        f"\nSeed means: window Δ {c0['window_delta'].mean():+.3f} "
        f"(|Δ| range {c0['window_delta'].abs().min():.3f}..{c0['window_delta'].abs().max():.3f}), "
        f"condition Δ {c0['condition_delta'].mean():+.3f}; "
        f"window excess_rec {c0['window_excess_recording'].mean():+.3f}, "
        f"window excess_bear {c0['window_excess_bearing'].mean():+.3f}, "
        f"condition excess_bear {c0['condition_excess_bearing'].mean():+.3f}."
    )

    def check(name, ok, detail):
        lines.append(f"- **{name}: {'PASS' if ok else 'FAIL'}** — {detail}")

    lines += ["", "## Primary verdicts (frozen v3 criteria)", ""]
    ok = (
        abs(c0["window_excess_recording"].mean()) <= 0.05
        and abs(c0["window_excess_bearing"].mean()) <= 0.05
        and abs(c0["condition_excess_bearing"].mean()) <= 0.05
        and abs(c0["window_delta"].mean()) <= 0.02
        and abs(c0["condition_delta"].mean()) <= 0.02
    )
    check(
        "C0 zero signatures, 20-seed means (|excess|<=0.05, |mean Δ|<=0.02)", ok,
        f"mean excess_rec {c0['window_excess_recording'].mean():+.3f}, "
        f"mean excess_bear window {c0['window_excess_bearing'].mean():+.3f} / "
        f"condition {c0['condition_excess_bearing'].mean():+.3f}; "
        f"mean Δ window {c0['window_delta'].mean():+.3f} / condition {c0['condition_delta'].mean():+.3f}",
    )

    lines += [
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

    for contrast in ("window", "condition"):
        eb = [r[contrast]["excess_bearing"] for r in bearing]
        db = [r[contrast]["delta"] for r in bearing]
        ok = (
            _rho(STRENGTHS, eb) >= 0.9 and _rho(STRENGTHS, db) >= 0.9
            and bearing[-1][contrast]["excess_bearing"] >= 0.30
            and bearing[-1][contrast]["delta"] >= 0.10
        )
        check(
            f"C1 bearing signature ({contrast}, seed {PRIMARY_SEED})", ok,
            f"rho(s,excess_bearing)={_rho(STRENGTHS, eb):.2f}, rho(s,Δ)={_rho(STRENGTHS, db):.2f}, "
            f"s=4 excess={bearing[-1][contrast]['excess_bearing']:+.3f}, s=4 Δ={bearing[-1][contrast]['delta']:.3f}",
        )

    er = [r["window"]["excess_recording"] for r in recording]
    dw = [r["window"]["delta"] for r in recording]
    ok = (
        _rho(STRENGTHS, er) >= 0.9 and _rho(STRENGTHS, dw) >= 0.9
        and recording[-1]["window"]["excess_recording"] >= 0.30
        and recording[-1]["window"]["delta"] >= 0.10
        and all(r["condition"]["exposure_recording"] == 0 for r in recording)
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
    lines.append("")
    out = ROOT / "docs" / "synthetic_results_v3.md"
    out.write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
