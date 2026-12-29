# Synthetic validation: pass criteria (committed before any run)

_Frozen 2026-12-29, before the generator is run. Results will be reported
against these criteria exactly as written — failures included, no tuning of
criteria, generator parameters, or thresholds after seeing outcomes. Any
change after this commit is a new, dated criterion and the original verdict
stands alongside it._

## Generator (frozen design)

Window feature vectors (dim 24, three disjoint 8-dim subspaces):

```
x = fault[label] * 0.6
  + bearing[bearing_id] * s_bearing
  + recording[recording_id] * s_recording
  + N(0, 1)                                        (all 24 dims)
```

- Signature vectors: per-label / per-bearing / per-recording random Gaussian
  vectors (entries N(0,1) before scaling), drawn from a seed-fixed RNG.
- Nesting mirrors the PU manifest: 3 labels (healthy/inner/outer) x
  4 bearings per label x 3 conditions x 2 repetitions = 72 recordings,
  30 windows per recording = 2,160 windows. Every bearing carries one label;
  recordings nest in bearing x condition x repetition.
- Sweep: `s = 0, 0.5, 1, 2, 4`, applied to **one signature at a time**
  (bearing-only: s_recording = 0; recording-only: s_bearing = 0;
  fault subspace always on at 0.6, noise always on).
- Contrasts through the real splitters (`evalcontract.splits`): window
  (Pn1-style, `iter_window_contrast_splits`) and condition (Pn2-style,
  `enumerate_contrast_splits`), all rotations averaged equally.
- Classifier (synthetic training allowed): logistic regression on features
  standardized using training windows only, macro-F1. The leaky and clean
  arms share the identical training windows; Δ = macro-F1(leaky test) -
  macro-F1(clean test), averaged over rotations.
- Retrivability r_level: among exposed test windows (a same-unit training
  window exists), fraction whose nearest training window (Euclidean, same
  standardized feature space) is from the same unit. Units: recording,
  bearing. R_level = exposure x r_level (exposure = 0 makes R = 0 and r
  undefined; reported as such, never imputed).

## Numeric definitions

- **Chance level for r_level** (global): mean over exposed test windows of
  (train windows from the same unit / all train windows) — the probability a
  uniformly random training window is a same-unit match.
- **Within-bearing chance for r_recording**: mean over exposed test windows
  of (train windows from the same recording / train windows from the same
  bearing). This is the correct null for recording retrieval once bearing
  retrieval is already happening.
- **Near chance**: `r_level - chance_level <= 0.05` (absolute, 5 points).
- **Near zero gap**: `|Delta| <= 0.02` macro-F1 (2 points).

## Pass criteria

- **C0 (signatures off).** At s_bearing = s_recording = 0, for both contrasts
  and both levels: near chance (`r - chance <= 0.05`, or exposure = 0), and
  near-zero gap (`|Delta| <= 0.02`).
- **C1 (bearing signature).** Bearing-only sweep, both contrasts:
  Spearman(s_bearing, r_bearing) >= 0.9 and Spearman(s_bearing, Delta) >= 0.9;
  at s_bearing = 4, r_bearing exceeds its chance level by >= 0.30 and
  Delta >= 0.10.
- **C2 (recording signature).** Recording-only sweep, window contrast:
  Spearman(s_recording, r_recording) >= 0.9 and
  Spearman(s_recording, Delta) >= 0.9; at s_recording = 4, r_recording
  exceeds its chance level by >= 0.30 and Delta >= 0.10. (In the condition
  contrast recording exposure is 0 by construction, so r_recording/R_recording
  must stay 0 at every s_recording — checked, not a pass/fail discriminator.)
- **C3 (separation, bearing signature only).** At s_bearing = 2,
  s_recording = 0, both contrasts: R_bearing - R_recording >= 0.20, and in
  the window contrast r_recording <= within-bearing chance + 0.05 (retrieval
  finds the bearing but not the recording, beyond the within-bearing null).

## Reporting

`docs/synthetic_results.md` will tabulate, per sweep point and contrast:
exposure, r, chance, R at both levels, clean/leaky macro-F1, Delta; then a
criterion-by-criterion PASS/FAIL verdict against C0-C3 above. Generator code
and diagnostics live in `src/evalcontract/synthetic.py`; the run script is
`scripts/run_synthetic.py`. No real-data classifier is trained in this stage.
