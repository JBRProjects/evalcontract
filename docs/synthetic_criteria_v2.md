# Synthetic validation v2: label-conditional excess (frozen before rerun)

_Frozen 2026-12-29 before the v2 run. The original criteria
(`docs/synthetic_criteria.md`, committed `c408500`) and original results
(`docs/synthetic_results.md`, commit `5bc6203`) are kept unchanged. This v2
changes exactly one thing — the retrievability definition — plus the seeds.
All numeric thresholds below are the original thresholds, unchanged._

## Why the definition changes

Original C0 failed for a definitional reason, not a leakage effect: at zero
bearing/recording signatures, Δ was near zero and recording retrieval was
near global chance, but bearing retrieval sat +0.102/+0.084 above global
chance. Cause: the fault subspace makes nearest neighbours prefer the same
label, and a bearing implies its label, so same-bearing retrieval is elevated
even when no bearing signature exists. Global chance (share of all training
windows from the same unit) does not condition on the label preference that
any real feature space will also have.

**New primary retrievability definition:** label-conditional excess,
`excess_level = r_level - chance_level_given_label`, where the conditional
chance for a test window is the share of *same-label* training windows from
the same unit. Leak risk becomes `R_excess = exposure * excess`.
Raw r, global chance, and R are still returned by `retrieval_stats` for
comparability; verdicts below use the excess quantities.

## Frozen v2 protocol

- Generator/classifier/contrasts identical to v1 except:
  - generator seed **20261230** (was 20261229), window-split base seed
    **1000** (was 0). Logistic regression remains the primary classifier.
  - retrievability as defined above (labels passed to `retrieval_stats`).
- Sweep, nesting, contrasts (Pn1-style window, Pn2-style condition, all
  rotations averaged): unchanged from v1.
- **Same thresholds, applied to the new excess:**
  - Near chance: `excess <= 0.05` (both levels, both contrasts, where
    exposure > 0). Near-zero gap unchanged: `|Δ| <= 0.02`.
  - C1: Spearman(s, excess_bearing) >= 0.9 and Spearman(s, Δ) >= 0.9, both
    contrasts; at s=4 excess_bearing >= 0.30 and Δ >= 0.10.
  - C2 (primary, logistic regression): Spearman(s, excess_recording) >= 0.9
    and Spearman(s, Δ) >= 0.9 in the window contrast; at s=4
    excess_recording >= 0.30 and Δ >= 0.10; condition-contrast recording
    exposure must stay 0.
  - C3 at s_bearing=2, recording off: R_excess_bearing - R_excess_recording
    >= 0.20 in both contrasts, and window r_recording <= within-bearing
    chance + 0.05 (unchanged second clause).

## Exploratory extension (separate, non-governing)

C2 is additionally run — **exploratory only**, reported separately from the
primary verdicts — with three other classifiers on the same synthetic
features/splits: decision stump (depth-1 tree, all 24 features; note this
differs from the preregistration's 2-feature RMS/kurtosis stump, which has
no synthetic analogue), Random Forest (200 trees, seed 0), SVM-RBF (C=1).
The same C2 numeric thresholds are applied descriptively per model
(Spearman >= 0.9, endpoint excess >= 0.30, Δ >= 0.10) to see whether
classifier family changes the retrieval-to-gap translation that failed for
logistic regression in v1. Exploratory results do not revise any criterion.

## Reporting

`docs/synthetic_results_v2.md` (primary verdicts + exploratory C2 table).
Original v1 criteria/results remain in place, unedited, as the record of the
first run.
