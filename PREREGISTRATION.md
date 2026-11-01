# Preregistration: Evaluation leakage in bearing-fault diagnosis

Status: DRAFT. Becomes binding when committed with the tag `prereg-v1`, before any experiment is run.
Author: Jayaditya
Drafted: 2026-11-01
Working repo name: `evalcontract` (chosen 2026-11-01; free on PyPI at that date, recheck before publishing)

## 1. Purpose

Many published bearing-fault results on the CWRU dataset use random window-level train/test splits, so windows from the same recording land on both sides of the split. This study measures how much reported performance depends on the split protocol, and tests whether leakage can be detected directly from the data and splits.

Nothing in this document is a result. Every threshold below is a pre-committed decision rule, not an observation.

## 2. Research questions

- RQ1. For fixed models and features, how does performance change across split protocols of increasing strictness?
- RQ2. Does the size of the inflation depend on model family?
- RQ3. Can leakage be detected without relying on the fault labels?

## 3. Data

- Primary dataset: Case Western Reserve University Bearing Data Center (CWRU). Confirm current terms of use before redistribution; the repo stores a download script and checksums, not the data.
- Signal and sampling rate: drive-end accelerometer at the 12 kHz rate for the primary analysis. Fan-end and 48 kHz data are secondary and not part of the primary analysis.
- Manifest: every recording gets a row with file name, fault type, fault diameter, motor load, nominal speed, sampling rate, sensor. The manifest is checked against the dataset's own documentation, and discrepancies are logged in `DECISIONS.md`.
- Tasks:
  - Primary: 4-class fault type (normal, inner race, ball, outer race).
  - Secondary: fault type x diameter classes.
- Outer-race recordings at different sensor positions are treated as the same class; the position is kept as metadata.

## 4. Windowing

- Window length: 2048 samples (primary). Sensitivity check at 1024 and 4096.
- Overlap: primary 50%. Overlap sweep at 0%, 25%, 50%, 75%, 90%.
- Every window carries recording ID, start index, and class label. No window crosses a recording boundary.
- No per-window normalization that uses test-time information. Any scaling is fit on training data only.

## 5. Split protocols (independent variable)

| ID | Protocol | Definition |
|----|----------|------------|
| S1 | Random windows | Stratified random split over all windows, 5 folds |
| S2 | Recording-grouped | Group k-fold; all windows from a recording stay together; stratified by class where possible |
| S3 | Cross-load | Leave-one-load-out (train on three motor loads, test on the fourth) |
| S4 | Cross-severity | Leave-one-diameter-out; normal recordings are partitioned by load, since they have no diameter |

Each splitter must be accompanied by an automated test asserting that no group appears on both sides where the protocol forbids it. Folds that cannot contain all classes are reported, not silently dropped.

## 6. Models

All CPU, fixed in this preregistration:

1. Majority-class baseline.
2. Threshold baseline: decision stump on RMS and kurtosis.
3. Handcrafted features + logistic regression.
4. Handcrafted features + Random Forest.
5. Handcrafted features + SVM (RBF).

Features: time-domain (RMS, peak-to-peak, crest factor, skewness, kurtosis), frequency-domain (band energies, spectral entropy, spectral centroid), and envelope-spectrum features. Hyperparameters are tuned only inside training folds, using group-aware inner splits for S2-S4.

Deep and pretrained models are explicitly out of scope for this preregistration. They will be added through a dated amendment (Section 11) once the baseline results exist.

## 7. Metrics and uncertainty

- Primary metric: macro-F1. Secondary: accuracy, per-class recall, confusion matrices.
- Seeds: 5 per configuration where randomness exists.
- Confidence intervals: bootstrap resampled over recordings (not windows), 2000 resamples, percentile intervals. Resampling windows is not allowed because it would reproduce the leakage inside the uncertainty estimate.

## 8. Hypotheses and decision rules

Thresholds below are initial choices and must be justified in `DECISIONS.md` before the tag is created.

- H1. Under S1, every model except the majority baseline reaches macro-F1 >= 0.95.
  - Supported if met for all four non-majority models; otherwise reported as not supported.
- H2. Moving from S1 to S2 lowers macro-F1 by at least 0.05 for at least one non-trivial model, with the bootstrap CI of the difference excluding zero.
- H3. Moving from S2 to S3 and from S2 to S4 each lowers macro-F1 further for at least one model (CI of the difference excluding zero), and the ranking of models changes in at least one of these protocols (Kendall tau reported).
- H4. A recording-ID probe (a classifier predicting which recording a window came from, evaluated on held-out windows of the same recordings) achieves accuracy well above chance (chance = 1 / number of recordings), and across the overlap sweep its score correlates positively with the S1-minus-S2 gap (Spearman rho reported with CI).

Additional diagnostics (reported, no decision rule): nearest-neighbor audit (fraction of test windows whose nearest training window comes from the same recording) and the overlap-sweep curves.

## 9. Integrity rules

- No test-fold information in preprocessing, feature scaling, feature selection, or tuning.
- All reported numbers come from executed code with a stored config, seed, git commit, and library versions.
- Failed runs and unsupported hypotheses are reported.
- Analyses not listed here are labeled exploratory in the writeup.

## 10. Known limitations to state in the writeup

- CWRU is small and most conditions correspond to a single recording per sensor, so grouped splits remove entire conditions from training; this is part of what is being measured, but it limits generalizing to other datasets.
- Seeded runs vary only model randomness, not the recordings themselves; recording-level bootstrap addresses part of this.
- Results on one dataset do not establish a general rule. A second bearing dataset is a stretch goal.
- Detection of leakage by the probe does not prove the leakage drives the metric gap; H4 tests association only.

## 11. Deviations and amendments

Any change after tagging is logged here with date, reason, and whether results had already been seen.

| Date | Change | Results seen? |
|------|--------|---------------|
|      |        |               |
