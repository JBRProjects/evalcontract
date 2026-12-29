# Preregistration: Can pre-training diagnostics predict evaluation leakage inflation in bearing-fault diagnosis?

Status: DRAFT v2 (Step 2 rewrite, 2026-12-29). Not binding. Becomes binding
only when committed with the tag `prereg-v1`, after (a) the author's full
firsthand read of Vieira et al. (arXiv:2509.22267) and Zhang & Yang
(*PLoS ONE* 2026, e0360519), (b) one outside reader (ideally a professor) has
reviewed this draft, and (c) the open decisions in §10 are resolved. No
experiment in §§5–8 may be run before tagging. The v1 draft (2026-11-01) asked
whether scores drop under stricter splits; Step 1 (`docs/literature.md`)
showed that question is already answered. This rewrite asks the surviving
prediction question instead.
Author: Jayaditya

## 1. Purpose and primary research question

Bearing-fault benchmarks routinely report near-perfect scores under
window-level splits that place windows from the same recording — and often
the same physical bearing under a different load — on both sides of the split.
Both primary papers for this study measured the resulting inflation directly
(deep models in both cases; see `docs/literature.md` for numbers). What
neither did, and what no bearing-fault paper found in Step 1 has done, is test
whether the size of the inflation can be **predicted before training a fault
classifier**, from properties of the data and the proposed split alone. A
pre-training predictor exists in single-cell biology (exposure ×
retrievability, "leakcheck"), where the grouping unit owns the label; whether
it transfers to bearings — where windows nest in recordings, recordings nest
in physical bearings, and operating condition is crossed with both — is the
open question.

**Primary research question.** Across the pre-specified contrasts in §5, does
bearing-level leak risk predict the realised leaky-minus-grouped performance
gap, and does it do so where recording-level leak risk does not?

## 2. Primary hypothesis (only one)

For each contrast (§5) and model (§6) define, from the data and split *before*
training any fault classifier:

- **Exposure** ε_level: fraction of test windows with at least one training
  window from the same unit, where level ∈ {recording, bearing}. Computable
  from split assignments and group sizes alone.
- **Retrievability** r_level: among exposed test windows, the fraction whose
  nearest training window (Euclidean distance in that model's standardized
  feature space, scaling fit on training windows only) comes from the same
  unit at that level.
- **Leak risk** R_level = ε_level × r_level.
- **Gap** Δ = macro-F1(leaky protocol) − macro-F1(grouped reference), §5, with
  training-set size/pool matched or the training set fixed across the two
  sides wherever the dataset structure allows (Vieira et al.'s fixed-training
  control; Zhang & Yang's pool ladder), so Δ is not confounded with reduced
  training diversity.

**H1 (primary).** Bearing-level leak risk R_bearing positively predicts Δ
across the §5 contrasts: Spearman ρ(R_bearing, Δ) > 0 over model-level gaps,
with inference clustered by contrast cluster (§5.1). The pre-specified
comparator is recording-level leak risk R_recording: the grouping-level test
is whether R_bearing tracks Δ in the condition-wise contrasts, where
R_recording ≈ 0 by construction (distinct recordings, same bearing) while
R_bearing > 0.

**Decision rule.** H1 is *supported* only if all of: (i) ρ(R_bearing, Δ) > 0;
(ii) its cluster-bootstrap 95% CI (resampling contrast clusters, §5.1)
excludes 0; and (iii) ρ(R_bearing, Δ) > ρ(R_recording, Δ) as point estimates.
Otherwise H1 is reported as *not supported*, whatever the individual gaps are.
No universal Δ magnitude threshold is imposed (justification in §8).

## 3. Secondary diagnostics (no hypothesis)

Reported for every contrast, with no decision rule and no claim to predict Δ:

- Recording-ID and bearing-ID linear probes (logistic regression on the
  model's features; chance level stated; class-conditioned variant as in
  Zhang & Yang §4.2).
- Adjacency correlation: mean |Pearson r| between adjacent windows of one
  recording vs windows sampled across recordings/bearings.
- Overlap sweep (0/25/50/75/90%) for the window-random contrasts only,
  reported as curves for both Δ and R.

These are demoted because Zhang & Yang already exhibit a case where the probe
is high (78%) while Δ ≈ 0 (saturated 4-class task): a probe demonstrates a
channel exists, not that it is exploited. They are retained as descriptive
diagnostics and as the Step-4 synthetic-validation checks.

## 4. Data

- **CWRU** (Case Western Reserve University), 12 kHz drive-end, as in v1:
  primary task 4-class fault type (normal, inner, ball, outer); secondary
  task 10-class type × diameter at the 6-o'clock outer-race position
  (0.007/0.014/0.021 in), following Zhang & Yang. Structure that matters:
  one recording per (class, load); each faulty type×diameter is a distinct
  physical bearing recorded at 4 loads; the healthy class is a single
  bearing configuration (drive-end + fan-end pair, recorded synchronously)
  across loads — see §10, decision D2, for the normal-class handling that
  must be frozen before tagging.
- **Paderborn (PU)** — second dataset, chosen because it admits true
  bearing-disjoint splits (multiple physical bearings per class, 20
  repetitions per bearing×condition), which CWRU does not. Provisional
  scope, to be verified against PU documentation during Step 3 manifest
  building: naturally damaged bearings plus healthy references
  (healthy K001–K006; outer KA04, KA15, KA16, KA22, KA30; inner KI04, KI14,
  KI16, KI17, KI18, KI21), 3-class task (healthy/inner/outer), as curated by
  Vieira et al.; combined-fault bearings excluded. Artificially damaged
  bearings are out of scope for the primary analysis.
- Neither dataset is redistributed; the repo stores download scripts,
  checksums, and a manifest (§9 of GUIDE.md, Step 3). Terms of use for both
  are checked before download and logged in `DECISIONS.md`.

## 5. Contrasts (the independent data points)

Grouped reference per dataset: **bearing-disjoint on PU**; on CWRU the
strictest feasible reference is fault-size/recording-grouped for faulty
classes (healthy-class caveat, §10 D2). "Leaky side" is the common literature
protocol being indicted. Old labels S1–S4 are retired; in particular **old S3
(leave-one-load-out) is relabelled condition-wise**: it still shares the
physical bearing across train/test (and, on the target side, the recording),
so it is an intermediate leaking protocol, not clean ground truth (Vieira et
al. §6.2–6.3; Zhang & Yang §4.4.6).

| ID | Dataset | Task | Leaky side | Grouped reference |
|---|---|---|---|---|
| C1 | CWRU | 4-class | Window-random | Recording/fault-size grouped |
| C2 | CWRU | 4-class | Condition-wise (cross-load) | Fault-size grouped |
| C3 | CWRU | 10-class | Window-random | Recording/fault-size grouped |
| C4 | CWRU | 10-class | Condition-wise (cross-load) | Fault-size grouped |
| P1 | PU | 3-class | Window-random | Bearing-disjoint |
| P2 | PU | 3-class | Condition-wise | Bearing-disjoint |
| P3 | PU | 3-class | Repetition-wise | Bearing-disjoint |

### 5.1 Counting

The independent unit is the **contrast cluster** (the 7 rows above). Windows,
seeds, and models are averaged or clustered within a cluster and never counted
as independent n. Model-level gaps are 7 clusters × 4 models = 28 values
clustered in 7 clusters, so effective n ≤ 7. Consequence, stated before any
results: only a very large monotonic association can yield a CI excluding 0
at cluster level, so the primary test may be a pilot estimate rather than a
confirmatory test. §10 D1 asks the outside reader to rule on this
(pilot framing vs adding a third bearing-disjoint dataset such as
UORED-VAFCLS or HUST before tagging). Synthetic data (Step 4) may calibrate
the diagnostics but adds no independent real-bearing evidence and is not
counted in n.

## 6. Models and features (CPU, fixed here)

All CPU-only, scikit-learn, as in v1 minus the majority baseline (retained
descriptively; excluded from H1 because its Δ reflects fold label composition,
not retrieval):

1. Decision stump on RMS + kurtosis (the r feature space is these 2 features).
2. Handcrafted features + logistic regression.
3. Handcrafted features + Random Forest.
4. Handcrafted features + SVM (RBF).

Models 2–4 share the handcrafted feature space (time-domain: RMS,
peak-to-peak, crest factor, skewness, kurtosis; frequency-domain: band
energies, spectral entropy, centroid; envelope-spectrum features), which is
also their r feature space (standardized on training windows only). For
model 1, r is computed in its 2-feature space — retrievability is
representation-specific, and that dependence is part of the test, not a
nuisance to be hidden. Hyperparameters tuned only inside training folds with
group-aware inner splits matching the contrast's grouped reference. Deep and
pretrained models remain out of scope (amendment route, §11).

## 7. Windowing and metrics

- Window length 2048 samples at 12 kHz on CWRU (primary; sensitivity 1024 /
  4096). PU sampling is 64 kHz; the PU window length in samples is frozen in
  Step 3 to a matched duration and recorded in `DECISIONS.md` before any PU
  run — flagged for the reader (§10, D3). Primary overlap 50% for
  window-random contrasts; the overlap sweep in §3 is secondary. No window
  crosses a recording boundary; the final partial window is dropped and the
  count recorded. No per-window normalization using test-time information;
  per-window z-scoring, if used, is within-window only and stated per run.
- Primary metric macro-F1 (Δ is a difference of macro-F1s). Secondary:
  accuracy, per-class recall, confusion matrices, and — for PU only, where
  bearing-disjoint folds can leave a class thin — fold-level class counts,
  reported not dropped.
- Seeds: 5 per (contrast × model) where randomness exists; seeds are averaged
  within cluster, never counted as n.
- Uncertainty for Δ within a cluster: bootstrap over recordings (CWRU) /
  bearings (PU), 2000 resamples. Uncertainty for H1: cluster bootstrap over
  the 7 contrast clusters (§5.1). Windows are never resampled.

## 8. Thresholds: what is decided, and why

- **No Δ magnitude threshold.** Step 1 found realised leakage gaps from ≈0
  (Zhang & Yang 4-class, saturated under both protocols) to +44 points
  (Vieira et al. PU repetition-wise, time-domain macro-AUROC), with the
  pool-size confound contributing 6–12 points in the few-shot audit. A single
  "Δ ≥ 0.05" rule (v1 H2) would call the saturated task a null result and the
  PU task a foregone conclusion. The primary decision rule therefore tests
  *prediction* (ρ and its CI, §2), not gap size.
- **CI-excludes-zero is the operative threshold**, per GUIDE.md §7.3's
  fallback: a threshold that cannot be justified from prior numbers is
  reworded as a CI rule. The one numeric element retained is the comparator
  inequality ρ_bearing > ρ_recording (point estimates), which encodes the
  grouping-level question directly: condition-wise contrasts C2/C4/P2 exist
  to discriminate the two levels.
- **Headroom/saturation is reported, not thresholded**: grouped-reference
  macro-F1 per cluster is published alongside Δ and R, so a reader can see
  when Δ ≈ 0 because there was no headroom (C1 expected) rather than because
  R failed. Any post-hoc headroom cutoff would be exploratory and labelled so.
- Every number above that came from the two primary papers must be verified
  against the author's full read (§10 D4) before tagging; thresholds derived
  from second-hand summaries are not binding.

## 9. Integrity rules

- No test-fold information in preprocessing, scaling, feature selection,
  tuning, or in computing ε/r (ε uses split assignments only; r uses training
  windows as the retrieval corpus and test windows only as queries).
- Every reported number traces to a stored run: config, seed, git commit,
  library versions. Failed runs are kept and reported.
- Diagnostics are validated on synthetic data with known leakage (Step 4)
  before touching CWRU/PU; synthetic results are reported separately and
  never pooled into the §5 clusters.
- Analyses beyond §§2–3 are labelled exploratory.
- Changes after tagging go in the amendment table (§11) with date, reason,
  and whether results had been seen.

## 10. Open decisions — resolve before `prereg-v1`

- **D1 (power).** 7 contrast clusters (§5.1): proceed as an explicitly pilot/
  estimation study, or add a third bearing-disjoint dataset (UORED-VAFCLS /
  HUST) before tagging? Reader to advise.
- **D2 (CWRU normal class).** Faulty classes admit fault-size grouping;
  the single healthy configuration does not admit a same-channel
  bearing-disjoint split. Options from the literature: DE-train/FE-test
  healthy handling (Vieira et al.), excluding healthy from condition-wise
  contrasts (Vieira et al. §6.3; Zhang & Yang task construction differs),
  or retaining normal in C1/C3 only. Must be frozen, with its leakage
  caveat stated, before tagging.
- **D3 (PU windowing/downsampling).** Window duration at 64 kHz, any
  resampling, and the natural-damage subset verification against PU docs.
- **D4 (reading).** Author's full firsthand read of both primary papers;
  every citation and number in §§1–8 re-checked against them. (Author has
  read as required, probably not in full, as of 2026-12-29.)
- **D5 (reader).** One outside reader, ideally a professor, reviews this
  draft; feedback and responses logged in `DECISIONS.md`. This is also the
  intended start of a research relationship — not a formality.
- **D6 (names/licence).** Re-check PyPI/GitHub availability of `evalcontract`
  before first release. (Apache-2.0 `LICENSE`, Copyright 2026 Jayaditya,
  added 2026-12-29.)

## 11. Deviations and amendments

| Date | Change | Results seen? |
|------|--------|---------------|
| 2026-12-29 | v2 rewrite (this draft): question narrowed to predicting Δ from ε×r; one primary hypothesis; probe/adjacency demoted to secondary; old S3 relabelled condition-wise (shares bearings); PU added as second dataset; 7 contrasts enumerated and counted before any test is chosen. Pre-tagging draft change, not an amendment. | No experiments run |
|      |        |               |

## 12. Known limitations (to state in the writeup)

- CWRU: one recording per (class, load), so recording, load, and (for faulty
  classes) bearing are entangled; grouped-reference performance there is a
  compound of recording- and condition-shift. PU is the dataset where the
  bearing level is cleanly identified — which is why the grouping-level
  comparator weights P2/P3 heavily.
- Cluster-level n = 7 (§5.1): the primary test can only detect very large
  monotonic associations. A null result does not show R is uninformative in
  general; it bounds what 7 clusters can show.
- Retrivability is representation- and model-specific (§6); R computed for
  the stump's 2 features and for the handcrafted space are different
  quantities, pooled only at cluster level with the clustering stated.
- Matching pool/training-set size across protocols (§2) is only partially
  achievable on CWRU's grouped reference; residual diversity differences are
  reported per contrast rather than assumed away.
- Two datasets, one rig each in effect: magnitudes do not transport to other
  testbeds without re-validation. Prediction is not causation: R tracking Δ
  does not prove retrieval is the mechanism (cf. Zhang & Yang's pool-size
  finding, controlled here by matching but not eliminated).
