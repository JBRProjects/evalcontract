# Preregistration: Can pre-training diagnostics predict evaluation leakage inflation in bearing-fault diagnosis?

Status: DRAFT v3 (Step 2 rewrite, revised 2026-12-29). Not binding. Becomes binding
only when committed with the tag `prereg-v1`, after (a) the author's full
firsthand read of Vieira et al. (arXiv:2509.22267) and Zhang & Yang
(*PLoS ONE* 2026, e0360519) and (b) the open decisions in §10 that block the
tag are resolved. (An outside-reader requirement was removed as a tagging
condition on 2026-12-29; see §10 D5 and DECISIONS.md.) No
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
- **Retrivability** (primary definition, adopted from synthetic v3): the
  nearest-neighbour search is **restricted to training windows with the test
  window's label** (Euclidean distance in that model's standardized feature
  space, scaling fit on training windows only). Let r_level be the fraction
  of exposed test windows whose restricted nearest neighbour is from the
  same unit, and chance_level|label the mean share of same-label training
  windows from the same unit. Retrievability is the **normalized excess**
  `excess_level = (r_level − chance_level|label) / (1 − chance_level|label)`
  (0 by convention if the conditional chance is 1; raw r and the
  unnormalized difference are retained as sensitivity quantities, §2).
  Conditioning both search and null on label is required because a bearing
  implies its label: unrestricted retrieval rewards label preference, which
  synthetic validation showed elevates bearing retrieval even with no
  bearing signature present.
- **Leak risk** R_level = ε_level × excess_level (0 at zero exposure; small
  negative values near chance are possible and reported as-is).
- **Gap** Δ = macro-F1(leaky protocol) − macro-F1(grouped reference), §5, with
  training-set size/pool matched or the training set fixed across the two
  sides wherever the dataset structure allows (Vieira et al.'s fixed-training
  control; Zhang & Yang's pool ladder), so Δ is not confounded with reduced
  training diversity.

**H1 (primary).** Bearing-level leak risk R_bearing positively predicts Δ
across the §5 contrasts, at **cluster level**: one point per contrast cluster
(§5.1), where Δ_cluster and R_cluster are **equal-weight means over all
enumerated rotations (§5.1) and the four §6 models** (seeds averaged within
rotation×model first, §7). The pre-specified comparator is
recording-level leak risk R_recording: the grouping-level test is whether
R_bearing tracks Δ in the condition-wise contrasts, where R_recording ≈ 0 by
construction (distinct recordings, same bearing) while R_bearing > 0.

**Decision rule.** H1 is *supported* only if both: (i) a **one-sided exact
permutation test** on cluster-level Spearman ρ(R_bearing, Δ) — all cluster
permutations enumerated, p = proportion with ρ ≥ ρ_observed — gives
**p < 0.05** (α = 0.05, one-sided because the direction is pre-specified
here); and (ii) ρ(R_bearing, Δ) > ρ(R_recording, Δ) as point estimates (the
comparator condition, retained from v2). Otherwise H1 is reported as *not
supported*, whatever the individual gaps are. No cluster-bootstrap CI is used
for H1 (with ~10 clusters a bootstrap CI is not a calibrated test; the exact
permutation test is). No universal Δ magnitude threshold is imposed
(justification in §8). *Sensitivity (reported, no decision rule):* Spearman ρ
recomputed with raw leak risk (exposure × r_level, global chance,
unnormalized) and with unnormalized label-conditional excess, to show whether
H1's verdict depends on the retrievability definition.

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

- **CWRU** (Case Western Reserve University), drive-end, as in v1. Fault
  recordings are 12 kHz; the normal-baseline recordings (97–100) are
  **48 kHz** (documented CWRU normal-baseline rate; confirmed on staged
  files by length and shaft-harmonic spacing, DECISIONS.md 2026-12-29) and
  are resampled ×1/4 (anti-aliased) to 12 kHz at load time — never read at
  12 kHz:
  **primary C1/C2 task is faulty-only 3-class** (inner, ball, outer) —
  normal recordings are excluded from the primary contrasts, following
  Vieira et al. §3.4 (Matania et al.'s exclusion of healthy samples
  eliminates CWRU healthy-class leakage; Vieira et al. likewise exclude
  healthy bearings from their CWRU leakage experiment, §6.3). The
  healthy-included 4-class version is a **sensitivity analysis only**
  (§7, §10 D2). The 10-class type × diameter task
  (0.007/0.014/0.021 in, 6-o'clock outer race, following Zhang & Yang) is
  **secondary only**: computed and reported descriptively, never counted in
  the §5 clusters or H1. **Grouped reference on CWRU is fault-size grouped**
  (each faulty type×diameter is a distinct physical bearing, so holding out
  a fault size holds out bearings — on the faulty-only primary task the
  reference *is* bearing-disjoint). Structure that matters: one recording per (class, load); each faulty
  type×diameter is a distinct physical bearing recorded at 4 loads; the
  healthy class is a single bearing configuration (drive-end + fan-end pair,
  recorded synchronously) across loads.
- **Paderborn (PU)** — second dataset, chosen because it admits true
  bearing-disjoint splits (multiple physical bearings per class, 20
  repetitions per bearing×condition), which CWRU does not. Two primary
  damage-source subsets, each a 3-class task (healthy/inner/outer) with the
  same healthy bearings K001–K006:
  - *Natural* (accelerated lifetime): outer KA04, KA15, KA16, KA22, KA30;
    inner KI04, KI14, KI16, KI17, KI18, KI21 (combined KB23/KB24/KB27
    excluded), as curated by Vieira et al. **Version pinned:** the
    six-healthy-bearing version (K001–K006) with KI17 included — Vieira's
    expanded subset (§4.2.2), *not* the older five-healthy (K001–K005)
    subset used in some benchmarks. Manifest follows this version.
  - *Artificial*: outer KA01, KA03, KA05, KA06, KA07, KA08, KA09; inner
    KI01, KI03, KI05, KI07, KI08 — **verified against Lessmeier et al.
    (2016) Table 4** (PHM Society benchmark paper), 12 bearings total.
    PU data are CC BY-NC 4.0 per the benchmark paper — research use with
    attribution; no redistribution beyond that licence.
  Subset verification against the PU fact sheets is repeated at manifest
  building (Step 3) before any run.
- **HUST bearing (Hanoi University of Science and Technology)** — third
  dataset, added 2026-12-29 so the primary test is not a 7-cluster pilot
  (§5.1). Source: Thuan & Hong, *BMC Research Notes* 2023 (DOI
  10.1186/s13104-023-06400-4) and Mendeley Data DOI
  10.17632/cbv7jyx4p9, **licence CC BY 4.0 as listed on Mendeley** (checked
  2026-12-29). Structure: 5 bearing sizes (6204–6208), 3 loads
  (0/200/400 W), 51.2 kHz, one distinct specimen per fault×size cell,
  10 s signals; ball-fault and inner+ball cells missing for 6204 (per the
  paper's Limitations, and irrelevant to the primary task). Primary task:
  4-class (healthy, inner, outer, ball), **single-fault specimens only**
  (combined-fault specimens excluded), giving 19 specimens
  (5 healthy + 5 inner + 5 outer + 4 ball) × 3 loads. Bearing identity for
  grouping = fault×size specimen (file prefix + size digit, e.g. `I4…`);
  condition = load. UORED-VAFCLS was considered and rejected for the
  primary set: licence also checks out (CC BY 4.0, Mendeley
  10.17632/y2px5tg92h), but its single constant load/speed yields no
  condition-wise contrast, so it would add only one cluster.
- No dataset is redistributed beyond its licence; the repo stores download
  scripts, checksums, and manifests (Step 3). Terms for all three are logged
  in `DECISIONS.md`.

## 5. Contrasts (the independent data points)

Grouped reference per dataset: **bearing-disjoint on PU and HUST**;
**fault-size grouped on CWRU** (healthy-class caveat, §10 D2). "Leaky side"
is the common literature protocol being indicted. Old labels S1–S4 are
retired; in particular **old S3 (leave-one-load-out) is relabelled
condition-wise**: it still shares the physical bearing across train/test
(and, on the target side, the recording), so it is an intermediate leaking
protocol, not clean ground truth (Vieira et al. §6.2–6.3; Zhang & Yang
§4.4.6). The CWRU 10-class window/condition contrasts (v2's C3/C4) are
**removed from the primary set** and reported as secondary only (§4).

| ID | Dataset | Task | Leaky side | Grouped reference |
|---|---|---|---|---|
| C1 | CWRU | 3-class faulty-only | Window-random | Fault-size grouped (= bearing-disjoint) |
| C2 | CWRU | 3-class faulty-only | Condition-wise (cross-load) | Fault-size grouped (= bearing-disjoint) |
| Pn1 | PU natural | 3-class | Window-random | Bearing-disjoint |
| Pn2 | PU natural | 3-class | Condition-wise | Bearing-disjoint |
| Pn3 | PU natural | 3-class | Repetition-wise | Bearing-disjoint |
| Pa1 | PU artificial | 3-class | Window-random | Bearing-disjoint |
| Pa2 | PU artificial | 3-class | Condition-wise | Bearing-disjoint |
| Pa3 | PU artificial | 3-class | Repetition-wise | Bearing-disjoint |
| H1 | HUST | 4-class single-fault | Window-random | Bearing-disjoint |
| H2 | HUST | 4-class single-fault | Condition-wise (cross-load) | Bearing-disjoint |

### 5.1 Counting

The independent unit is the **contrast cluster** (the 10 rows above). Windows,
seeds, models, and rotations are averaged within a cluster and never counted
as independent n. Model-level gaps are 10 clusters × 4 models = 40 values
clustered in 10 clusters; the primary test (§2) uses the **10 cluster-level
points** (equal-weight means over rotations and models), so effective
n = 10 for H1.

**Rotations (enumerated, not sampled).** Within each cluster, splits rotate
over bearing folds (bearings sorted within label, assigned round-robin to
F = min-per-label-count folds, so every bearing is held out exactly once)
crossed with every held condition (condition contrasts: Pn2/Pa2 5 folds ×
4 conditions = 20 rotations; C2 3 fault-size folds × 4 loads = 12; H2 4 × 3
= 12), every held repetition (Pn3/Pa3: 5 × 20 = 100), or every held healthy
load (healthy-included C1 sensitivity only: 3 × 4 = 12; primary faulty-only
C1 rotates fault-size folds only: 3). Window contrasts (C1/Pn1/Pa1/H1) return **window-level
indices**: both arms share the identical training windows, the leaky test
windows are the remaining windows of those same recordings (stratified by
recording, disjoint window ids — asserted in tests), and the clean test
windows are all windows of the held-out bearings. No seed picks held-out
bearings or conditions; the base seed only drives the within-rotation window
split and model randomness. Δ_cluster and R_cluster are equal-weight means
over rotations (§2, §7).

Two stated caveats remain: (i) the six PU clusters share one rig and the same healthy
bearings across damage sources, so they are not fully independent of each
other (a sensitivity analysis collapsing PU natural+artificial by contrast
type is reported alongside); (ii) the healthy-included C1/C2 sensitivity
version shares the single healthy bearing across arms (§10 D2) — the primary
faulty-only contrasts do not. At n = 10 the one-sided
exact Spearman test at α = 0.05 detects only large monotonic associations
(true ρ roughly ≥ 0.6 for adequate power) — a real test, not a pilot, but
not a sensitive one, and a null result must be reported as such. Adding more
models, seeds, windows, or overlap levels does not raise n. Synthetic data
(Step 4) may calibrate the diagnostics but adds no independent real-bearing
evidence and is not counted in n. **Final count is re-frozen after Step 3**
manifest/split construction confirms every row above is constructible; any
row that cannot be constructed is dropped before tagging, with the count
updated here — never after seeing results.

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
  4096). **D3 accepted 2026-12-29:** PU (64 kHz) 10,923 samples and HUST
  (51.2 kHz) 8,738 samples — the same 0.1707 s duration, no resampling of
  PU/HUST signals (CWRU normal files are the exception, §4); sensitivity at
  ×0.5 and ×2 duration. Primary overlap 50% for
  window-random contrasts; the overlap sweep in §3 is secondary. No window
  crosses a recording boundary; the final partial window is dropped and the
  count recorded. No per-window normalization using test-time information;
  per-window z-scoring, if used, is within-window only and stated per run.
- Primary metric macro-F1 (Δ is a difference of macro-F1s). Secondary:
  accuracy, per-class recall, confusion matrices, a healthy-included
  4-class Δ sensitivity for C1/C2 (D2; primary is faulty-only 3-class), and — for PU only, where
  bearing-disjoint folds can leave a class thin — fold-level class counts,
  reported not dropped.
- Seeds: 5 per (contrast × rotation × model) where randomness exists. Averaging
  order is fixed: seed-mean within rotation×model, then **equal-weight mean
  over rotations**, then over models, giving Δ_cluster / R_cluster for H1
  (§2, §5.1). Rotations and seeds are never counted as n. The within-rotation
  window split for window contrasts uses seed = base seed + rotation ordinal
  (deterministic given the base seed, recorded per run).
- Uncertainty for Δ within a cluster: bootstrap over recordings (CWRU) /
  bearings (PU, HUST), 2000 resamples. Inference for H1: one-sided exact
  permutation test on cluster-level Spearman ρ, α = 0.05 (§2) — no bootstrap
  CI for H1. Windows are never resampled.

## 8. Thresholds: what is decided, and why

- **No Δ magnitude threshold.** Step 1 found realised leakage gaps from ≈0
  (Zhang & Yang 4-class, saturated under both protocols) to +44 points
  (Vieira et al. **arXiv:2509.22267v5** PU repetition-wise +44.3, time-domain
  macro-AUROC; v3 reported +45.5 — v5 figures are the pinned ones), with the
  pool-size confound contributing 6–12 points in the few-shot audit. A single
  "Δ ≥ 0.05" rule (v1 H2) would call the saturated task a null result and the
  PU task a foregone conclusion. The primary decision rule therefore tests
  *prediction* (ρ, §2), not gap size.
- **α = 0.05, one-sided exact permutation test, is the operative threshold**
  for H1 (§2), replacing v2's cluster-bootstrap CI rule: at n = 10 clusters a
  bootstrap CI for ρ is not calibrated, whereas the exact permutation
  distribution over cluster labels is exact under exchangeability. One-sided
  because the direction (more leak risk → larger gap) is fixed here, before
  data. The comparator condition ρ_bearing > ρ_recording (point estimates)
  is retained alongside the p-value: it encodes the grouping-level question
  directly, and condition-wise contrasts C2/Pn2/Pa2/H2 exist to discriminate
  the two levels.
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
  before touching CWRU/PU/HUST; synthetic results are reported separately and
  never pooled into the §5 clusters.
- **Manifest/split gate (before freezing):** download scripts, manifests,
  windowing, and splitters are built and constructibility-tested for every
  §5 row (with the §5 leakage tests written first) before the protocol is
  frozen and tagged; the §5.1 count is corrected to whatever survives, then
  locked. No §5 experiment runs before that tag.
- Analyses beyond §§2–3 are labelled exploratory.
- Changes after tagging go in the amendment table (§11) with date, reason,
  and whether results had been seen.

## 10. Open decisions — every remaining blocker to `prereg-v1`, with recommendations

Blocking = must be resolved and text frozen before tagging. Non-blocking
items are listed for completeness with their own gate.

- **D1 (BLOCKING until D7 confirms — final count/power) — recommendation
  ACCEPTED 2026-12-29.** Freeze at 10 clusters (§5.1) if D7 staging confirms
  every manifest row (CWRU/HUST staged; PU pending source recovery, §10 D7);
  report the exact test plus the PU-collapsed sensitivity (§5.1); no further
  datasets. A null result is reported as bounding what 10 clusters can show.
- **D2 (ACCEPTED as amended 2026-12-29 — CWRU normal class).** Primary
  C1/C2 are **faulty-only 3-class** (normal excluded), following Vieira et
  al. §3.4 (Matania et al.'s healthy exclusion on CWRU) and Vieira et al.'s
  own CWRU leakage experiment excluding healthy bearings (§6.3) — changed
  before any real-data results (no real retrievability/classifier run; CWRU
  files only staged/loaded). The healthy-included 4-class version (healthy
  load held out on both arms, `clean_bearing_disjoint = False`) is retained
  as a sensitivity analysis only (§7). No DE/FE healthy switch post hoc.
- **D3 (ACCEPTED 2026-12-29 — PU/HUST windowing frozen in §7).** PU 10,923
  samples @64 kHz, HUST 8,738 @51.2 kHz (matched 0.1707 s), no resampling;
  sensitivity ×0.5/×2 duration. Closed unless D7 staging contradicts the
  documented sampling rates.
- **D4 (CLOSED 2026-12-31 — author's full read / sign-off complete).**
  Author confirmed against pinned artifacts: Zhang & Yang probe 78.0%,
  adjacency 0.160/0.041 (PMC mirror) and 3.9× ratio, 4-class saturation,
  10-class 8.7–12.2 + ranking inversion, pool 6.2–12.1, P3 target-side
  recording sharing; Vieira taxonomy (**§3.1.1**), Matania healthy exclusion
  (**§3.4** — distinct from Vieira's own §6.3 exclusion practice), PU
  +32.6/+44.3 (v5 §6.2/Table 12), CWRU bearing-wise **63.22%** time-domain
  (§5.3/Table 10; §6.3 leakage-experiment twin value 63.17% under its
  different training setup) → ~100% condition-wise, UORED segmentation
  +9.8–12.6 (§6.1), PU codes K001–K006 + KI17 confirmed in substance
  (§4.2.2 expansion; individual Table 3 codes not line-by-line re-verified
  by author). One numerical correction applied (63.17→63.22 for the §5.3
  bearing-wise value). D4 closed on the author's second-pass sign-off;
  remaining tag gate is D7 (then D1 re-freeze).
- **D5 (REMOVED — outside reader).** The former requirement that an outside
  reader (ideally a professor) review the draft before tagging was removed
  as a tagging condition on 2026-12-29 (author instruction; logged in
  `DECISIONS.md`). *Recommendation:* still seek professor/outside review
  when possible — it remains the natural start of a research relationship
  for grad-school applications — but feedback is no longer a gate to
  `prereg-v1`. If review happens after tagging, responses go through the
  amendment table (§11), with results-seen status stated.
- **D6 (non-blocking for tag; blocks first release — names/licence).**
  Re-check PyPI/GitHub availability of `evalcontract` before first release.
  *Recommendation:* recheck on tag day; rename before release if taken.
  (Apache-2.0 `LICENSE`, Copyright 2026 Jayaditya, added 2026-12-29.)
- **D7 (BLOCKING — PU/CWRU file staging & checksums).** Manifests are
  inventory-level for PU/CWRU (sha256 blank); PU datacenter restructured
  (~20.8 GB full release vs ~14 GB free disk locally) and the legacy CWRU
  host fails certificate verification in this environment. *Recommendation:*
  stage only the needed bearings (PU: the 29 manifest bearings via
  per-bearing downloads/external storage; CWRU: the 40 manifest files via
  `--base-url` or manual placement), fill/verify sha256 against the
  manifests, spot-check every file loads (e.g. KA08 loadmat quirk noted in
  dataset docs; CWRU normal-file sampling rate from actual array lengths),
  then re-freeze D1's count. No real-data run before this completes.
  *Status 2026-12-29:* CWRU staged and hash-verified (40/40, normals
  48 kHz confirmed by length + shaft-harmonic spacing, resampled ×1/4 in
  the processed cache); HUST staged/verified earlier; PU blocked — KAt
  groups server returns HTTP 503 for every bearing (retried; script
  `scripts/stage_pu.py` ready per-bearing). D1 count stays 10 provisional
  until PU staging confirms or replaces rows (`docs/staging_report.md`).
- **D8 (ACCEPTED 2026-12-29 — definition sensitivity frozen in §2).** Primary
  retrievability is the §2 label-restricted normalized excess (synthetic
  v3); raw-R and unnormalized-excess Spearman sensitivities are reported
  alongside with no decision rule, as drafted in §2. Closed.

## 11. Deviations and amendments

| Date | Change | Results seen? |
|------|--------|---------------|
| 2026-12-29 | v2 rewrite (this draft): question narrowed to predicting Δ from ε×r; one primary hypothesis; probe/adjacency demoted to secondary; old S3 relabelled condition-wise (shares bearings); PU added as second dataset; 7 contrasts enumerated and counted before any test is chosen. Pre-tagging draft change, not an amendment. | No experiments run |
| 2026-12-29 | v2.1 fixes: CWRU 10-class (old C3/C4) removed from primary, secondary only; CWRU reference set to fault-size grouped; PU artificial contrasts added (Pa1–Pa3, codes verified vs Lessmeier et al. 2016 Table 4); HUST added as third dataset (CC BY 4.0, H1–H2); cluster-bootstrap rule replaced by one-sided exact permutation test on cluster-level Spearman ρ at α = 0.05 with comparator inequality retained; counts updated to 10 clusters / 40 model gaps, to be re-frozen after manifest/split constructibility gate. Pre-tagging draft change, not an amendment. | No experiments run |
| 2026-12-29 | Step-3 gate (no design change except §12): manifests/splitters built, leakage tests first; all 10 contrasts constructible with matched training sets at manifest level (`docs/constructibility.md`); HUST files downloaded and publisher-SHA-256-verified (healthy = 5 specimens/15 recordings from actual files); HUST size confound added to §12. PU/CWRU file-level staging pending (size/site constraints, see DECISIONS.md). Pre-tagging draft change, not an amendment. | No classifier trained |
| 2026-12-29 | CWRU primary task changed to faulty-only 3-class for C1/C2 (healthy-included 4-class demoted to sensitivity analysis), following Vieira et al. §3.4 (Matania et al. healthy exclusion) and their §6.3 CWRU experiment; fault-size reference is now bearing-disjoint on the primary task. Changed before any real-data results (no real retrievability/classifier run to date). Pre-tagging draft change, not an amendment. | No real-data results seen |
| 2026-12-30 | Limitation added (§12): Zhang & Yang's matched-pool decomposition bounds row-overlap at ~1.8 points in their few-shot setup, so matched-design gaps here may be small on some contrasts. Text-only pre-tagging change. | No real-data results seen |
| 2026-12-31 | Author D4 sign-off (partial, D4 remains open): overlap wording corrected in §12 — "at most ~1.8" replaced by observed ~1.5–1.8 points, estimate not an upper bound, mixed-sign/nonsignificant (author correction). Text-only pre-tagging change. | No real-data results seen |
| 2026-12-31 | Author D4 second pass complete — D4 CLOSED: Vieira five items confirmed (Matania §3.4 attribution corrected; CWRU bearing-wise value corrected 63.17%→63.22% §5.3/Table 10, §6.3 twin 63.17% noted). Remaining tag gate: D7 PU staging (then D1 re-freeze). Text-only pre-tagging change. | No real-data results seen |
| 2026-12-30 | Author cross-check pins (D4 progress): Vieira pinned to arXiv v5 for PU figures (+32.6/+44.3); Zhang exact 0.160/0.041 and ≤1.5/≤1.8 bounds version-pinned to published HTML §§4.2/4.4.4 (robust claims: 3.9× ratio, within-noise overlap); PU natural manifest pinned to six-healthy + KI17 version (§4). Text-only pre-tagging change. | No real-data results seen |
| 2026-12-29 | Rotation enumeration: splits now enumerate all bearing-fold rotations (every bearing held out exactly once) crossed with every held condition/repetition/healthy load instead of seed-0/last-condition only (C1/C2: 12, Pn1/Pa1: 5, Pn2/Pa2: 20, Pn3/Pa3: 100, H1: 4, H2: 12); window contrasts return window-level indices with identical training windows on both arms and recording-stratified leaky test windows disjoint from training. Δ_cluster/R_cluster are equal-weight means over rotations (§§2, 5.1, 7). Cluster count unchanged (10). Pre-tagging draft change, not an amendment. | No classifier trained |
| 2026-12-29 | v3 draft: retrievability redefined as label-restricted normalized excess with R = exposure × excess at both levels (§2, from synthetic v3; raw-R sensitivity pre-specified); shared diagnostics module (`evalcontract.diagnostics`, synthetic re-exports it); outside-reader requirement removed as a tagging condition (§10 D5, author instruction logged in DECISIONS.md); §10 rewritten as the full blocker list with recommendations (D1–D4, D7, D8 blocking; D6 release-only). Pre-tagging draft change, not an amendment. | No real-data training |
| 2026-12-29 | D1/D2/D3/D8 recommendations ACCEPTED (§§5–7, 10): count frozen at 10 subject to D7; CWRU normal retained as coded + faulty-only sensitivity; PU 10,923 / HUST 8,738 samples frozen; §2 sensitivity clause adopted. Staging: CWRU 40/40 staged+hash-verified (normal baseline 48 kHz established by documented rate + file lengths 243,938–485,643 and shaft-harmonic spacing; resampled ×1/4 to 12 kHz in processed cache); PU blocked by source HTTP 503 (per-bearing script ready, nothing staged). No tag. Pre-tagging draft change, not an amendment. | No retrievability/clf on real data |
|      |        |               |

## 12. Known limitations (to state in the writeup)

- CWRU: one recording per (class, load), so recording, load, and bearing are
  entangled even on the faulty-only primary task (fault-size reference is
  bearing-disjoint across sizes, but each bearing is seen at all 4 loads);
  grouped-reference performance there is a compound of recording- and
  condition-shift, and the healthy-included sensitivity version additionally
  shares the single healthy bearing. PU and HUST are where the bearing level
  is cleanly identified — which is why the grouping-level comparator weights
  the condition-wise contrasts (C2/Pn2/Pa2/H2) heavily.
- Cluster-level n = 10 (§5.1), with the six PU clusters sharing a rig and
  healthy bearings: the exact test can only detect large monotonic
  associations. A null result does not show R is uninformative in general;
  it bounds what 10 clusters can show.
- Retrivability is representation- and model-specific (§6); R computed for
  the stump's 2 features and for the handcrafted space are different
  quantities, pooled only at cluster level with the clustering stated.
- **Synthetic-validation caveat (Step 4, `docs/synthetic_results{,_v2,_v3}.md`):**
  v1–v3 pass/fail flips traced to definition and seed, not tuning: global
  chance failed C0 through label preference (a bearing implies its label);
  label-conditional excess (v2) fixed the chance definition but not the
  search; v3's label-restricted search + normalized excess passed C0–C3 on
  frozen thresholds (C0 on 20-seed means), while classifier family strongly
  modulated recording-signature gaps (v2 exploratory: RF/SVM ≫ LR ≫ stump).
  The §2 definition therefore adopts the v3 retrievability, with raw-R and
  unnormalized sensitivities pre-specified (§2) because retrieval-to-gap
  translation is definition- and classifier-sensitive by evidence, not
  assumption.
- Matching pool/training-set size across protocols (§2) is only partially
  achievable on CWRU's grouped reference; residual diversity differences are
  reported per contrast rather than assumed away.
- **Matched designs may yield small gaps:** Zhang & Yang's three-factor
  decomposition (their §4.4.4) found that at a matched training pool, row
  overlap proper was **observed at ~1.5–1.8 points** (A2–P2 accuracy contrast
  0.9–1.5 points in absolute value, not consistently signed under class
  weighting; macro-recall cells +1.8/+0.8/+1.2/−0.5; read with seed-level
  spread) — **an estimate, not an upper bound**, and nonsignificance with
  five pairs does not establish equivalence. The meta-training pool carried
  6.2–12.1 points. (Wording corrected per author D4 sign-off, 2026-12-31;
  earlier draft overstated this as "at most ~1.8".) Our matched/fixed-training
  contrasts deliberately remove that pool advantage, so realised Δ may be
  small on some contrasts even where a leakage channel demonstrably exists —
  a small Δ there does not show the channel is absent, and H1's test (§2)
  must be read with §8's headroom reporting, not Δ magnitude alone.
- Three datasets, one rig each in effect (six of ten clusters from the single
  PU rig): magnitudes do not transport to other testbeds without
  re-validation. Prediction is not causation: R tracking Δ does not prove
  retrieval is the mechanism (cf. Zhang & Yang's pool-size finding,
  controlled here by matching but not eliminated).
- **HUST size confound:** a HUST specimen is a fault×size cell (6204–6208),
  so bearing identity is perfectly confounded with bearing size, and size
  determines geometry and fault frequencies — a bearing-disjoint fold holds
  out a size×fault cell, so Δ_H may partly measure size generalization, not
  leakage alone. Classes are also size-unbalanced (no ball specimen at
  6204; healthy = 5 specimens, one per size, verified from the downloaded
  files 2026-12-29), and ball's clean side rests on a single held-out
  specimen in the seed-0 split. Size-stratified sensitivity reporting is
  required at analysis time; no size-matched claim is made.
