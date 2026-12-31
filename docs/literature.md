# Literature gap check (Step 1) — DRAFT, verify before citing

_Status: assistant-read, 2026-12-28; author D4 sign-off complete, 2026-12-31
(Zhang & Yang confirmed incl. PMC exact values and corrected overlap wording;
Vieira second pass confirmed five items with CWRU correction 63.17%→63.22%
§5.3 — see DECISIONS.md). D4 CLOSED subject to D7 staging gate for tagging.
Works marked "second-hand" below were assessed only through the primary
papers' related-work sections, abstracts, or search snippets — not read in
full._

Question being checked: **has anyone already tried to *predict* evaluation
inflation** (the leaky-split minus grouped-split performance gap) **from
pre-training diagnostics**, rather than only measuring the gap after running
both protocols? If yes, our question must be adjusted before building anything.

## Pinned artifacts for the D4 sign-off (recorded 2026-12-31)

Sign off against these exact artifacts, not an unpinned copy:

| Artifact | Pin |
|---|---|
| Zhang & Yang, published HTML | https://journals.plos.org/plosone/article?id=10.1371/journal.pone.0360519 — retrieved 2026-12-28 (Step 1). Mirror: https://pmc.ncbi.nlm.nih.gov/articles/PMC13885534/ |
| Vieira et al., arXiv v5 | arXiv:2509.22267v5 (2026-07-06), https://arxiv.org/html/2509.22267v5 — retrieved 2026-12-28. Journal DOI 10.1016/j.ymssp.2026.114640 is a different artifact; v5 numbers are the pinned ones |
| PU manifest | `data/manifest_pu.csv` SHA-256 `1fef1d77538fdc55d7edf6f13d6c0c66efe7bd5f5b1f315186fbb916a0447adc` (as of commit `48ab62f`, 2,320 rows; six-healthy K001–K006 + KI17 version) |
| PU artificial codes source | Lessmeier et al. (2016) Table 4, PHM Society benchmark paper (PDF retrieved 2026-12-29) |

## 1. The two primary papers

| | Vieira et al., bearing-wise paper | Zhang & Yang, few-shot audit |
|---|---|---|
| Citation | Vieira, Bauler, Rosa & Silva, "Towards a more realistic evaluation of machine learning models for bearing fault diagnosis," arXiv:2509.22267v5 (2026-07-06); journal version DOI 10.1016/j.ymssp.2026.114640 | Zhang & Yang, "Few-shot bearing fault diagnosis is easier than it looks: A leakage audit of window-level evaluation protocols," *PLoS ONE* 21(12):e0360519 (2026-12-18), DOI 10.1371/journal.pone.0360519 |
| Core claim | Segment-wise and condition-wise splits leak bearing identity; only bearing-wise splits (disjoint physical bearings) estimate generalization to unseen components | Window-level few-shot splits leak recording identity; on CWRU ≥5-shot honest evaluation is structurally impossible (≤ R−1 = 3 independent recordings/class) |
| What was tested | 4 datasets (CWRU, Paderborn PU, UORED-VAFCLS, HUST). Multi-label (per-fault-type binary) formulation, macro-AUROC. Shallow (RF, SVM on handcrafted envelope features) vs deep (WDCNN etc., time/frequency/envelope inputs). Three controlled leakage experiments with the **training set/model fixed, only the test set changed**: segmentation-level, bearing-level (condition-wise), bearing-level (repetition-wise). Plus: training-bearing-diversity sweeps at fixed sample count; synthetic toy example with known Bayes accuracy (90.30%) | CWRU only, 12 kHz drive-end, 4-class (fault type) and 10-class (type × diameter) tasks, non-overlapping 1024-sample windows. 5 method families on a shared backbone (CNN fine-tune, Siamese, ProtoNet, RelationNet, fixed physics-feature nearest-centroid) + a physics-anchored ProtoNet variant. Protocols: P1 window-level (leaky), P2 recording-grouped (strict), P3 cross-load. Three-factor decomposition (pool size / support diversity / row overlap) + isolated pool-ladder control |
| Key numbers | CWRU (no healthy class in leakage exp.): bearing-wise 63.22% macro-AUROC time-domain (§5.3) → condition-wise bearing leakage ≈99.8–100% (§6.3), segmentation ≈100%. PU: no leakage 54–77% → condition-wise 86–92% (+32.6 pts time-domain), repetition-wise ≈99–100% (+44.3). UORED: +3.0–6.4 pts (bearing-level), +9.8–12.6 pts (segmentation). Toy: leaky test beats the theoretical ceiling; high-capacity logistic regression wins leaky, loses clean | Adjacent-window \|r\| = 0.160 vs 0.041 cross-recording (3.9×); recording-ID probe 78.0% vs 6.25% chance. 4-class: P1 = 100% and P2 = 94–100% (**no gap**). 10-class: episodic meta-learners lose 8.7–12.2 pts under P2 and the ranking vs CNN-FT **inverts**; CNN-FT and physics baseline *gain* 1.2–5.9 pts under P2. Decomposition: pool size carries 6.2–12.1 pts; row overlap observed ~1.5–1.8 pts at matched pool (estimate, not an upper bound; mixed-sign/nonsignificant); enlarging the record-isolated pool alone recovers 66–98% of the gap |
| Diagnostics used | None predictive. Post-hoc feature-activation analysis showing same-bearing signals cluster on high-weight features | Two diagnostics reported once, on the 4-class task only: adjacent-window correlation and a linear recording-ID probe (78%). Recommended as a checklist item (C3), **not fitted to, or correlated with, the realised gap** |
| What it left open | CPU/shallow-model regime untested (GPU deep nets, fixed hyperparameters in leakage exps.); no pre-training diagnostic; healthy class in CWRU leakage exp. excluded; PU restricted to naturally damaged bearings; no overlap sweep; no model of *how much* inflation to expect for a new dataset/model | Few-shot only (N ≤ 3 strict); CWRU only, one recording per (class, load) so recording = load (not separable); P3 cross-load still shares the target recording between support and query; overlap deliberately 0% (no sweep); probe measured on the saturated task where the gap is ~0; decomposition is episodic-meta-learning-specific (pool effect) |
| Implication for old S1–S4 | **S3 (leave-one-load-out) and S2 as drafted are condition-wise splits here: same physical bearing on both sides → bearing-level leakage, not clean generalization.** Fault-size splits are bearing-wise for faulty bearings on CWRU (each size = a different bearing) but leak via the single healthy bearing/configuration | **P3/cross-load is window-level on the target side by construction** ("window-level evaluation wearing a domain shift"): support and query at the target load come from the same recording. Recording-grouped 4-class CWRU is saturated under both protocols — a null-gap task |

_Version pins (author cross-check, 2026-12-31; D4 sign-off same date):_ (1) Zhang
& Yang exact adjacency values 0.160/0.041 **confirmed** in the PMC mirror
(3.9× ratio); overlap wording corrected — observed ~1.5–1.8 points
(A2–P2 accuracy 0.9–1.5 absolute, macro-recall cells +1.8/+0.8/+1.2/−0.5),
**estimate, not an upper bound**, mixed-sign/nonsignificant. Robust citable
summaries: 3.9× ratio; within-noise/mixed-sign overlap. (2) Vieira PU figures
are v5-pinned (+32.6/+44.3; v3 reported +30.6/+45.5). Author second pass
(2026-12-31) confirmed: Matania exclusion **§3.4**, PU magnitudes §6.2,
UORED §6.1, PU codes in substance §4.2.2; CWRU bearing-wise time-domain value
corrected to **63.22%** (§5.3/Table 10; the §6.3 leakage experiment reports
63.17% under its different training setup — both v5, different experiments).
(3) PU natural subset follows the six-healthy (K001–K006) + KI17-included
version (Vieira §4.2.2 expanded subset), not the older five-healthy subset —
author verification of the codes pending in the same second pass.

## 2. Citation chase: has anyone *predicted* inflation?

| Work | Relationship | Predict inflation pre-training? |
|---|---|---|
| Kapoor & Narayanan (2024), leakage taxonomy across 294 papers | Cited by both primaries | **No.** Taxonomy + detection guidance only |
| Rosenblatt et al. (2024), connectome leakage | Cited by PLOS audit | **No.** Measured post hoc (feature/subject leakage vs gold standard, 400+ pipelines); smaller samples inflate more, but no predictive formula |
| Wheat et al. (2024), "Impact of Data Leakage in Vibration Signals…" (IEEE Access; cited as ref [48] by Vieira, ref [20] by PLOS) | Prior bearing measurement (run-to-run / day-to-day / part-to-part on KAt + CMTH) | **No** (second-hand via primaries). Measured drop when moving to part-to-part; noted same-bearing signal correlation, no fitted predictor. Vieira flags its confounding: training diversity changes with the split |
| Hendriks et al. — fault-size splitting for CWRU | Cited by Vieira §3.4 | **No** (second-hand). Proposed split, measured domain-shift performance; healthy signals leak across loads |
| Abburi et al. — bearing-wise split on CWRU, traditional ML | Cited by Vieira §3.4 | **No** (second-hand). Measured worse scores under bearing-wise split; healthy class still split by load |
| Matania et al. — fault-size-guided splitting, CWRU + PU | Cited by Vieira §3.4 | **No** (second-hand). Proposed/measured split; excludes healthy class |
| Rosa et al. (2024) part-to-part on KAt/CMTH | Cited by Vieira §1, §3.4 | **No** (second-hand). Demonstrated same-bearing correlation + accuracy drop condition→bearing-wise; confounded by training-set composition (Vieira §3.4) |
| Knap et al. — leakage-safe reproducible benchmarking tooling (PU + CWRU) | Cited by PLOS audit | **No** (second-hand). Benchmark/tooling, not a gap predictor |
| Zhang & Shen — concurrent raw-index audit, few-shot CWRU + HUSTbearing | Cited by PLOS audit as closest concurrent work | **No** (second-hand via PLOS). Varies noise/normalization/feature choices *within* window-level evaluation; documents episode-internal overlap |
| Nguyen & Nguyen (2026), cross-domain leakage-free recipe (SSRN 7528629) | Found in search; cites Hendriks + Vieira | **No.** Measures protocol inflation on PU (16–22 pts; up to 74 pts shared-vs-disjoint bearing for one operating point) and builds a recovery recipe; explicitly notes bearing-disjoint is impossible on CWRU/JNU/SEU (single bearing/class) |
| **Single-cell leakcheck paper (bioRxiv 2026.09.09.750484) + `leakcheck` tool** | Not cited by either primary (different field); found by targeted search | **YES — the general method already exists.** Pre-training diagnostics: exposure ε (fraction of test units with a same-group relative in train; closed form from group sizes) × retrievability r (fraction of exposed units whose nearest neighbour in feature space is a true relative). R = ε·r ranks realised random-vs-grouped loss gaps across 3 lineage systems × 6 architectures (incl. 32× range, 0.102 vs 0.0032 nats); tool extrapolates ΔL/L_honest ≈ C·R, honest only to ~4.4× spread, calibrated on 3 systems, **not prospectively validated, not bearings**. Crucially, there the group *owns* the label (clone/donor relatives carry a bit-identical label), which bearings only partly share |
| Biosignal subject-identity risk index (Zenodo, 2026-09-26, search snippet only) | Lead only — **not read, do not cite** | Snippet claims subject leakage is predictable pre-training from exposure + identifiability + label-helpfulness. Verify in full before any use |
| LeakAudit (EDA benchmarks, arXiv:2612.23670) | Found in search, different domain | Exposure-based prediction for a *memorizer* model specifically; domain-specific, not a general gap predictor |

## 3. Verdict: does our question survive?

**The original preregistration RQ1–RQ3 / H1–H3 do not survive as novel questions.**
Both primaries (plus Wheat, Hendriks, Abburi, Matania, Rosa before them) already
measured: performance collapses/inflates across split strictness (RQ1), the
inflation is model-family dependent and can invert rankings (RQ2), random-window
scores saturate (old H1). Re-running that measurement on CWRU 4-class with
CPU baselines would be a replication, not a contribution.

**Old H4 in its simple form is already undermined.** The PLOS audit is a
counterexample to "high probe ⇒ large gap": recording identity is linearly
readable at 78% on the 4-class task, yet the P1→P2 gap is ≈0 there (saturated,
headroom ≈ 0), and on the 10-class task most of the gap is a *pool-size*
effect, not row overlap. A probe alone does not predict the gap; Vieira's
fixed-training-set control likewise shows the naive leaky-vs-clean contrast
confounds leakage with reduced training diversity. Any surviving hypothesis
must condition on headroom/saturation and on pool/training-set composition,
and must separate the grouping hierarchy (window ⊂ recording ⊂ bearing,
crossed with condition/load).

**A narrower question survives — tightened 2026-12-29 for the Step-2 rewrite:**

> **Primary hypothesis (only one):** across the pre-specified contrasts in
> §3.1, bearing-level leak risk R_bearing = ε_bearing × r_bearing — computed
> pre-training, with ε from the split/group sizes and r from nearest-neighbour
> retrieval in the model's feature space — positively predicts the realised
> leaky-minus-grouped gap Δ (macro-F1, training set/pool matched or fixed).
> The recording-level analogue R_recording is the pre-specified comparator:
> the test of which grouping level matters is whether R_bearing tracks Δ where
> R_recording does not (condition-wise splits being the discriminating cases).
> The bearing/recording-ID probe and adjacency correlation are **secondary**
> diagnostics, reported but carrying no hypothesis.

This is open because: (1) no bearing paper has fitted or prospectively tested
such a predictor — the ε·r result exists only in single-cell where the group
owns the label, calibrated on 3 systems; (2) the bearing hierarchy
(recording ⊂ bearing, condition crossed) means the grouping level is itself
an empirical question — exposure computed by *recording* misses condition-wise
leakage across distinct recordings of one bearing, whereas exposure computed
by *bearing* catches it; comparing the two levels is part of the primary test,
not a correction assumed in advance; (3) the few-shot audit shows the dominant
mechanism can be pool size, which ε·r does not see, so every contrast must
match pool/training-set composition or the test confounds leakage with data
budget. The contribution would be a *transfer test + necessary corrections*
of the leakcheck-style predictor in a domain where its assumptions fail in
identifiable ways — validated first on synthetic data with known leakage
(Step 4), on CWRU, and on a second dataset with true bearing-disjoint splits
(e.g. PU).

### 3.1 Count the independent data points before choosing a test

> **Superseded in part (2026-12-29, preregistration v2.1):** the 7-cluster
> enumeration below was replaced by 10 primary clusters (CWRU 10-class moved
> to secondary; PU artificial contrasts and HUST added; exact permutation
> test at α = 0.05). See `PREREGISTRATION.md` §5–5.1 (current) and
> `DECISIONS.md` 2026-12-29 v2.1 entry. The counting argument is unchanged.

The unit that counts is the **contrast cluster** (dataset × task × leaky-vs-
grouped contrast), with windows, seeds, and models averaged or clustered
within it — they do not add independent n. Provisional enumeration, to be
frozen in the Step-2 protocol before any correlation test is chosen
(reference = strictest feasible grouped protocol per dataset: bearing-disjoint
on PU; fault-size/recording-grouped with the healthy-class caveat on CWRU):

| ID | Dataset | Task | Leaky side of contrast | Grouped reference |
|---|---|---|---|---|
| C1 | CWRU | 4-class fault type | Window-random (S1) | Recording/fault-size grouped |
| C2 | CWRU | 4-class fault type | Condition-wise / cross-load (S3) | Fault-size grouped |
| C3 | CWRU | 10-class type×diameter | Window-random (S1) | Recording/fault-size grouped |
| C4 | CWRU | 10-class type×diameter | Condition-wise / cross-load (S3) | Fault-size grouped |
| P1 | PU | 3-class (healthy/inner/outer, natural damages) | Window-random | Bearing-disjoint |
| P2 | PU | 3-class | Condition-wise (same bearing, held-out condition) | Bearing-disjoint |
| P3 | PU | 3-class | Repetition-wise (same bearing+condition) | Bearing-disjoint |

That is **7 contrast clusters** on CWRU + PU. With the four non-trivial
models from the draft preregistration (decision stump, logistic regression,
Random Forest, SVM) there are 7 × 4 = 28 model-level gaps, but they are
clustered in 7 clusters, so the effective n for the primary correlation is
≤ 7 at cluster level — only a very large monotonic association is detectable,
and a cluster-level Spearman test will be weak by construction. Adding
windows, seeds, overlap levels, or models-within-cluster does not fix this.
Options to decide *in Step 2, before tagging* (not decided here): accept an
estimation/pilot framing with exact/permutation inference at cluster level;
add a third dataset with true bearing-disjoint splits (e.g. UORED-VAFCLS or
HUST, per Vieira); and/or use the synthetic-data stage to calibrate the
predictor (many independent synthetic gaps, but they are not independent
*real-bearing* evidence). The correlation test and any threshold must be
chosen after this enumeration is frozen and reviewed — not retrofitted to
whatever gaps happen to come out large.

## 4. Locked implications for Step 2 (not yet done)

- Relabel old S3: leave-one-load-out still shares the physical bearing (and, on
  the target side, the recording) → it is a condition-wise/bearing-level
  leakage protocol, useful as an *intermediate* level, not as clean ground truth.
- Old S4 (leave-one-diameter-out) is bearing-wise for faulty classes on CWRU
  but leaks through the healthy configuration; state this explicitly and
  resolve the normal-class handling before tagging.
- Every gap contrast must fix the training set or match pool size/diversity
  (Vieira fixed-train control; PLOS pool ladder), otherwise "inflation"
  conflates leakage with less training data.
- Thresholds cannot be universal constants: observed contrasts range from
  ≈0 (saturated 4-class) to +44 pts (PU repetition-wise). Justify any
  threshold per contrast, or reword as a CI-excludes-zero rule — for the
  outside reader / professor to check. With only 7 provisional contrast
  clusters (§3.1), also decide before tagging whether the primary test is
  confirmatory at all, or explicitly a pilot estimate.
- Repo hygiene fixed 2026-12-29: Apache-2.0 `LICENSE` (Copyright 2026
  Jayaditya) added; scaffold `leakage-study-foundation.zip` removed from HEAD
  (retained in git history).
- Resume wording stays as instructed: in-progress preregistration draft +
  package scaffold + CI only.
