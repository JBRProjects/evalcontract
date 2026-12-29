# Decision log

One entry per design decision: date, decision, alternatives considered, reason.

## 2026-11-01: Scope narrowed to a single study
- Decision: one study (bearing-fault evaluation leakage) plus a small evaluation-contract library, instead of a six-domain framework.
- Alternatives: six-domain ATLAS framework; foundation-model transfer study first.
- Reason: finishable by one person part-time, and the framework should be extracted from a real study rather than designed up front.

## 2026-11-01: Python only, CPU only for the foundation
- Decision: no C++ and no GPU work until baseline results exist.
- Reason: no measured bottleneck; avoid build complexity.

## 2026-12-29: Step 1 gap check — question narrowed to predicting inflation
- Decision: one primary hypothesis — bearing-level exposure × retrievability (R_bearing) predicts the leaky-minus-grouped gap across pre-specified contrasts, with recording-level R as comparator; ID probe and adjacency correlation demoted to secondary diagnostics. Exposure computed by bearing catches condition-wise leakage that recording-level exposure misses, so compare both levels as the grouping-level test. Counted independent data points first: 7 contrast clusters (CWRU 4-class/10-class × window/condition; PU × window/condition/repetition), so effective n ≤ 7 regardless of windows/seeds/models. Full record: `docs/literature.md` §3–3.1. PREREGISTRATION rewritten as v2 draft (untagged).
- Alternatives: retain v1 RQ1–RQ3/H1–H4 (already answered by Vieira et al. and Zhang & Yang); treat probe as primary (counterexample: probe 78% with Δ ≈ 0 on saturated 4-class).
- Reason: no bearing paper has prospectively tested an ε·r-style predictor; the single-cell leakcheck result is the prior method, untested where its label-ownership assumption fails.
- Also 2026-12-29: Apache-2.0 LICENSE added (Copyright 2026 Jayaditya); scaffold zip removed from HEAD. Author read both primaries as required, probably not in full — full read still required before tagging (preregistration §10 D4).

## 2026-12-29: Step 2 fixes (v2.1) — third dataset, artificial PU, exact test
- Decision: (1) CWRU 10-class removed from primary contrasts (secondary only); CWRU grouped reference set to fault-size grouped. (2) PU artificial-damage contrasts added (window/condition/repetition) with codes verified against Lessmeier et al. (2016) Table 4 in the original PHM paper: outer KA01, KA03, KA05, KA06, KA07, KA08, KA09; inner KI01, KI03, KI05, KI07, KI08 (12 total; PU licence CC BY-NC 4.0 per that paper). (3) HUST (Hanoi) added as third dataset: structure verified in Thuan & Hong, BMC Res Notes 2023 (5 sizes × fault types, 3 loads, 51.2 kHz; single-fault specimens only for the primary 4-class task, combined excluded, B6204 missing per paper); licence CC BY 4.0 as listed on its Mendeley record (DOI 10.17632/cbv7jyx4p9, checked 2026-12-29). (4) Primary inference replaced: one-sided exact permutation test on cluster-level Spearman rho, alpha = 0.05, comparator inequality rho_bearing > rho_recording retained; cluster-bootstrap CI dropped. (5) Counts updated: 10 contrast clusters (CWRU 2 + PU-natural 3 + PU-artificial 3 + HUST 2), 40 model-level gaps, effective n = 10 for H1 (PU clusters share rig/healthy bearings — caveat in preregistration §5.1). Final count re-frozen after manifests/splits are built and every contrast constructibility-tested, before tagging.
- Alternatives: UORED-VAFCLS as third dataset — licence also CC BY 4.0 (Mendeley 10.17632/y2px5tg92h, verified 2026-12-29) but single constant load/speed, so no condition-wise contrast; rejected for primary (would add one cluster). Keeping 10-class primary (saturated-task null already known; costs clusters). Cluster bootstrap (uncalibrated at this n).
- Reason: more independent contrasts (datasets × damage sources × contrast types) is the only thing that raises effective n; more models/seeds/windows do not. HUST gives a discriminating condition-wise contrast plus a window contrast from a third rig.

## 2026-12-29: Step 3 gate — download scripts, manifests, splitters (no training)
- Decision: leakage tests written first (`tests/test_splits.py`, 11 tests, red before implementation), then `src/evalcontract/splits.py` (`make_contrast_split` for C1/C2/Pn1-Pn3/Pa1-Pa3/H1/H2 with matched training sets by construction, `window_random_split`, `assert_no_group_overlap`). Download scripts: `scripts/download_hust.py` (Mendeley API + publisher SHA-256 verify), `scripts/download_cwru.py` (manifest-driven, `--base-url`, checksum file), `scripts/download_pu.py` (stages manually placed KAt files, verifies/generates checksums; no fabricated URL). Manifests committed: CWRU 40 rows (documented file-number mapping), PU 2320 rows (verified filename scheme; sha256 blank pending download), HUST 99 rows (actual Mendeley inventory incl. publisher sha256). HUST actual files downloaded to git-ignored `data/raw/hust/` and **all 99 verified against publisher SHA-256**; healthy count from actual files on disk: **5 specimens (N4-N8) x 3 loads = 15 recordings** (paper text says 3 healthy — actual files override). Constructibility (`scripts/check_contrasts.py` -> `docs/constructibility.md`): **10/10 contrasts constructible with matched training sets** at manifest level, per-class bearing/recording counts reported there. No fault classifier trained.
- Alternatives: downloading PU now (~20.8 GB unzipped vs ~14 GB free disk, and datacenter page restructured); downloading CWRU now (legacy host certificate hostname mismatch in this environment — script fails loudly, `--base-url` override provided).
- Reason: PU/CWRU constructibility is fully determined by their documented inventories (bearings x conditions x repetitions); file-level checksum verification happens when they are staged, before any run. HUST size confound added to preregistration limitations (specimen = fault x size cell; ball missing 6204; ball clean side = 1 specimen at seed 0).
- Final cluster count stays 10, re-frozen at tagging after PU/CWRU files are staged and re-checked against these manifests.

## 2026-12-29: Rotate all held-out bearings/conditions; window-level window contrasts
- Decision: `enumerate_contrast_splits`/`iter_contrast_splits` enumerate bearing-fold rotations (sorted bearings per label assigned round-robin to F = min-per-label-count folds, every bearing held out exactly once) crossed with every held condition (condition contrasts), every held repetition (repetition contrasts), or every held healthy load (C1) — replacing seed-0 bearing selection and last-condition-only defaults in `make_contrast_split` (kept as single-split convenience). Real-manifest rotation counts: C1 12, C2 12, Pn1 5, Pn2 20, Pn3 100, Pa1 5, Pa2 20, Pa3 100, H1 4, H2 12. New `iter_window_contrast_splits` returns window-level indices: identical training windows on leaky/clean arms, leaky test = recording-stratified held-out windows of the same recordings (disjoint ids), clean test = held-out-bearing windows. Tests added first (red), including explicit no-leaky-test-window-in-training assertion; 15 split tests pass. Preregistration averaging updated: seed-mean within rotation x model, then equal-weight mean over rotations, then models (cluster count unchanged at 10). No fault classifier trained.
- Alternatives: all combinations of held-out bearing sets (PU-natural alone: 2,250 combos x 4 conditions — computationally infeasible as training rotations and not "rotations"); seed-0/last-condition only (rejected: arbitrary bearing/condition draw, CWRU single-split spread up to 35 pts in Zhang & Yang).
- Reason: fold rotations are the standard exhaustive rotation scheme — every bearing/condition held exactly once, feasible counts, no seed-chosen test set. Recorded-stratified window split (vs label-stratified) so every leaky recording actually contributes training windows.

## 2026-12-29: Step 4 synthetic validation — C0/C2 fail, criteria unadjusted
- Decision: generator/diagnostics in `src/evalcontract/synthetic.py`, run by `scripts/run_synthetic.py`; criteria were committed first (`docs/synthetic_criteria.md`, c408500) and applied exactly as frozen. Verdicts (`docs/synthetic_results.md`): C0 FAIL (signatures off: Δ near zero and recording retrieval near chance, but bearing retrieval +0.102/+0.084 over global chance — fault/label preference, since bearing implies label); C1 PASS both contrasts (rho = 1.00, s=4 Δ +0.56/+0.57); C2 FAIL on magnitude only (rho = 1.00 and recording excess +0.676 at s=4, but Δ_window = +0.041 < frozen 0.10; condition recording exposure stayed 0); C3 PASS (separation ≥ +0.70 at s_bearing=2). No criteria tuned. Preregistration limitation added; label-conditional excess retrievability logged as a candidate amendment for reader review, not adopted. Synthetic training only; no real-data classifier trained.
- Reason: the failures are informative about the diagnostics themselves — global-chance baselines are label-confounded for bearing retrieval, and retrieval-to-gap translation is classifier-dependent. Hiding either by retuning would invalidate the validation.

## Open decisions (resolve before tagging prereg-v1)
- D1: re-check power/caveats after Step 3 constructibility gate fixes the final count (PU shared-rig caveat to reader).
- D2: CWRU normal-class handling in grouped/condition-wise contrasts (single healthy configuration).
- D3: PU/HUST windowing/downsampling and subset verification at manifest building.
- D4: author's full firsthand read of both primary papers; re-verify every number/threshold.
- D5: outside reader (ideally a professor) review; log feedback here.
- D6: re-check PyPI/GitHub availability of `evalcontract` before first release.

## 2026-11-01: Project name
- Decision: `evalcontract` for the GitHub repo, Python package, and PyPI name.
- Alternatives: ATLAS (belonged to the deferred six-domain framework, crowded name), splitcheck/leakproof/cordon (taken on PyPI), leakaudit, splitwarden.
- Reason: describes the core idea; unregistered on PyPI when checked. Recheck GitHub and PyPI before the first release.
