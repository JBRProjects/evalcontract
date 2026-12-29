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

## Open decisions (resolve before tagging prereg-v1)
- D1: pilot/estimation framing at n = 7 clusters vs add a third bearing-disjoint dataset.
- D2: CWRU normal-class handling in grouped/condition-wise contrasts (single healthy configuration).
- D3: PU windowing/downsampling and natural-damage subset verification.
- D4: author's full firsthand read of both primary papers; re-verify every number/threshold.
- D5: outside reader (ideally a professor) review; log feedback here.
- D6: re-check PyPI/GitHub availability of `evalcontract` before first release.

## 2026-11-01: Project name
- Decision: `evalcontract` for the GitHub repo, Python package, and PyPI name.
- Alternatives: ATLAS (belonged to the deferred six-domain framework, crowded name), splitcheck/leakproof/cordon (taken on PyPI), leakaudit, splitwarden.
- Reason: describes the core idea; unregistered on PyPI when checked. Recheck GitHub and PyPI before the first release.
