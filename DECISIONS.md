# Decision log

One entry per design decision: date, decision, alternatives considered, reason.

## 2026-11-01: Scope narrowed to a single study
- Decision: one study (bearing-fault evaluation leakage) plus a small evaluation-contract library, instead of a six-domain framework.
- Alternatives: six-domain ATLAS framework; foundation-model transfer study first.
- Reason: finishable by one person part-time, and the framework should be extracted from a real study rather than designed up front.

## 2026-11-01: Python only, CPU only for the foundation
- Decision: no C++ and no GPU work until baseline results exist.
- Reason: no measured bottleneck; avoid build complexity.

## Open decisions (resolve before tagging prereg-v1)
- Justify the numeric thresholds in Section 8 of PREREGISTRATION.md.
- Confirm class handling for normal recordings in S4.
- License check (name chosen: evalcontract).

## 2026-11-01: Project name
- Decision: `evalcontract` for the GitHub repo, Python package, and PyPI name.
- Alternatives: ATLAS (belonged to the deferred six-domain framework, crowded name), splitcheck/leakproof/cordon (taken on PyPI), leakaudit, splitwarden.
- Reason: describes the core idea; unregistered on PyPI when checked. Recheck GitHub and PyPI before the first release.
