# Synthetic validation results (Step 4)

Run: `scripts/run_synthetic.py` against the frozen criteria in
`docs/synthetic_criteria.md` (committed before this run). All values are
means over all splitter rotations. Logistic regression on synthetic
features only; no real-data classifier was trained.

| Sweep | s | Contrast | Δ | r_rec (chance) | r_bear (chance) | R_rec | R_bear |
|---|---|---|---|---|---|---|---|
| bearing | 0.0 | window | -0.005 | 0.045 (0.019) | 0.213 (0.111) | 0.045 | 0.213 |
| bearing | 0.0 | condition | +0.004 | nan (nan) | 0.195 (0.111) | 0.000 | 0.195 |
| bearing | 0.5 | window | +0.050 | 0.064 (0.019) | 0.324 (0.111) | 0.064 | 0.324 |
| bearing | 0.5 | condition | +0.061 | nan (nan) | 0.309 (0.111) | 0.000 | 0.309 |
| bearing | 1.0 | window | +0.199 | 0.112 (0.019) | 0.562 (0.111) | 0.112 | 0.562 |
| bearing | 1.0 | condition | +0.205 | nan (nan) | 0.551 (0.111) | 0.000 | 0.551 |
| bearing | 2.0 | window | +0.437 | 0.168 (0.019) | 0.872 (0.111) | 0.168 | 0.872 |
| bearing | 2.0 | condition | +0.443 | nan (nan) | 0.867 (0.111) | 0.000 | 0.867 |
| bearing | 4.0 | window | +0.560 | 0.174 (0.019) | 0.964 (0.111) | 0.174 | 0.964 |
| bearing | 4.0 | condition | +0.570 | nan (nan) | 0.957 (0.111) | 0.000 | 0.957 |
| recording | 0.5 | window | +0.007 | 0.091 (0.019) | 0.258 (0.111) | 0.091 | 0.258 |
| recording | 0.5 | condition | +0.003 | nan (nan) | 0.207 (0.111) | 0.000 | 0.207 |
| recording | 1.0 | window | +0.020 | 0.219 (0.019) | 0.378 (0.111) | 0.219 | 0.378 |
| recording | 1.0 | condition | -0.004 | nan (nan) | 0.226 (0.111) | 0.000 | 0.226 |
| recording | 2.0 | window | +0.030 | 0.513 (0.019) | 0.618 (0.111) | 0.513 | 0.618 |
| recording | 2.0 | condition | -0.015 | nan (nan) | 0.240 (0.111) | 0.000 | 0.240 |
| recording | 4.0 | window | +0.041 | 0.694 (0.019) | 0.759 (0.111) | 0.694 | 0.759 |
| recording | 4.0 | condition | -0.019 | nan (nan) | 0.240 (0.111) | 0.000 | 0.240 |

## Criterion verdicts (frozen criteria, unadjusted)

- **C0 signatures off: near chance & near-zero gap: FAIL** — window/recording excess +0.026; window/bearing excess +0.102; window |Δ| 0.005; condition/bearing excess +0.084; condition |Δ| 0.004
- **C1 bearing signature (window): PASS** — rho(s,r_bearing)=1.00, rho(s,Δ)=1.00, s=4 excess=+0.853, s=4 Δ=0.560
- **C1 bearing signature (condition): PASS** — rho(s,r_bearing)=1.00, rho(s,Δ)=1.00, s=4 excess=+0.846, s=4 Δ=0.570
- **C2 recording signature (window; condition exposure stays 0): FAIL** — rho(s,r_recording)=1.00, rho(s,Δ)=1.00, s=4 excess=+0.676, s=4 Δ=0.041
- **C3 separation at s_bearing=2 (recording off): PASS** — window R_bearing-R_recording +0.704; window r_recording-within-bearing-chance +0.002; condition R_bearing-R_recording +0.867

## Failure analysis (no criteria were adjusted)

- **C0 fail is a chance-definition failure, not a leakage-trained gap:**
  at zero signatures Δ is near zero in both contrasts and recording
  retrieval is near global chance (+0.026), but bearing retrieval sits
  +0.102/+0.084 above *global* chance. Cause: the fault subspace makes
  nearest neighbours prefer the same label, and a bearing implies its
  label, so same-bearing retrieval is elevated even with no bearing
  signature. A label-conditional chance level would be the correct null
  for r_bearing; that is recorded as a limitation/amendment candidate
  for reader review, not adopted retroactively here.
- **C2 fail is a magnitude failure with perfect ordering:** recording
  retrievability rises monotonically (rho = 1.00, s=4 excess +0.676) yet
  Δ_window reaches only +0.041 at s_recording = 4, below the frozen
  0.10 endpoint. In this generator/classifier pairing the logistic model
  exploits recording-subspace memorisation far less than bearing-
  subspace memorisation (C1 Δ = +0.56), so a strong retrieval signal
  need not produce a large realised gap. Condition-contrast recording
  exposure stayed 0 at every strength, as required.
- **C1/C3 pass strongly:** Δ and r_bearing rise monotonically to
  Δ ≈ +0.56/+0.57, and at s_bearing = 2 with recording off, retrieval
  separates cleanly (R_bearing - R_recording ≥ +0.70; recording
  retrieval at its within-bearing null, +0.002).
