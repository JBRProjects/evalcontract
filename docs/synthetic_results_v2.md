# Synthetic validation results v2 (label-conditional excess)

Run: `scripts/run_synthetic_v2.py` vs frozen `docs/synthetic_criteria_v2.md`
(committed before this run; thresholds unchanged from v1, applied to the
new excess). Generator seed 20261230, window base seed 1000. Original v1
criteria/results (`docs/synthetic_criteria.md`, `docs/synthetic_results.md`)
are unchanged. Synthetic training only.

| Sweep | s | Contrast | Δ | excess_rec | excess_bear | R_excess_rec | R_excess_bear |
|---|---|---|---|---|---|---|---|
| bearing | 0.0 | window | +0.024 | -0.023 | -0.127 | -0.023 | -0.127 |
| bearing | 0.0 | condition | +0.009 | +nan | -0.139 | +0.000 | -0.139 |
| bearing | 0.5 | window | +0.053 | -0.005 | -0.014 | -0.005 | -0.014 |
| bearing | 0.5 | condition | +0.047 | +nan | -0.031 | +0.000 | -0.031 |
| bearing | 1.0 | window | +0.129 | +0.039 | +0.231 | +0.039 | +0.231 |
| bearing | 1.0 | condition | +0.125 | +nan | +0.224 | +0.000 | +0.224 |
| bearing | 2.0 | window | +0.265 | +0.094 | +0.541 | +0.094 | +0.541 |
| bearing | 2.0 | condition | +0.268 | +nan | +0.525 | +0.000 | +0.525 |
| bearing | 4.0 | window | +0.378 | +0.099 | +0.640 | +0.099 | +0.640 |
| bearing | 4.0 | condition | +0.377 | +nan | +0.633 | +0.000 | +0.633 |
| recording | 0.5 | window | +0.029 | +0.021 | -0.106 | +0.021 | -0.106 |
| recording | 0.5 | condition | +0.006 | +nan | -0.134 | +0.000 | -0.134 |
| recording | 1.0 | window | +0.043 | +0.138 | -0.015 | +0.138 | -0.015 |
| recording | 1.0 | condition | +0.003 | +nan | -0.130 | +0.000 | -0.130 |
| recording | 2.0 | window | +0.077 | +0.415 | +0.208 | +0.415 | +0.208 |
| recording | 2.0 | condition | +0.007 | +nan | -0.142 | +0.000 | -0.142 |
| recording | 4.0 | window | +0.104 | +0.623 | +0.384 | +0.623 | +0.384 |
| recording | 4.0 | condition | +0.017 | +nan | -0.149 | +0.000 | -0.149 |

## Primary verdicts (logistic regression, frozen v2 criteria)

- **C0 signatures off (excess near chance, |Δ| near zero): FAIL** — window/recording excess -0.023; window/bearing excess -0.127; window |Δ| 0.024; condition/bearing excess -0.139; condition |Δ| 0.009
- **C1 bearing signature (window): PASS** — rho(s,excess_bearing)=1.00, rho(s,Δ)=1.00, s=4 excess=+0.640, s=4 Δ=0.378
- **C1 bearing signature (condition): PASS** — rho(s,excess_bearing)=1.00, rho(s,Δ)=1.00, s=4 excess=+0.633, s=4 Δ=0.377
- **C2 recording signature, primary LR (window; condition exposure 0): PASS** — rho(s,excess_recording)=1.00, rho(s,Δ)=1.00, s=4 excess=+0.623, s=4 Δ=0.104
- **C3 separation at s_bearing=2 (recording off): PASS** — window R_excess_bearing-R_excess_recording +0.447; window r_recording-within-bearing-chance -0.017; condition R_excess_bearing-R_excess_recording +0.525

## Exploratory C2 by classifier (non-governing; same thresholds applied descriptively)

| Model | rho(s,Δ) | s=4 Δ | s=4 excess_rec | Meets frozen C2 thresholds? |
|---|---|---|---|---|
| stump | nan | -0.003 | +0.623 | no |
| rf | 1.00 | +0.199 | +0.623 | yes |
| svm | 1.00 | +0.184 | +0.623 | yes |
