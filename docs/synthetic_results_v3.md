# Synthetic validation results v3 (label-restricted, normalized excess)

Run: `scripts/run_synthetic_v3.py` vs frozen `docs/synthetic_criteria_v3.md`
(committed before this run). v1/v2 criteria and results unchanged.
Synthetic training only (logistic regression).

## C0: zero signatures, mean of 20 seeds (41001-41020)

| Seed | Window Δ | Window excess_rec | Window excess_bear | Condition Δ | Condition excess_bear |
|---|---|---|---|---|---|
| 41001 | -0.006 | +0.011 | +0.034 | +0.000 | +0.007 |
| 41002 | +0.005 | -0.012 | -0.020 | -0.002 | -0.011 |
| 41003 | +0.008 | +0.004 | +0.022 | +0.000 | +0.015 |
| 41004 | +0.002 | -0.005 | +0.001 | +0.006 | -0.006 |
| 41005 | +0.011 | -0.013 | +0.022 | -0.000 | +0.009 |
| 41006 | -0.007 | -0.002 | -0.005 | +0.002 | -0.022 |
| 41007 | -0.005 | -0.011 | -0.025 | +0.000 | +0.004 |
| 41008 | +0.008 | -0.006 | -0.005 | -0.005 | +0.008 |
| 41009 | -0.002 | -0.008 | -0.005 | +0.000 | +0.020 |
| 41010 | -0.002 | -0.007 | +0.004 | +0.004 | +0.011 |
| 41011 | -0.007 | -0.006 | +0.022 | -0.005 | -0.006 |
| 41012 | -0.003 | +0.003 | +0.019 | -0.002 | -0.001 |
| 41013 | +0.005 | +0.001 | +0.038 | -0.001 | +0.012 |
| 41014 | +0.007 | -0.008 | -0.013 | +0.003 | +0.005 |
| 41015 | -0.008 | +0.001 | -0.003 | -0.002 | -0.012 |
| 41016 | +0.009 | +0.004 | +0.009 | -0.006 | -0.014 |
| 41017 | -0.009 | -0.002 | -0.012 | +0.003 | +0.003 |
| 41018 | +0.013 | -0.004 | -0.004 | +0.002 | -0.017 |
| 41019 | +0.005 | -0.002 | -0.005 | -0.002 | +0.007 |
| 41020 | +0.006 | -0.005 | -0.010 | +0.002 | -0.011 |

Seed means: window Δ +0.002 (|Δ| range 0.002..0.013), condition Δ -0.000; window excess_rec -0.003, window excess_bear +0.003, condition excess_bear +0.000.

## Primary verdicts (frozen v3 criteria)

- **C0 zero signatures, 20-seed means (|excess|<=0.05, |mean Δ|<=0.02): PASS** — mean excess_rec -0.003, mean excess_bear window +0.003 / condition +0.000; mean Δ window +0.002 / condition -0.000

| Sweep | s | Contrast | Δ | excess_rec | excess_bear | R_excess_rec | R_excess_bear |
|---|---|---|---|---|---|---|---|
| bearing | 0.0 | window | -0.006 | +0.011 | +0.034 | +0.011 | +0.034 |
| bearing | 0.0 | condition | +0.000 | +nan | +0.007 | +0.000 | +0.007 |
| bearing | 0.5 | window | +0.133 | +0.049 | +0.326 | +0.049 | +0.326 |
| bearing | 0.5 | condition | +0.128 | +nan | +0.297 | +0.000 | +0.297 |
| bearing | 1.0 | window | +0.299 | +0.087 | +0.709 | +0.087 | +0.709 |
| bearing | 1.0 | condition | +0.321 | +nan | +0.695 | +0.000 | +0.695 |
| bearing | 2.0 | window | +0.506 | +0.115 | +0.948 | +0.115 | +0.948 |
| bearing | 2.0 | condition | +0.529 | +nan | +0.941 | +0.000 | +0.941 |
| bearing | 4.0 | window | +0.558 | +0.126 | +0.984 | +0.126 | +0.984 |
| bearing | 4.0 | condition | +0.564 | +nan | +0.980 | +0.000 | +0.980 |
| recording | 0.5 | window | +0.025 | +0.066 | +0.076 | +0.066 | +0.076 |
| recording | 0.5 | condition | -0.002 | +nan | -0.000 | +0.000 | -0.000 |
| recording | 1.0 | window | +0.069 | +0.232 | +0.259 | +0.232 | +0.259 |
| recording | 1.0 | condition | -0.008 | +nan | -0.003 | +0.000 | -0.003 |
| recording | 2.0 | window | +0.120 | +0.547 | +0.583 | +0.547 | +0.583 |
| recording | 2.0 | condition | +0.011 | +nan | -0.005 | +0.000 | -0.005 |
| recording | 4.0 | window | +0.138 | +0.735 | +0.747 | +0.735 | +0.747 |
| recording | 4.0 | condition | +0.016 | +nan | -0.002 | +0.000 | -0.002 |
- **C1 bearing signature (window, seed 41001): PASS** — rho(s,excess_bearing)=1.00, rho(s,Δ)=1.00, s=4 excess=+0.984, s=4 Δ=0.558
- **C1 bearing signature (condition, seed 41001): PASS** — rho(s,excess_bearing)=1.00, rho(s,Δ)=1.00, s=4 excess=+0.980, s=4 Δ=0.564
- **C2 recording signature, primary LR (window; condition exposure 0): PASS** — rho(s,excess_recording)=1.00, rho(s,Δ)=1.00, s=4 excess=+0.735, s=4 Δ=0.138
- **C3 separation at s_bearing=2 (recording off): PASS** — window R_excess_bearing-R_excess_recording +0.832; window r_recording-within-bearing-chance -0.002; condition R_excess_bearing-R_excess_recording +0.941
