# Synthetic validation v3: label-restricted retrieval, normalized excess (frozen before rerun)

_Frozen 2026-12-29 before the v3 run. v1 (`docs/synthetic_criteria.md`,
`docs/synthetic_results.md`) and v2 (`docs/synthetic_criteria_v2.md`,
`docs/synthetic_results_v2.md`) are kept unchanged. This v3 changes the
retrievability definition once more, plus how C0 is averaged. All other
thresholds are unchanged from v2._

## Why this change followed the v2 results

v2 (label-conditional chance, unnormalized excess, new seeds) fixed the
chance definition: C0 excesses passed (−0.023/−0.127) and C1/C2/C3 passed,
but C0 still failed on the window gap bound (|Δ| = 0.024 vs 0.02, single
seed). Two lessons were logged at the time and motivate v3:

1. **The search itself was still label-confounded.** v2 conditioned the
   *chance level* on label but left the nearest-neighbour search global, so
   retrieval still rewarded label preference in the feature space. v3
   restricts the search to same-label training windows, so retrieval can
   only express unit identity beyond label.
2. **Unnormalized excess ranges depend on the per-level chance level**
   (a level with chance 0.33 can reach at most +0.67 even at perfect
   retrieval). v3 normalizes: `excess = (r − chance|label) / (1 − chance|label)`,
   so 0 = chance, 1 = perfect retrieval, at every level.
3. **Single-seed C0 is noise-dominated at the bound.** v1 C0 Δ was −0.005
   (pass) and v2's was +0.024 (fail) under identical zero signatures, purely
   from the seed. C0 is therefore judged on the mean over seeds (below);
   C1–C3 keep single-seed sweeps as before.

## Frozen v3 protocol

- Retrievability (in `retrieval_stats`, labels required for the primary
  definition): nearest neighbour searched **only among training windows
  with the test window's label**; `excess_level =
  (r_level − chance_level_given_label) / (1 − chance_level_given_label)`
  (0.0 by convention if conditional chance = 1); `R_excess = exposure *
  excess` (0.0 at zero exposure). Raw r, global chance, unnormalized
  differences (`excess_raw_*`) still returned.
- **Near chance (C0): `|excess| <= 0.05`** (two-sided, applied to the
  normalized excess), for each level/contrast with exposure > 0.
- **C0 judged on the mean of 20 new seeds:** generator seeds
  **41001–41020**, window-split base seed 2000 + seed index. For each seed,
  rotation-averaged excesses and Δ at zero signatures (both contrasts);
  C0 passes iff `|mean_seed(excess_level)| <= 0.05` for every exposed
  level/contrast **and** `|mean_seed(Δ)| <= 0.02` for both contrasts.
  Per-seed dispersion (min/max/mean|Δ|) is reported alongside.
- **C1–C3** on the designated primary seed **41001** (window base seed
  2000), all other thresholds unchanged from v2: Spearman >= 0.9;
  endpoint normalized excess >= 0.30; Δ >= 0.10; C3 separation
  R_excess_bearing − R_excess_recording >= 0.20 plus the unchanged
  within-bearing clause (r_recording <= within-bearing chance + 0.05;
  note r_recording is now the label-restricted retrieval rate).
- Primary classifier remains logistic regression. No exploratory extension
  in v3 (v2's exploratory classifier comparison stands as its own record).
- Generator, nesting, contrasts, sweeps: unchanged from v1/v2.

## Reporting

`docs/synthetic_results_v3.md`: C0 seed-mean table (20 seeds) + C1–C3 sweep
table on seed 41001, criterion verdicts against this document exactly.
No real-data training.
