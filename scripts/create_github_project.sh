#!/usr/bin/env bash
# Creates labels, milestones, issues, and a GitHub Project (v2) for the study.
# Prereqs: gh CLI installed and logged in (gh auth login), plus the project scope:
#   gh auth refresh -s project
# Usage: REPO=youruser/yourrepo OWNER=@me ./scripts/create_github_project.sh
set -euo pipefail
: "${REPO:?set REPO=owner/name}"
OWNER="${OWNER:-@me}"
PROJECT_TITLE="${PROJECT_TITLE:-Leakage study}"

label() { gh label create "$1" --repo "$REPO" --color "$2" --description "$3" --force >/dev/null; }
label data        1d76db "Datasets, manifests, loaders"
label splits      5319e7 "Split protocols and leakage tests"
label models      0e8a16 "Models and features"
label diagnostics d93f0b "Leakage diagnostics"
label writing     fbca04 "Preregistration and paper"
label infra       c5def5 "Repo, CI, tooling"
label prereg      b60205 "Affects the preregistration"

milestone() {
  gh api "repos/$REPO/milestones" -f title="$1" -f description="$2" >/dev/null
}
milestone "M0 Protocol"          "PREREGISTRATION.md committed and tagged prereg-v1"
milestone "M1 Repo and data"     "Pinned env, CI, CWRU download script with checksums, manifest"
milestone "M2 Splits and baselines" "All splitters tested; baseline results"
milestone "M3 Diagnostics"       "Recording-ID probe, nearest-neighbor audit, overlap sweep"
milestone "M4 Writeup"           "Figures regenerate from one command; external reader feedback"
milestone "M5 Stretch"           "Second dataset, deep/pretrained models via amendment, release"

PROJECT_URL=$(gh project create --owner "$OWNER" --title "$PROJECT_TITLE" --format json --jq '.url')
echo "Project: $PROJECT_URL"

issue() { # title milestone labels body
  url=$(gh issue create --repo "$REPO" --title "$1" --milestone "$2" --label "$3" --body "$4")
  gh project item-add "$(echo "$PROJECT_URL" | awk -F/ '{print $NF}')" --owner "$OWNER" --url "$url" >/dev/null
  echo "$url"
}

issue "Finalize preregistration and justify thresholds" "M0 Protocol" "writing,prereg" \
  "Review PREREGISTRATION.md, justify the numeric thresholds in DECISIONS.md, then tag prereg-v1."
issue "Repo scaffold: packaging, ruff, pytest, CI" "M1 Repo and data" "infra" \
  "Clean clone must pass ruff and pytest in GitHub Actions. Add a pinned environment (lock file)."
issue "CWRU download script with checksums" "M1 Repo and data" "data" \
  "Script downloads the files, verifies checksums, and never commits raw data. Confirm dataset terms of use."
issue "Build and verify the CWRU manifest" "M1 Repo and data" "data" \
  "CSV: file, fault type, diameter, load, speed, sampling rate, sensor. Verify against dataset documentation."
issue "Windowing with configurable length and overlap" "M1 Repo and data" "data" \
  "Each window carries recording ID, start index, label. Tests for boundary handling."
issue "Splitters S1-S4 with leakage tests" "M2 Splits and baselines" "splits" \
  "Tests must assert no group crosses train/test for S2-S4. Report folds that miss classes."
issue "Feature extraction (time, spectral, envelope)" "M2 Splits and baselines" "models" \
  "Unit tests against hand-calculated examples and SciPy references."
issue "Evaluation harness with run logging" "M2 Splits and baselines" "infra,models" \
  "YAML config per run; log seed, git commit, library versions; one JSON result per run."
issue "Bootstrap CIs over recordings" "M2 Splits and baselines" "models,splits" \
  "Resample recordings, not windows. Test on synthetic data with known variance."
issue "Baseline results across S1-S4" "M2 Splits and baselines" "models" \
  "Majority, threshold, LR, RF, SVM; 5 seeds; produce the baseline table with one command."
issue "Recording-ID probe" "M3 Diagnostics" "diagnostics" \
  "Validate on synthetic data with known leakage and known no-leakage before using on CWRU."
issue "Nearest-neighbor contamination audit" "M3 Diagnostics" "diagnostics" \
  "Fraction of test windows whose nearest training window is from the same recording."
issue "Overlap sweep (0 to 90 percent)" "M3 Diagnostics" "diagnostics,splits" \
  "Plot S1-S2 gap and probe score against overlap."
issue "Literature notes on CWRU evaluation practice" "M0 Protocol" "writing" \
  "Verify citations yourself and record what prior work already measured, to position the contribution."
issue "Send preregistration to one outside reader" "M0 Protocol" "writing" \
  "A professor or research-minded peer. Record feedback in DECISIONS.md."
echo "Done."
