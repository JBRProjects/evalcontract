# evalcontract: setup and execution guide

Reference for taking the project from a zip file to a published, preregistered study. Work top to bottom. Each part ends with a "done when" checklist. Do not skip ahead; the order matters most in Part 7.

Contents
1. Tools you need
2. Local setup
3. GitHub repository
4. CI check and troubleshooting
5. Project board
6. Daily workflow
7. M0: Protocol (literature, CWRU docs, thresholds, reader, tag)
8. M1: Repo and data
9. M2: Splits and baselines
10. M3: Diagnostics
11. M4: Writeup
12. Rules that protect the study
13. Parked ideas
14. Command cheat sheet
15. Troubleshooting table

---

## 1. Tools you need

| Tool | Why | Check |
|------|-----|-------|
| Git | Version control | `git --version` |
| Python 3.10 or newer | The library | `python --version` (Windows: `py --version`) |
| GitHub account | Hosting, CI, Project board | log in on github.com |
| GitHub CLI (`gh`) | Runs the project script | `gh --version` |
| Code editor | VS Code is fine | n/a |
| Bash | The project script is bash | Mac/Linux terminal, or Git Bash / WSL on Windows |

Install `gh` from https://cli.github.com, then run `gh auth login` and follow the prompts (choose GitHub.com, HTTPS, browser login).

Done when: all five commands above print versions and `gh auth status` says you are logged in.

---

## 2. Local setup

### 2.1 Extract and rename
1. Extract `leakage-study-foundation.zip`.
2. Rename the extracted folder `leakage-study-foundation` to `evalcontract`.
3. Open the folder. You should see: `PREREGISTRATION.md`, `DECISIONS.md`, `README.md`, `pyproject.toml`, `src/`, `tests/`, `docs/`, `scripts/`.
4. Turn on hidden files. You must also see `.github/` and `.gitignore`. Without `.github/`, CI will not run.

### 2.2 Create a virtual environment
Run these from inside the `evalcontract` folder.

Mac/Linux:
```
python3 -m venv .venv
source .venv/bin/activate
```
Windows (PowerShell):
```
py -m venv .venv
.venv\Scripts\Activate.ps1
```
If PowerShell blocks the script, run `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` once, then retry.

Your prompt should now show `(.venv)`.

### 2.3 Install and test
```
pip install --upgrade pip
pip install -e ".[dev]"
ruff check .
pytest
```
Expected: ruff reports no problems and pytest reports 2 passed. Fix any failure here before pushing anything.

Done when: `pytest` passes locally and `ruff check .` is clean.

---

## 3. GitHub repository

### 3.1 Create the empty repo
On github.com choose New repository:
- Name: `evalcontract`
- Description: `Declare your dataset's groups and time order once; evalcontract enforces leak-free splits and audits evaluation leakage in windowed time-series ML. Case study: bearing-fault diagnosis on CWRU.`
- Public or private: your choice. Private is fine until the preregistration is final; you can switch later.
- Do NOT add a README, .gitignore, or license (the folder already has what it needs; you add the license in 3.3).

### 3.2 Initialize and push
```
git init -b main
git add .
git status
git commit -m "Initial scaffold: preregistration draft, contract stub, CI"
git remote add origin https://github.com/<your-username>/evalcontract.git
git push -u origin main
```
Check `git status` before committing. You should NOT see `.venv/` listed (it is in `.gitignore`). If you do, stop and check that `.gitignore` exists.

If the push asks for a password, GitHub no longer accepts account passwords. Use `gh auth login` (above), or create a personal access token and paste that instead.

### 3.3 Add the license
On GitHub: Add file, Create new file, name it `LICENSE`, click "Choose a license template", select Apache License 2.0, fill in your name and the year, commit. Then run `git pull` locally.

### 3.4 Add description topics
On the repo page, click the gear next to About and add topics: `data-leakage`, `machine-learning`, `time-series`, `evaluation`, `reproducibility`, `reproducible-research`, `bearing-fault-diagnosis`, `condition-monitoring`, `scikit-learn`, `python`. Leave the website blank.

Done when: the repo shows your files, a license, and topics.

---

## 4. CI check and troubleshooting

1. Open the repo, then the Actions tab.
2. The `tests` workflow runs on every push. It tests Python 3.10 and 3.12.
3. Wait for green checks on both.

If it fails:
- Click the failed run, then the failed step, and read the error.
- `ruff check` failure: run `ruff check .` locally, fix, commit, push.
- `pytest` failure: run `pytest` locally and fix.
- "No module named evalcontract": `pip install -e ".[dev]"` failed; check `pyproject.toml` is intact and the folder layout is `src/evalcontract/`.
- Workflow does not appear at all: `.github/workflows/tests.yml` was not committed; check it exists and `git add .github`.

Rule: CI must be green before you start any new work.

Done when: both matrix jobs are green.

---

## 5. Project board

### 5.1 Run the script
```
gh auth refresh -s project
REPO=<your-username>/evalcontract ./scripts/create_github_project.sh
```
Windows: run from Git Bash or WSL. If you get "permission denied", run `chmod +x scripts/create_github_project.sh` first.

It creates 7 labels, 6 milestones, a GitHub Project, and 15 issues attached to the right milestones and the project.

### 5.2 Run it once only
Running it again creates duplicate milestones and issues. If something fails halfway, do not rerun blindly. Check what exists in the repo's Issues and Milestones pages, delete duplicates by hand, and create only the missing items from the GitHub web UI.

### 5.3 Configure the board
In the Project, set up columns or a Status field: Backlog, Ready, In progress, Review, Done. Move the M0 issues to Ready. Keep at most 2 issues in "In progress".

### 5.4 Known rough edges
The script was syntax-checked but not run against GitHub. If a command errors (most likely the project creation or item-add step), create that part by hand in the web UI. The project's core content is the issue list in the script; copy titles and bodies from it.

Done when: the repo has milestones M0 to M5, the issues exist, and the board shows them.

---

## 6. Daily workflow

Even working alone, use branches and pull requests. They give you CI on every change and a written history.

### 6.1 Protect main
In the repo settings, find Branches (or Rules), and add a rule for `main`: require a pull request, require the `tests` status checks to pass. The exact menu names change; look for "branch protection" or "rulesets".

### 6.2 One issue, one branch, one PR
```
git checkout main
git pull
git checkout -b feature/windowing
# work, commit often
git push -u origin feature/windowing
```
Open a pull request on GitHub. In the description write: what changed, why, how you tested it, whether it affects scientific results. Include `Closes #<issue number>`. Merge when CI is green, then delete the branch.

Branch prefixes: `feature/` new functionality, `fix/` bugs, `research/` experiments, `docs/` documentation.

### 6.3 Commit messages
Short imperative first line: `Add recording-grouped splitter`, `Fix window overlap off-by-one`. One logical change per commit.

### 6.4 Session habit
Pick one issue, finish it or leave it with a note, and update `DECISIONS.md` if you made a design choice. Small sessions are fine.

---

## 7. M0: Protocol

Goal: commit a protocol you could not tune to the results. No experiments yet.

### 7.1 Literature check (do first)
Purpose: learn what has already been measured, so your question is positioned correctly.

Search Google Scholar, arXiv, and your university library for combinations of:
- "CWRU bearing dataset data leakage"
- "CWRU benchmark evaluation random split overlapping windows"
- "bearing fault diagnosis reproducibility cross-load generalization"
- "Smith Randall 2015 benchmark study bearing diagnostics" (a commonly cited reference; verify it and its citation details yourself)
- "time series window overlap train test leakage"

For each relevant paper, record in `docs/literature.md`:
- Citation (authors, year, venue, link)
- What dataset and splits they used
- What they measured about leakage or generalization
- What they did NOT measure
- How it affects your hypotheses

Decision after reading: if a paper already answered H1 to H3 thoroughly, change the framing (for example, emphasize H4 and the tool). Log that in `DECISIONS.md`. Verify every citation yourself; do not copy a reference you have not opened.

### 7.2 Read the CWRU documentation
Read the dataset's own documentation pages and any accompanying description of the test rig. Then check each statement in `PREREGISTRATION.md` Section 3 against it: sampling rates, fault types, fault diameters, motor loads, sensor locations, how normal-condition recordings are labeled. Correct the preregistration where I wrote from memory. Also read the site's terms of use for redistribution.

### 7.3 Justify the thresholds
In `DECISIONS.md` add an entry per threshold in Section 8 (the 0.95 in H1, the 0.05 in H2, and the others). For each: where the number comes from (a paper you read, or a stated reasoning), and what you would conclude if the true value were above or below it. A threshold you cannot justify should be reworded as "any statistically distinguishable difference" with a CI rule.

### 7.4 Resolve open decisions
Items listed under "Open decisions" in `DECISIONS.md`: normal recordings in S4, and anything the CWRU documentation changed.

### 7.5 Send to one outside reader
Pick a professor, TA, or research-minded classmate. Send a short email (template below) with `PREREGISTRATION.md` attached or linked. Give them a week. Record their feedback and your response in `DECISIONS.md`.

Template:
```
Subject: Feedback request: preregistration for a bearing-fault evaluation study

Hi <name>,

I'm starting a small research project on how evaluation setup (random window splits vs recording-grouped vs cross-load splits) changes reported accuracy on the CWRU bearing dataset, plus tools to detect leakage. I wrote a preregistration before running anything. Would you be willing to skim it and tell me whether the design would convince you, and what you'd change? 10 to 15 minutes is plenty.

Link/attachment: <PREREGISTRATION.md>

Thanks,
Jayaditya
```
Do not send it before 7.2 and 7.3 are done, or you waste their time on known gaps.

### 7.6 Tag the protocol
After feedback is incorporated:
```
git checkout main
git pull
git tag -a prereg-v1 -m "Preregistration v1, committed before any experiment"
git push origin prereg-v1
```
Change the "Status: DRAFT" line in `PREREGISTRATION.md` to reference the tag, commit that first, then tag. From now on, changes go in the amendment table (Section 11 of the preregistration), with a note on whether results had been seen.

Done when: `docs/literature.md` exists, the preregistration is corrected and justified, feedback is logged, and `prereg-v1` is pushed.

---

## 8. M1: Repo and data

Open these only after `prereg-v1`.

### 8.1 CWRU download script (`scripts/download_cwru.py`)
Requirements:
- Reads a list of file names and URLs from a small manifest file in the repo.
- Downloads into `data/raw/` (git-ignored).
- Verifies a SHA-256 checksum for each file; the first download generates the checksum list, which you commit.
- Skips files already present with a matching checksum.
- Fails loudly on a mismatch; never silently re-downloads or edits files.
- Prints the dataset's license/terms reminder.
Test: a unit test using a tiny fake file and a known checksum.

### 8.2 Manifest (`data/manifest.csv`)
One row per recording. Columns: `recording_id`, `file`, `fault_type`, `fault_diameter`, `load`, `speed`, `sampling_rate`, `sensor`, `source_note`. Build from the documentation, not from file names alone. Add a test that every file referenced exists and every recording has a unique ID. Log any ambiguity in `DECISIONS.md`.

### 8.3 Loader
Reads a recording into a NumPy array plus its manifest row. Document the file format quirks you discover (variable names inside the files, multiple sensor channels).

### 8.4 Windowing (`src/evalcontract/windowing.py`)
Spec:
- Inputs: signal array, window length, overlap fraction, recording ID, label.
- Output: windows plus a table with `recording_id`, `start`, `label`.
- No window crosses the end of a recording; the final partial window is dropped and the drop count is recorded.
Tests:
- Window count matches the hand-calculated formula for several length/overlap pairs.
- 0% overlap produces disjoint windows; 50% overlap shares exactly half.
- Every window's `start` matches the slice it came from.

### 8.5 Pin the environment
Produce a lock file (for example with `pip freeze > requirements-lock.txt` after a clean install, or a tool such as pip-tools or uv) and commit it. Record library versions in every experiment run later.

Done when: a clean clone can run one command to download and verify the data, build the manifest, and produce windows, all under tests.

---

## 9. M2: Splits and baselines

### 9.1 Splitters (`src/evalcontract/splits.py`)
Implement S1 to S4 exactly as defined in the preregistration. Use the `Contract` to say which column is the group, which is the order, and which are factors.

Core test (write it before the splitter code):
```
def assert_no_group_overlap(train_groups, test_groups):
    assert set(train_groups).isdisjoint(set(test_groups))
```
Apply it to every fold of S2, S3, and S4. Add tests that:
- S1 does mix recordings across train and test (otherwise it is not the baseline you claim).
- S3 test folds contain exactly one load; S4 test folds contain exactly one fault diameter.
- Folds missing classes are reported with a clear message, not silently dropped.

### 9.2 Features (`src/evalcontract/features.py`)
Time-domain: RMS, peak-to-peak, crest factor, skewness, kurtosis. Frequency-domain: band energies, spectral entropy, centroid. Envelope-spectrum features. Test each against hand-calculated values and SciPy where an equivalent exists (for example kurtosis of a known array). Use tolerance comparisons (`numpy.testing.assert_allclose`), never exact equality.

### 9.3 Harness
One YAML config per run, for example:
```
run_name: s2_rf_overlap50
dataset: cwru_12k_drive_end
task: fault_type_4class
window: {length: 2048, overlap: 0.5}
split: {protocol: S2, folds: 5}
model: {name: random_forest, params: {n_estimators: 300}}
seed: 0
```
Each run writes one JSON file containing: the config, git commit hash, library versions, seed, per-fold metrics, and a timestamp. Tuning happens inside training folds only. A run that fails writes a failure record; do not delete it.

### 9.4 Bootstrap over recordings
Resample recordings with replacement, recompute the metric on the pooled predictions of those recordings, repeat 2000 times, take percentile intervals. Validate on synthetic data with known variance before using on CWRU. Never resample windows.

### 9.5 Baseline table
One command regenerates the table of macro-F1 and accuracy for every model x split with CIs. Commit the generated table with the commit hash it came from. Look at it honestly: if the gap predicted by H2 is absent, that is a result. Record it and proceed.

Done when: the baseline table regenerates from one command on a clean clone, and every splitter has its leakage test.

---

## 10. M3: Diagnostics

### 10.1 Validate before trusting
Create synthetic datasets with known properties:
- Leaky: each recording has a unique fixed offset or noise signature; labels depend on class only.
- Clean: no recording-specific signature.
Your diagnostics must separate these. If they cannot, they are not ready for CWRU.

### 10.2 Recording-ID probe
Train a classifier to predict recording ID from held-out windows of the same recordings. Report accuracy against chance (1 / number of recordings), with CIs. Use only features/signals available at the same stage as the main models.

### 10.3 Nearest-neighbor audit
For each test window, find the nearest training window in feature space; report the fraction that come from the same recording, per split protocol. State the distance metric and scaling.

### 10.4 Overlap sweep
Repeat the S1 and S2 baselines at 0, 25, 50, 75, and 90 percent overlap. Plot the S1 minus S2 gap and the probe score against overlap. Test H4 with Spearman correlation and a CI.

### 10.5 Interpretation discipline
The probe and the metric gap are associated measures. Do not claim the probe causes or explains the gap beyond what the data supports. State that in the writeup.

Done when: diagnostics pass the synthetic validation and all three produce results on CWRU.

---

## 11. M4: Writeup

Structure: Introduction and related work (from `docs/literature.md`); Data and protocol; Methods; Results by hypothesis (H1 to H4, each marked supported or not supported against its pre-committed rule); Diagnostics; Limitations (copy and expand Section 10 of the preregistration); Reproducibility statement.

Requirements:
- Every figure and table regenerates with one documented command.
- Report all hypotheses, including unsupported ones.
- Label any analysis not in the preregistration as exploratory.
- Include the amendment table and its history.
- Ask your outside reader (or a second one) to read the draft before you post anything.

Post to arXiv or a workshop only after that review. Check the venue's rules; some count preregistered reports differently.

Done when: the draft is reviewed and all numbers trace to stored runs.

---

## 12. Rules that protect the study

1. No test-fold information in scaling, feature selection, or tuning.
2. Resample recordings, never windows, for uncertainty.
3. Every reported number comes from a stored run with config, seed, commit, and versions.
4. Never delete failed or unfavorable runs.
5. Changes to the protocol after `prereg-v1` go in the amendment table with whether results were seen.
6. Do not reuse a test result to choose a model or threshold.
7. Never commit raw data, credentials, or tokens.
8. Keep `DECISIONS.md` current; it becomes your methods section.

---

## 13. Parked ideas (do not start before M2 is done)

- 1D-CNN and small transformer (T4 runs; add through an amendment)
- Pretrained time-series models (check their training data for contamination first)
- Gemma or other LLM probe, or a local report writer
- Second bearing dataset (Paderborn, MFPT, XJTU-SY, IMS)
- Second domain (EEG across subjects is the best fit)
- Any C++ (only after profiling shows a measured bottleneck)
- Other ATLAS domains (water quality, energy, network, astronomy)

When one of these starts, open an issue, write an amendment, and keep it out of the main branch until it has tests.

---

## 14. Command cheat sheet

```
# environment
source .venv/bin/activate          # Windows: .venv\Scripts\Activate.ps1
pip install -e ".[dev]"

# quality
ruff check .
ruff check . --fix
pytest
pytest -x -q                        # stop at first failure

# git
git status
git checkout -b feature/<name>
git add -p                          # review changes before staging
git commit -m "Message"
git push -u origin feature/<name>
git pull
git log --oneline -10

# protocol tag
git tag -a prereg-v1 -m "Preregistration v1"
git push origin prereg-v1

# github cli
gh auth status
gh issue list
gh pr create --fill
gh pr checks
```

---

## 15. Troubleshooting table

| Symptom | Likely cause | Fix |
|---------|--------------|-----|
| `ModuleNotFoundError: evalcontract` | Not installed in the active venv | Activate the venv, `pip install -e ".[dev]"` |
| `.venv` shows up in `git status` | `.gitignore` missing or not committed | Check the file exists; `git rm -r --cached .venv` |
| Push rejected, "fetch first" | GitHub has commits you lack (for example the LICENSE) | `git pull --rebase`, then push |
| CI has no runs | `.github/workflows/tests.yml` not committed | `git add .github`, commit, push |
| CI ruff failure | Style issue | `ruff check . --fix`, review, commit |
| Script: permission denied | Not executable | `chmod +x scripts/create_github_project.sh` |
| Script: project command fails | Missing token scope | `gh auth refresh -s project` |
| Script created duplicates | It was run twice | Delete duplicates in the web UI |
| PowerShell blocks venv activation | Execution policy | `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` |
| Results suspiciously perfect | Leakage in your own pipeline | Run the group-overlap test and the recording-ID probe on your own splits |
