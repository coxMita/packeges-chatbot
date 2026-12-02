# Prompt: raise unseen-family recall of the malicious-PyPI detector

> Paste everything below the line into Claude Code at the repo root. Laptop on
> mains power. Expect several hours of background compute.

---

You are working in `packeges-chatbot`, a LightGBM-based malicious PyPI package
detector with an LLM explanation layer. Read `README.md`, `ml/reports/performance.md`
and `ml/reports/generalize.md` first. Then read `ml/generalize.py`, `ml/train_gbdt.py`,
`ml/behaviour.py`, `ml/features.py`, `ml/split.py`, `ml/train_embed.py`,
`ml/calibrate.py` and `backend/assess.py`.

## Goal

Raise **recall on never-seen malware families** (the monthly-retraining evaluation
in `ml/generalize.py`) as far as possible **without breaking the project's
method or its precision bar**. Today it is 69.6% recall at 94.6% precision on the
2026 months. The stretch target is 85–90%. Report whatever is actually reached.
Never inflate it.

## Non-negotiable rules (the integrity of the project)

1. **Choose on DEV, report on FINAL.**
   - DEV: the validation split plus the 2025-07..2025-12 monthly folds.
   - FINAL: the 2026-01..2026-08 monthly folds plus the live PyPI set.
   - Every keep/drop decision, threshold and hyperparameter is chosen on DEV only.
   - The 2026 numbers are already known from earlier runs. Do not let them steer
     any choice. If a change helps 2026 but not 2025, it is dropped.
2. **Selection criterion, fixed in advance:**
   - Highest pooled DEV recall, subject to pooled DEV precision ≥ 95% at the
     ~12 benign : 1 malware evaluation mix.
   - Ties go to the simpler model.
3. **Precision is not traded for recall.** Do not quote precision on a 50/50 mix to
   make a number look better. If you report it, report it next to the real mix.
4. **Grouped splits stay grouped** (`ml/split.py`). No family may straddle
   train/test, and no new-family fold may contain a family seen earlier.
5. **Nothing is ever executed or installed.** Static analysis only. Never weaken
   `ml/safe_extract.py`.
6. **The LLM never classifies.** Keep it out of the verdict path entirely.
7. **CPU budget:** at most 6 worker processes for dataset building and 8 threads
   for training (the laptop overheats). Run long jobs in the background and cache
   intermediate matrices and scores under `data/processed/`. Never re-extract
   features you already have.
8. **Do not commit.** Work on branch `feat/recall`. I will review and commit.

## What is already known (from a diagnostic pass, do not redo it)

- **Misses.** 292 of 1,117 new-family malware are missed by the shipped rule.
  - Only 20 are lost to the capability gate.
  - 140 score below p=0.1.
  - 96 (≈9% of all malware) score below p=0.05. The model is blind to these.
- **Campaign imbalance.** There are 4,242 malware families, and the top 50 account
  for 47% of malware rows (`esq*`, `*candy` campaigns with 200+ copies each). Model
  capacity goes to memorising campaigns.
- **Thresholds come from random grouped CV** (in-distribution), so they sit at
  0.60–0.75 and are too high for new families.
- **Dilution is the dominant failure.**
  - Recall is 99% for ≤ 6 files, 80% for 11–30 and 62% for 31+.
  - Misses have a median of 8 files vs 5 for hits.
  - Misses differ from hits mainly in package-wide `obf_*` text statistics,
    `call_dynamic_attr` and `call_lambda`: shape, not behaviour.
- **The weak months are 2026-03 and 2026-04,** dominated by compromised real
  libraries (`litellm`, `durabletask`, `fluxhttp`, `license-utils-kit`, …).
- **The capability gate is weak.** 49% of benign packages show some capability.
  A two-level "strong indicator" gate was tested offline and gave only +0.5 pt
  recall on 2026. **Do not pursue it further.**
- **The current model's trade-off** on 2026 new families: 80% recall costs 2.1%
  benign FPR (71% precision); 90% recall costs 9.3% FPR (39% precision).
  Threshold moves alone cannot get there. Ranking quality must improve.

## Work plan

Add each step as a new configuration or ablation row in `ml/generalize.py`. Every
config goes through the same monthly retraining (`rolling_scores`) and the same
policy table. Keep a step only if it passes the selection criterion on DEV **on
top of the steps already kept**. Record every result, kept or dropped.

### Step 0: Measurement infrastructure (do first)

- Cache the feature matrix and the per-month train/test indices so each config
  only re-fits.
- Add **95% confidence intervals from a family-cluster bootstrap** (resample
  malware families with replacement, 1,000 draws) for pooled recall, precision
  and FPR. Do this for DEV and FINAL, and for every config.
- Add a **recall-at-fixed-FPR curve** (FPR 0.25%, 0.5%, 1%, 2%) per config. It
  shows ranking gains independent of the threshold.
- Add a pre-declared **"has a payload" slice**: malware with at least one
  capability or decode/exfil/network signal, versus payload-less probes.
  - Fix the definition in code *before* looking at any new results.
  - Report recall on both slices alongside the overall number.

### Step 1: Family-balanced sample weights

- Weight each malware row by `1/sqrt(family size)`. Try a cap of 1/n per family
  above N=20 as a second variant.
- Renormalise so the class balance (`scale_pos_weight`) is unchanged.
- Apply the weights in both CV and the final fit inside `fit()`.

### Step 2: Forward-in-time thresholds

- Inside each monthly training set, set thresholds on a **temporal holdout**
  instead of random grouped CV: new-family malware from the newest 3 months
  before the fold, plus a grouped benign holdout.
- Fit, take thresholds from that holdout (F0.5, 1% FPR, 0.5% FPR, strict 0.1% FPR),
  then refit on everything.
- Compare against the current CV thresholds with the existing `POLICIES` table.

### Step 3: Per-file model (biggest expected lever)

Goal: score each Python file on its own and score a package by its worst file(s),
so one injected file is not diluted.

- Extend `ml/features.py`/`ml/behaviour.py` so that per-file feature vectors can be
  emitted: the same AST visitor, run per file.
  - Cache them to `data/processed/file_features.parquet` with `package`, `path`
    and `group`.
  - Use 6 workers and make the job resumable.
- **Labels (multiple-instance problem).**
  - All files of a benign package are benign.
  - In a malicious package, only the file(s) carrying the payload are positive.
    Approximate this as the top-k files by the `ml/file_scan.py` danger ranking
    (k=1, and as a variant k=2).
  - Exclude the other files of malicious packages from file-level training. Don't
    label them benign.
- Train a file-level LightGBM with grouped CV on package families. Use monotone
  constraints on the danger features, as now.
- Add package-level features to the main model: `file_model_max`, `file_model_top2_mean`
  and `file_model_n_over_0.5`. These must be **out-of-fold for training rows**
  (cross-fitted), or the package model will overfit to them.
- Alternatively, take the max of the package model and the file model. Evaluate both
  variants.
- Exclude test/docs/example paths using `behaviour.TEST_PATH`.

### Step 4: Behaviour-only second model + ensemble

- Train a second LightGBM on behaviour, flow, install, exfil, net and proc features
  only, with no `obf_*` text statistics and no package-shape features.
- Combine it with the main model by (a) rank-average and (b) max of calibrated
  probabilities. Choose the combiner on DEV.

### Step 5: Fine-tuned code encoder (optional, only if Steps 1–4 leave a gap)

- `ml/train_embed.py` uses a frozen CodeBERTa with a linear head. Fine-tune the
  last 2 layers plus the head on the **file-level labels from Step 3**. Score
  packages by their max file.
- Check for a GPU first (`torch.cuda.is_available()`). On CPU only, cap training at
  ~2 h and use the cached tokenised files. If it doesn't fit the budget, skip it
  and say so.
- Feed its package score into the ensemble from Step 4 and judge it on DEV the
  same way.

### Step 6: Targeted features from the hard months

- Hand-inspect about 20 missed packages from the **2025 DEV months** (not 2026) with
  the lowest scores, using `ml/file_scan.py` output.
  - Write one line per package on why it was missed.
  - If a clear, generalisable pattern appears (e.g. an injected file whose style
    differs sharply from the rest of the package), add at most 2–3 features for it.
- Do not write features that match a specific campaign's strings or names.

### Step 7: Hyperparameters

- Run `ml/experiment.py --tune` (or extend it), with the objective set to **pooled
  DEV new-family recall at ≥ 95% precision**, not in-distribution PR-AUC.
- Use a small budget (~30 trials) and save the result to `ml/reports/gbdt_params.json`.

### Step 8: Optional fresher data

- If `ml/acquire_malicious.py`/`ml/acquire_malregistry.py` can fetch newer reports
  (DataDog and OSSF update continuously), refresh them.
- Rebuild features only for new packages.
- Ask me before downloading more than a few GB.

## Ship the winner

1. Port the chosen configuration into `ml/train_gbdt.py` (and any new file-model
   training script), `ml/calibrate.py` and `backend/predict.py`/`backend/assess.py`.
   - Make sure the backend computes per-file scores at request time if Step 3 is kept.
   - Keep `NOVEL_MALWARE_CAUGHT` in `assess.py` in sync with the new live result.
2. Re-run, in order: `python ml/train_gbdt.py`, `python ml/calibrate.py`,
   `python ml/generalize.py`, `python ml/report.py`.
3. Run the tests: `venv/bin/python -m pytest ml/tests`. Add tests for any new
   feature extraction and for the file-level aggregation.
4. Update `README.md` → *Results*, *Generalising to unseen packages* and *Limitations*.
   - Give the new numbers **with 95% CIs**.
   - Update the "tried and rejected" list with every dropped step and its DEV numbers.
   - Keep the old numbers under the existing "Earlier results" disclosure.
5. Smoke-test the backend on 3 benign and 3 held-out malicious packages through
   the live scorer path.

## Final report to me

Give me a short summary with:

- **One table** with one row per config (kept and dropped). Columns: DEV recall,
  precision and FPR with CIs; FINAL recall, precision and FPR with CIs; recall at
  1% FPR; live malware caught out of 27.
- **The before/after headline:** unseen-family recall and precision on 2026, overall
  and on the "has a payload" slice.
- **What failed and why**, in one line each.
- **The remaining gap to 90%**, with an honest explanation of what is left
  (payload-less probes, runtime-only behaviour, …).
- **Total compute time used.**

If any result looks too good, check for leakage before reporting it: a family
present in both train and a new-family fold, out-of-fold features computed
in-fold, or thresholds fitted on FINAL.
