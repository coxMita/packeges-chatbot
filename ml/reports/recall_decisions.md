# Recall on unseen families: decision log

Written as the work happened, each entry **before** any FINAL (2026 / live) score
of that configuration was computed. The code that fixes the protocol is the
"recall on unseen families" section of `ml/generalize.py`.

## Protocol (fixed before any configuration was scored)

- DEV = validation split + monthly folds 2025-07..2025-12 (541 new-family malware,
  ~1,100 test-split benign per month).
- FINAL = monthly folds 2026-01..2026-08 (576 new-family malware) + 247 live PyPI
  packages. Scored only after all decisions below were written.
- Criterion: the highest pooled DEV-months recall over (configuration, decision
  rule) pairs whose pooled DEV-months precision is >= 95% at the real ~12:1 mix.
  The validation split (~60% malware) is an in-distribution guard only.
- A step is kept only if it beats the incumbent by >= 1.0 pt DEV recall (about 5
  of the 541 DEV malware). A smaller gain is a tie; ties go to the simpler model.
- "Has a payload" slice (`PAYLOAD_SIGNALS`): a `behaviour.CAPABILITY` signal, or
  any decode / exec / process / network call, or a hardcoded IP, throwaway TLD or
  URL in a binary. Defined before any new result was looked at.
- CIs: 1,000-draw cluster bootstrap. Malware families are resampled with
  replacement, and benign packages are resampled independently.
- Harness check: R0 reproduces the shipped `rolling_scores.parquet` exactly (max
  |Δp| = 0.0 on 2025-09, identical thresholds).
- Known mixed groups, kept as in the shipped evaluation (both make the test harder,
  not easier): `ultralytics` (clean release in test-benign, compromised releases in
  malware training), `fpt-gui-lib` (clean release in benign training, compromised
  release in the 2025-09 fold).

## Decisions

### Step 0: baseline (R0)
R0 = shipped model (v4 features, monotone, grouped-CV thresholds). Best DEV rule at
>= 95% precision: soft gate @F0.5 / strict. DEV recall 78.4% [74.2, 82.6], precision
95.9% [91.7, 99.3], FPR 0.27%. Payload slice 84.6% (n=488), no payload 20.8% (n=53).
Recall@1%FPR 83.7%. Validation split recall 97.2%, precision 99.8%. **Incumbent.**

### Step 1: family-balanced weights (DROPPED, both variants)
- R1a 1/sqrt(n): best rule soft gate @F0.5/strict, DEV recall 78.2% [74.0, 82.1],
  precision 95.3%, vs R0 78.4%. -0.2 pt, a tie. Dropped (simpler model wins).
  Its ranking did improve (recall@1%FPR 83.7 -> 86.1%, @0.25% 76.7 -> 78.2%), but the
  in-distribution CV thresholds do not turn that into recall at >= 95% precision.
- R1b cap 20/n: DEV recall 77.3%, precision 95.9%. -1.1 pt. Dropped.

Declared before running Step 2: because R1a's gain is in ranking and Step 2 replaces
the thresholds, Step 2 tests both R2a = R0 + temporal thresholds and R2b = R0 +
temporal thresholds + 1/sqrt(n) weights, both against R0 by the same criterion.

### Step 2: forward-in-time thresholds (DROPPED, both variants)
- R2a temporal thresholds: best rule soft gate @0.5%/strict, DEV recall 74.9%
  [70.8, 79.0], precision 96.9%. -3.5 pt vs R0. Dropped.
- R2b temporal + 1/sqrt(n): best rule model @F0.5, DEV recall 77.5% [73.0, 81.8],
  precision 95.0%. -0.9 pt. Dropped.
- Why: the premise that CV thresholds sit too high for new families does not hold
  here. Holdout thresholds come out *higher* (strict 0.89-0.96 -> 0.87-0.99; F0.5
  0.58-0.73 -> 0.61-0.90). The binding constraint is benign false alarms, and on a
  ~1,000-package benign holdout the 0.1% strict cut is set by about one package. The
  model refit on the full month also scores higher than the holdout model that set the
  threshold. Incumbent stays R0.

### Step 4 (run on top of R0 while file features were extracted): behaviour-only second model (DROPPED)
Second LightGBM on 72 behaviour / flow / install / exfil / net / proc / dangerous-call
columns: no obf_* statistics, no package shape, no per-kloc densities.
- R4a rank average: best rule model @0.5% FPR, DEV recall 77.8% [74.0, 81.8],
  precision 95.3%. -0.6 pt, a tie. Dropped. Recall@1%FPR 83.0% (R0 83.7%).
- R4b max of Platt-calibrated: no rule reaches 95% DEV precision (best 94.9% at 75.4%).
  Dropped.
- Why: without the shape/obfuscation statistics the second model makes more benign false
  alarms on capability-heavy benign libraries. Averaging adds noise to the ranking
  instead of covering the diluted malware.

### Step 3: per-file model (R3c KEPT)
File-level LightGBM on 86 per-file features (`ml/file_features.py`, 423,154 files).
Multiple-instance labels: every file of a benign package is negative. In a malicious
package only its top-k files by the file_scan danger ranking (with any danger at all)
are positive, and its other files are left out. Test/docs/example paths are excluded.
Package aggregates are cross-fitted (5 grouped folds) for training rows.
- R3a aggregates as package features, k=1: best rule soft gate @1%/strict, DEV recall
  78.4% [73.8, 82.7], precision 96.6%. +0.0 pt. Dropped (tie; higher precision only).
- R3b aggregates as features, k=2: DEV recall 77.1%, precision 95.9%. Dropped.
- **R3c max(package model, file model) of Platt-calibrated scores, k=1: best rule
  model @F0.5, DEV recall 80.0% [76.0, 84.1], precision 95.2% [90.9, 98.7], FPR 0.33%.
  +1.7 pt vs R0. KEPT.** Payload slice 85.5% (R0 84.6%), no payload 30.2% (R0 20.8%).
  Validation split recall 98.5% (R0 97.2%), precision 99.8%.
- R3d max, k=2: DEV recall 79.9%, precision 95.6%. Tie with R3c; k=1 is simpler. Dropped.
- Caveats: the gain is modest, the CIs overlap R0's, and the chosen rule's precision
  (95.2%) sits close to the bar. As cross-fitted package features, the file scores add
  precision but not recall. As a separate vote (max), they recover diluted packages.

Next, declared now: Step 4 re-run on top of R3c (R4c rank average, R4d calibrated max
of the R3c score and the behaviour-only model).

### Step 6: hand inspection of DEV misses (no features added)
R3c misses 108 of 541 DEV-month malware (2025-07..12). The 20 lowest-scoring, distinct
families, one line each. Inspected with `ml/file_scan.py` and by reading the files:

| package (month, p) | why it was missed |
|---|---|
| napari-flowering-apple-tree-pixel-classification (07, .007) | napari plugin template, no code that runs or calls out. Nothing static to see |
| fireeye-main 2.0.0 (12, .011) | "hacking tool" CLI, plain setup.py; any harm is in what the tool does when run by the user |
| neptune-cli 0.0.1 (07, .013) | a *defensive* dependency-confusion stub that refuses to install. Label noise |
| fire-eye-bcs 2.4 (12, .016) | same family as fireeye-main, renamed |
| spykes 0.3.dev0 (08, .019) | a real scientific library. Reported version has no visible payload (re-upload or name takeover) |
| flashsimplelogger 0.1.0 (08, .020) | ~20-line logging wrapper, clean code. Payload-less probe or staged first version |
| realstarexx 1.0.2 (12, .025) | one `exec(code, ctx)` inside a template engine, the same shape as benign templating |
| wei516-ppa 0.1.2 (11, .030) | MCP weather-server demo. Harm (if any) is in tool descriptions, which are text, not code |
| wayspiritmcp-ppa 0.1.0 (11, .032) | same MCP-server family as wei516-ppa |
| enumeratiam 0.0.3 (08, .034) | empty package. The payload is its dependency `iamenumer` |
| totallysafe 2.0.0 (08, .039) | empty `__init__.py`, metadata-only setup.py. Placeholder probe |
| xenlib 0.1.0 (09, .060) | empty `__init__.py`, no setup.py. Placeholder |
| seclab-research-depconf-test 1.0 (07, .064) | dependency-confusion research probe, `return 1+1` |
| web3eth 7.13.0 (10, .065) | typosquat clone of web3.py (341 files). Payload hidden among thousands of real lines |
| crypo 0.0.1 (12, .071) | one short file with a long string but no call that uses it. Staged |
| python-tg-bot 22.5 (12, .071) | typosquat clone of python-telegram-bot (400+ files). Injected code indistinguishable |
| fet 0.0.0.1 (08, .074) | metadata-only setup.py, empty module. Placeholder |
| import-license-checker 0.1.0 (08, .078) | walks the tree, reads `.env` names and calls `requests.get`. Looks like a dev tool |
| loquru 0.7.3 (08, .093) | loguru typosquat. Payload encoded as a tab/space whitespace blob run through `types.FunctionType(compile(...))` |
| num2words 0.5.16 (07, .097) | compromised release. `_build.py` is a native binary saved with a .py suffix |

Patterns: 12 of 20 have **no payload in the code at all** (placeholders, dependency-confusion
probes, payload in a dependency, label noise). 4 are **large clones of real libraries**,
where the injected code reads like the library. 2 show a generalisable hiding trick
(binary bytes inside a `.py` file; a whitespace-encoded blob).

Before adding features for the two tricks, measured on the DEV months: they occur in
3 of the 108 misses (binary `.py`: 2, mixed tab/space run >= 120 chars: 1), 0 of the 433
hits, and 1 of 2,571 benign packages (`traffix`, a binary `.py`). Catching all 3 would be
+0.55 pt, below the 1-pt keep margin even in the best case, so per the protocol **no
features were added**. Recorded as a pattern for future work, not as features fitted to
three packages.

### Step 4 re-run on top of R3c (DROPPED)
- R4c R3c + behaviour-only, rank average: best rule model @0.5% FPR, DEV recall 78.0%
  [73.9, 81.9], precision 95.1%. -2.0 pt vs R3c. Dropped.
- R4d R3c + behaviour-only, calibrated max: no rule reaches 95% DEV precision. Dropped.

### Step 5: fine-tuned code encoder (SKIPPED)
No GPU (`torch.cuda.is_available()` is False). A fair test would fine-tune CodeBERTa
inside each monthly fold, plus cross-fitting, because one fine-tune on all data would
see 2026 families before the months that test them. That is at least 14 fine-tunes of an
84M-parameter model on ~420k files, far beyond the ~2 h CPU cap. Not run.

### Step 7: hyperparameters (declared before running)
Random search, 30 trials + the default, over `experiment.SEARCH_SPACE`, package model of
R3c only (the file model is fixed). The objective is the selection criterion itself.
Caveat declared in advance: picking the best of 31 trials on DEV and then judging it on
DEV is optimistic. The 1-pt margin is the only guard, and FINAL will show whether it held.

Result: 31 trials (`ml/reports/recall_tuning.csv`). Trial 0 (defaults) reproduces R3c
exactly (80.04%). Best: trial 30 {learning_rate 0.08, num_leaves 15, min_data_in_leaf 40,
feature_fraction 0.7, bagging_fraction 1.0, lambda_l2 1.0, min_gain_to_split 0.1}.
- **R7 = R3c + tuned: best rule model @0.5% FPR, DEV recall 81.1% [76.3, 85.4],
  precision 95.2% [91.2, 98.6], FPR 0.33%. +1.1 pt vs R3c. KEPT by the pre-declared
  margin.** Payload 86.9%, no payload 28.3%. Validation split recall 98.0%, precision 99.8%.
- Honest reading: this is the best of 31 trials on the same DEV months, and trial-to-trial
  spread is about ±1.5 pt, so +1.1 pt is within what selection alone produces. The rule
  says keep, and it is kept. FINAL is reported for both R3c and R7 so the difference can
  be judged.

### Step 8: fresher data (SKIPPED)
Refreshing DataDog/OSSF would change the FINAL months after the decisions were made, and
needs downloads that require the user's go-ahead. Left for a separate run.

## Locked
Decisions above are final as of this line. **Shipped configuration: R7** (v4 features +
monotone package model with tuned hyperparameters, max with the k=1 file model,
Platt-combined, decision rule: combined score >= its 0.5%-FPR out-of-fold threshold, no
capability gate). Only now are FINAL (2026 months + live) scores computed, for every
configuration, kept or dropped.
