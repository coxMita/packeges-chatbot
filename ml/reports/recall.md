# Recall on never-seen malware families

Monthly retraining; new-family malware vs ~1,100 test-split benign per month (~12:1). DEV = 2025-07..12 (choose), FINAL = 2026-01..08 + 247 live PyPI packages (report). Each config is scored with the rule chosen for it on DEV. FINAL was computed only after every decision was logged in [`recall_decisions.md`](recall_decisions.md). 95% CIs: family-cluster bootstrap, 1,000 draws. FPR in %. Recall@1%FPR cuts each month at its own benign 1% (a ranking measure, no fitted threshold).

| config | DEV rule | DEV recall | DEV precision | DEV FPR | FINAL recall | FINAL precision | FINAL FPR | FINAL recall@1%FPR | live malware |
|---|---|---|---|---|---|---|---|---|---|
| R0 shipped (v4 + monotone, CV thresholds) | soft gate @F0.5 / strict | 78.4 [74.2, 82.6] | 95.9 [91.7, 99.3] | 0.27 [0.0, 0.6] | 69.6 [63.8, 76.0] | 94.6 [89.1, 98.8] | 0.26 [0.1, 0.6] | 74.7 | 7/27 (1/220 benign) |
| R1a family weights 1/sqrt(n) | soft gate @F0.5 / strict | 78.2 [74.0, 82.1] | 95.3 [90.4, 99.1] | 0.32 [0.1, 0.7] | 71.5 [65.4, 77.6] | 92.2 [86.0, 97.9] | 0.40 [0.1, 0.7] | 76.6 | 7/27 (4/220 benign) |
| R1b family weights capped at 20 | soft gate @F0.5 / strict | 77.3 [73.3, 81.1] | 95.9 [91.6, 99.3] | 0.27 [0.0, 0.6] | 70.3 [64.3, 76.9] | 93.1 [87.0, 98.2] | 0.34 [0.1, 0.7] | 76.2 | 7/27 (3/220 benign) |
| R2a forward-in-time thresholds | soft gate @0.5% / strict | 74.9 [70.8, 79.0] | 96.9 [92.9, 99.8] | 0.20 [0.0, 0.5] | 67.4 [61.2, 73.4] | 97.0 [92.1, 100.0] | 0.14 [0.0, 0.4] | 74.7 | 6/27 (1/220 benign) |
| R2b forward-in-time thresholds + 1/sqrt(n) weights | model @F0.5 | 77.4 [73.0, 81.8] | 95.0 [90.8, 98.6] | 0.33 [0.1, 0.7] | 70.1 [64.2, 76.7] | 88.4 [82.3, 94.1] | 0.60 [0.3, 1.0] | 76.4 | 8/27 (5/220 benign) |
| R3a file-model features, k=1 | soft gate @1% / strict | 78.4 [73.8, 82.7] | 96.6 [92.9, 99.2] | 0.23 [0.0, 0.5] | 72.6 [66.5, 78.5] | 95.9 [91.3, 99.3] | 0.20 [0.0, 0.5] | 79.9 | 7/27 (3/220 benign) |
| R3b file-model features, k=2 | soft gate @1% / strict | 77.1 [72.4, 81.6] | 95.9 [92.0, 99.0] | 0.27 [0.1, 0.6] | 73.4 [67.3, 79.1] | 94.6 [89.7, 98.7] | 0.27 [0.1, 0.5] | 78.1 | 8/27 (3/220 benign) |
| R3c max(package, file model), k=1 | model @F0.5 | 80.0 [76.0, 84.1] | 95.2 [90.9, 98.7] | 0.33 [0.1, 0.6] | 73.8 [67.6, 79.7] | 94.9 [89.3, 99.5] | 0.26 [0.0, 0.6] | 76.6 | 7/27 (6/220 benign) |
| R3d max(package, file model), k=2 | soft gate @0.5% / strict | 79.9 [75.9, 83.8] | 95.6 [91.3, 99.3] | 0.30 [0.0, 0.6] | 72.7 [66.6, 78.7] | 95.4 [90.7, 99.4] | 0.23 [0.0, 0.5] | 76.7 | 6/27 (1/220 benign) |
| R4a + behaviour-only model, rank average | model @0.5% FPR | 77.8 [74.0, 81.8] | 95.2 [91.0, 99.1] | 0.32 [0.1, 0.6] | 71.9 [65.9, 77.7] | 93.9 [87.9, 98.9] | 0.31 [0.1, 0.6] | 80.9 | 6/27 (3/220 benign) |
| R4b + behaviour-only model, max of calibrated | none reaches 95% | - | - | - | 69.4 [63.5, 76.0] | 92.0 [85.4, 97.9] | 0.40 [0.1, 0.7] | 76.2 | 6/27 (1/220 benign) |
| R4c R3c + behaviour-only model, rank average | model @0.5% FPR | 78.0 [73.9, 81.9] | 95.0 [90.6, 99.1] | 0.33 [0.1, 0.7] | 73.3 [67.3, 79.1] | 94.8 [89.5, 99.3] | 0.26 [0.0, 0.6] | 81.4 | 6/27 (4/220 benign) |
| R4d R3c + behaviour-only model, max of calibrated | none reaches 95% | - | - | - | 71.0 [64.9, 77.2] | 92.7 [86.6, 98.2] | 0.36 [0.1, 0.7] | 80.9 | 6/27 (3/220 benign) |
| R7 R3c + tuned hyperparameters | model @0.5% FPR | 81.1 [76.3, 85.4] | 95.2 [91.2, 98.6] | 0.33 [0.1, 0.6] | 74.5 [68.5, 80.1] | 94.9 [90.1, 98.7] | 0.26 [0.1, 0.5] | 79.5 | 6/27 (3/220 benign) |

## FINAL by slice

| config | recall | has a payload | payload-less | precision |
|---|---|---|---|---|
| R0 shipped (v4 + monotone, CV thresholds) | 69.6 | 73.9 (n=537) | 10.3 (n=39) | 94.6 |
| R7 R3c + tuned hyperparameters | 74.5 | 78.8 (n=537) | 15.4 (n=39) | 94.9 |
