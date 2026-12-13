# Baselines (generated, validation only)

feature_version `hand-v1`, 198 channels, 3168 features (time series subsampled to 16 steps). **test_scored: false**: the test split was NOT scored, only validation metrics exist in this results file (see the separate test table below). Recordings: train 5128, val 1081, test 926 (not scored here); seed 0. Date-grouped split; no participant independence is claimed.

## Main result (validation)

| model | selected | optimum on grid edge | iterations used | val accuracy | val macro-F1 |
|---|---|---|---|---|---|
| logreg | {'C': 1.0} | False | 206 | 0.873 | 0.865 |
| lda | {'shrinkage': 0.001} | True | n/a | 0.906 | 0.899 |

Hand-presence-only baseline: val accuracy 0.078, macro-F1 0.038.

Chance: majority class val accuracy 0.043; uniform 0.042.

## Channel ablations (validation)

Same protocol, hyper-parameter reselected on val for each subset.

| subset | channels | features | model | selected | grid edge | val accuracy | val macro-F1 |
|---|---|---|---|---|---|---|---|
| root_only | 6 | 96 | logreg | {'C': 100.0} | True | 0.472 | 0.504 |
| root_only | 6 | 96 | lda | {'shrinkage': 0.01} | False | 0.482 | 0.523 |
| rotations_only | 192 | 3072 | logreg | {'C': 0.01} | False | 0.820 | 0.818 |
| rotations_only | 192 | 3072 | lda | {'shrinkage': 0.01} | False | 0.869 | 0.866 |

## Test (scored once)

feature_version `hand-v1`, 198 channels. Source: `results_hand_v1/test_scored_*.json` (`grouped_cv --score-test`). Hyper-parameter chosen by 5-fold date-grouped CV over the 8 train+val dates (6209 recordings), refit on train+val, test scored once per model with no retuning. Date-grouped; no participant independence is claimed. Models not listed here were not test-scored.

| model | selected | CV macro-F1 (selected) | test accuracy | test macro-F1 | lowest-recall class | highest-recall class |
|---|---|---|---|---|---|---|
| gru | weight_decay=1e-05 | 0.925 | 0.922 | 0.918 | LeftClick (0.65) | LeftGrab (1.00) |
| logreg | C=0.01 | 0.891 | 0.888 | 0.876 | LeftClose (0.47) | LeftGrab (1.00) |

No bootstrap CI is computed for these runs.

### Per-class test recall

| class | gru | logreg |
|---|---|---|
| LeftClick | 0.65 | 0.86 |
| LeftClose | 0.74 | 0.47 |
| LeftGrab | 1.00 | 1.00 |
| LeftHome | 1.00 | 1.00 |
| LeftInfinity | 1.00 | 0.95 |
| LeftOpenPalm | 1.00 | 0.66 |
| LeftPush | 0.97 | 0.73 |
| LeftRotate | 1.00 | 0.94 |
| LeftPoint | 1.00 | 0.89 |
| LeftScroll | 1.00 | 1.00 |
| LeftBack | 1.00 | 1.00 |
| RightClick | 0.88 | 0.93 |
| RightClose | 0.91 | 0.77 |
| RightGrab | 1.00 | 0.91 |
| RightHome | 0.91 | 0.89 |
| RightInfinity | 0.93 | 0.80 |
| RightOpenPalm | 0.72 | 0.82 |
| RightPush | 0.96 | 0.93 |
| RightRotate | 0.98 | 0.98 |
| RightPoint | 0.97 | 0.93 |
| RightScroll | 0.89 | 0.97 |
| RightBack | 0.92 | 0.98 |
| Teleportation | 1.00 | 1.00 |
| Zoom | 0.74 | 0.74 |
