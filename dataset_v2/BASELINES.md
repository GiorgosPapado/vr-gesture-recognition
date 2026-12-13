# Baselines (generated, validation only)

feature_version `hand-v1`, 198 channels, 3168 features (time series subsampled to 16 steps). **test_scored: false**: the test split was NOT scored, only validation metrics exist. Recordings: train 5128, val 1081, test 926 (not scored); seed 0. Date-grouped split; no participant independence is claimed.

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
