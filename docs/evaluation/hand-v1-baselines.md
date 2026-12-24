# hand-v1 baselines (validation and CV, plus one test scoring of logreg and GRU)

Contract: `docs/contracts/hand-track-input.md`. Results are in `dataset_v2/baselines_results.json`, `dataset_v2/deep_baseline_results.json` and `dataset_v2/results_hand_v1/` (rendered summary: `dataset_v2/BASELINES.md`). Every JSON has `feature_version: hand-v1`; all are `test_scored: false` except `results_hand_v1/test_scored_logreg.json` and `test_scored_gru.json` (see Test results).

**The val and CV numbers below are not test numbers.** After the owner froze `hand-v1`, the test split was scored once each for logreg and GRU (section "Test results"). LDA and CNN were not test-scored.

These numbers **supersede** the earlier 150-channel runs (logreg about 0.48, GRU about 0.43 val macro-F1). Those features were in effect HMD-relative root plus hand presence: local joint positions were almost all zero in that export. The improvement to about 0.87 to 0.90 comes from the joint rotations in `hand-v1`; see the ablations.

## Protocol

- Split: date-grouped, 6 / 2 / 2 dates (train / val / test), seed 19. In the npz used: train 5128, val 1081, test 926 (not scored). Grouped CV (5 folds) over the 8 train+val dates, 6209 recordings. No participant independence is claimed.
- Metric: 24-way macro-F1 on val; floors: hand-presence-only 0.038, uniform chance 0.042.
- Models: logreg (C grid 0.001 to 100, `max_iter` 5000), LDA (shrinkage grid), GRU and CNN (`deep_baseline --seeds 0 1 2`, epoch cap 120), `grouped_cv` for logreg and GRU.
- Checks: `selected_on_grid_edge`, logreg `n_iter_reached`, `hit_epoch_cap`, `feature_version`.

## Protocol change (recorded 2026-12-13)

The GRU settings were **changed after seeing validation and CV results** from the earlier (pre-`hand-v1`, 150-channel) runs, so they are not a pre-registered choice:

| Setting | Before | Now |
|---|---|---|
| GRU `weight_decay` grid (`grouped_cv.GRU_GRID`) | (1e-5, 1e-4, 1e-3) | (0, 1e-6, 1e-5, 1e-4): extended below 1e-5, 1e-3 dropped |
| GRU epoch cap | 60 | 120 (`DEFAULT_GRU_EPOCHS`) |

- Reason (from the working notes, not separately confirmed): earlier GRU selections sat at the edge of the grid / the epoch cap. No separate written decision exists.
- Consequence: the GRU numbers use the widened grid, chosen with the same data. Selection is on CV over train+val only, never on test, but the grid design was influenced by validation results.
- The original plan said `--epochs 60`; the runs used **120** for `deep_baseline` and `grouped_cv` (see the command in each JSON `provenance`).

## Results (validation, hand-v1, 198 channels)

| Run | val macro-F1 | val accuracy | notes |
|---|---|---|---|
| chance (uniform) | 0.042 | 0.042 | majority-class accuracy 0.043 |
| hand-presence only | 0.038 | 0.078 | |
| logreg, all channels | 0.865 | 0.873 | C=1.0, not on grid edge, 206 iterations (cap 5000) |
| LDA, all channels | 0.899 | 0.906 | shrinkage 0.001 = **grid edge**, true optimum may be lower; single seed |
| GRU, all channels (3 seeds) | 0.897 +/- 0.004 | n/a | selected epochs 94, 93, 113; cap not hit |
| CNN, all channels (3 seeds) | 0.865 +/- 0.002 | n/a | **hit the epoch cap** (seed 0 selected epoch 120), so it may be under-trained |

Exact values are in the JSONs (`mean_std` in `deep_baseline_results.json`). The `git_commit` in `deep_baseline_results.json` and `results_hand_v1/deep_gru_*.json` is an ID from before the repository history was rewritten, so it does not resolve here.

### Grouped CV over 8 dates (mean macro-F1 of 5 date-grouped folds)

| Candidate | all channels | rotations only | root only |
|---|---|---|---|
| logreg (selected C) | 0.891 (C=0.01) | 0.857 (C=0.01) | 0.469 (C=1.0) |
| GRU (selected weight_decay) | 0.925 (1e-5) | not run | not run |

- logreg all-channel CV by C: 0.872 (0.001), 0.891 (0.01), 0.888 (0.1), 0.882 (1), 0.885 (10), 0.881 (100). Not on the grid edge, no non-convergence.
- GRU CV by weight_decay: 0.924 (0), 0.921 (1e-6), 0.925 (1e-5), 0.922 (1e-4). Selected 1e-5 is not on the edge; the differences are small. No fold hit the epoch cap (fold epochs 94, 105, 112, 73, 56; refit 94). CV picks the best epoch on the held-out fold, so CV scores are optimistic, equally for all candidates.

### Channel ablations (validation macro-F1)

| Subset | logreg | LDA | GRU (3 seeds) | notes |
|---|---|---|---|---|
| all (198 ch) | 0.865 | 0.899 | 0.897 +/- 0.004 | |
| rotations only (192 ch) | 0.818 | 0.866 | 0.881 +/- 0.006 | |
| root only (6 ch) | 0.504 | 0.523 | 0.515 +/- 0.031 | logreg selected C=100 = grid edge |

Joint rotations carry almost all the signal: rotations alone reach 0.82 to 0.88, root alone about 0.5, and adding root to rotations adds roughly 0.02 to 0.05. Root-only is far above the 0.038 presence floor, so root motion has real signal, but it is not the source of the jump over the old 150-channel numbers.

Not run: per-class F1, and the feature variants with a world-axes root or with forward-kinematics joint positions.

## Test results (scored once, hand-v1 frozen)

Protocol: features frozen (`hand-v1`, 198 channels). Each model came from `grouped_cv --score-test`: hyper-parameter chosen by 5-fold date-grouped CV over the 8 train+val dates (6209 recordings), refit on train+val, test scored once, no retuning afterwards. Source: `dataset_v2/results_hand_v1/test_scored_logreg.json` and `test_scored_gru.json`; rendered in `dataset_v2/BASELINES.md` ("Test (scored once)").

| Model | selected | CV macro-F1 | test accuracy | test macro-F1 |
|---|---|---|---|---|
| logreg | C=0.01 | 0.891 | 0.888 | 0.876 |
| GRU | weight_decay=1e-5, refit 94 epochs | 0.925 | 0.922 | 0.918 |

(Exact: logreg 0.8877 / 0.8760; GRU 0.9222 / 0.9176.)

- Per-class test recall, weakest classes: logreg LeftClose 0.47, LeftOpenPalm 0.66, LeftPush 0.73, Zoom 0.74; GRU LeftClick 0.65, RightOpenPalm 0.73, LeftClose 0.74, Zoom 0.74. Five (logreg) and ten (GRU) classes have recall 1.00. Full table in `BASELINES.md`.
- Test is 2 dates / 926 recordings, so per-class recalls rest on a few dozen recordings each (a single recording moves a class by several points).
- No bootstrap CI: the JSONs contain none, and none was computed. Do not rank logreg vs GRU on a 0.03 gap from one 2-date test split.

## Shipped model (hand-v1-gru-r1)

Contract, hashes and client status: [`../contracts/hand-v1-model.md`](../contracts/hand-v1-model.md).

- The shipped artifact is a refit of the scored GRU recipe (weight decay 1e-5, 94 epochs, seed 0) on train+val only.
- **No new test scoring was done.** The test numbers above (0.9222 / 0.9176) are the scored run's; they were not recomputed for the artifact, and nothing was retuned after seeing them.
- The identity check (comparing the artifact's test predictions with the scored run) was **not performed**: the sidecar records `performed: false`. So the artifact's own test accuracy is not measured.
- Re-evaluated on train+val only: ONNX vs PyTorch numerics (max abs logit diff 1.4e-5, 0 argmax disagreements) and class-order sanity. These are not accuracy estimates.

## Caveats

- Date-grouped, not participant-grouped: no participant id exists, so a person recorded on several dates can sit in train and val. No claim of participant independence.
- Val is 2 dates and CV uses 8 dates: wide uncertainty, and fold scores vary (logreg 0.84 to 0.92 across folds).
- LDA beating logreg and GRU with its shrinkage at the grid edge is a flag, not a ranking; no CIs were computed on val.
- The CNN hit the epoch cap; the GRU, rotations-only and root-only GRU runs did not.
- GRU grid and epoch settings were adjusted after seeing earlier validation results (above).
- Only the "Test results" section holds test numbers, and only for logreg and GRU. The val/CV numbers above must not be cited as test performance.
- Test caveats: date-grouped, no participant independence (a person may appear in train and test); test is only 2 dates / 926 recordings; the GRU grid and epoch cap were changed after seeing validation results (Protocol change), so the GRU test score is not a pre-registered result; LDA and CNN were not test-scored, and LDA had the best val macro-F1, so its test performance is unknown.

Note on `deep_baseline --channels`: the logreg refit is only produced with `--score-test`, which channel ablations refuse, so no all-channel C is reused on a subset. Subset logreg numbers come from `baselines` ablations and `grouped_cv --channels`, which reselect C.
