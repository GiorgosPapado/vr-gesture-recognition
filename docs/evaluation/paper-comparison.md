# Comparison with the VRGestures paper benchmark (5 right-hand gestures)

Experiment, not a baseline of the default pipeline. Code: `dataset_v2/paper_comparison.py` (tests:
`dataset_v2/tests/test_paper_comparison.py`). Results: `dataset_v2/results_hand_v1/paper_comparison/*.json`
(commands redacted). Nothing here touches the frozen `hand-v1` builder or the shipped model.

Task: 5-way classification of RightInfinity, RightScroll, RightBack, RightGrab, RightPoint (paper Table 8, hand
benchmark). Data: the 1,455 recordings of these classes that are in the hand-v1 npz and in the train+val part of
`splits.csv` (8 recording dates). **The test split is spent and was never read by any run below.**

## Feature sets

- **A, hand-v1** (frozen contract): joint rotations + HMD-relative root, 64 steps, 198 channels (the left block is
  all zero for these classes).
- **B, paper-style positions**: from the v2 JSON, right hand only: `right_hand_global.pos` (hand root xyz, world
  space, not HMD-relative) and the 24 `right_hand[t].pos` joint positions (75 channels); frame 0 subtracted from
  every channel; linear interpolation to 180 steps. Orientations and HMD are not used. No dropout handling.
  Frame-0 subtraction is applied before the interpolation (the paper does not state the order).
- **Constant channels in B (measured, 1,455 recordings):** all 72 joint-position channels are exactly 0 after frame 0
  subtraction (max abs 0.0). The raw joint `pos` never changes within a recording and is identical between
  recordings (max abs difference 0.0): it is a constant bind-pose table. So feature set B is **effectively the 3 root
  channels** (the other 72 carry nothing). No recording has an all-zero frame-0 root. Details:
  `constant_channels.json`. (The paper's .bin data may have stored joint positions differently; unknown.)

## Protocols

- **Date-grouped CV** (the repo's protocol): outer 5-fold over the 8 dates (whole dates per fold,
  `grouped_cv.grouped_folds`); logreg picks C by inner date-grouped 3-fold CV inside each outer training part
  (nested). Reported: mean and std over the 5 outer folds.
- **Random 70/30 (paper-like, NOT comparable with the repo's headline numbers):** stratified random sample-level
  split of the same pool, seeds 0..N-1; hyper-parameters chosen only inside the 70 (logreg: stratified 5-fold CV);
  scored on the 30. Recordings from the same session land on both sides (same-session leakage). Reported: mean and
  std over split seeds.
- **GRU**: the repo GRU (`deep_baseline.train_one`), fixed a-priori hyper-parameters (weight decay 1e-5, 40 epochs,
  last-epoch weights, no selection), so no selection can leak; 3 seeds per split, seed-averaged before mean/std.
  A is fed the 64-step hand-v1 tensor, B the 180-step tensor.

## Results (accuracy / macro-F1, mean +- std)

| Features | Model | Date-grouped 5-fold CV (5 folds) | Random 70/30 (n splits) |
|---|---|---|---|
| A hand-v1 | logistic regression | 0.974 +- 0.013 / 0.975 +- 0.013 | 0.992 +- 0.005 / 0.992 +- 0.005 (10) |
| A hand-v1 | GRU | 0.971 +- 0.013 / 0.971 +- 0.013 | 0.994 +- 0.002 / 0.994 +- 0.002 (3) |
| B paper positions | logistic regression | 0.571 +- 0.071 / 0.563 +- 0.057 | 0.605 +- 0.022 / 0.601 +- 0.019 (10) |
| B paper positions | GRU | 0.538 +- 0.052 / 0.490 +- 0.044 | 0.559 +- 0.021 / 0.518 +- 0.030 (3) |
| B paper positions | sktime Rocket | not run | 0.733 +- 0.017 / 0.727 +- 0.017 (5) |
| B paper positions | sktime Catch22 | not run | 0.727 +- 0.019 / 0.717 +- 0.023 (5) |

Paper (Table 8, 5 right-hand classes, positions only, 70/30 split with 5-fold CV): Catch22 0.753, Rocket 0.692,
IndividualTDE 0.559, KNN 0.368. IndividualTDE and KNN were not re-run.

sktime check (feature set B, 72 all-zero channels dropped, 75 -> 3 channels; default `RocketClassifier(num_kernels=10000)`
and `Catch22Classifier`): Rocket 0.733 and Catch22 0.727 on random 70/30 splits, against the paper's 0.692 and 0.753.
The paper's numbers are **roughly reproduced** (within about 4 points, in opposite directions for the two models), so
feature set B and the random-split protocol are a fair stand-in for the paper's setting. sktime 1.3.0, numba,
pycatch22 and scikit-learn 1.9.1 were installed in a separate throw-away virtual environment; the project venv, its
pins and `requirements.*` are unchanged (the sktime runs used scikit-learn 1.9.1, not the pinned 1.10.0).

## What this says

1. **Protocol effect (same features, same model).** Random sample-level splitting inflates accuracy relative to date
   grouping: logreg A 0.974 -> 0.992 (+1.8 points), logreg B 0.571 -> 0.605 (+3.4 points), GRU A 0.971 -> 0.994,
   GRU B 0.538 -> 0.559. The effect is real but modest here; it is largest where there is room (B). The two
   protocols also differ in training size (about 80% of the dates vs 70% of the samples), so the gap is not purely
   leakage.
2. **Features, not protocol, explain most of the gap to the paper.** On the same 5 classes the position-only
   features reach 0.57-0.61 with linear / GRU models and 0.73 with Rocket / Catch22 (the paper's setting), whereas
   hand-v1 (joint rotations + HMD-relative root) reaches about 0.97 under the stricter date-grouped protocol, with a
   plain logistic regression. Since all joint positions are constant (a bind pose), the paper's position-only
   features can only see the hand-root trajectory; the gesture shape lives in the joint rotations, which the paper
   did not use. Using orientations is the main improvement this repo can claim over the paper's hand benchmark, on
   this 5-class subset.
3. **Classifier choice matters for B but not for A.** Linear / GRU on the 3-channel root trajectory are 12-17 points
   below Rocket / Catch22; on A every model is within about 0.5 points of the others.

## Caveats (read before quoting any number)

- **Not a like-for-like reproduction.** The v2 JSON set may differ from the paper's .bin data (version, cleaning,
  recording count; the paper's 5-class subset size is not known here). How the paper drew its 70/30 split is not
  stated; a random sample-level split is assumed. Classifiers differ (logreg and GRU here; sktime Rocket / Catch22
  with default settings, not the paper's tuned setup). Interpolation, order of frame-0 subtraction and the exact
  position fields are my reading of the paper.
- **Date grouping is not participant grouping.** There is no participant id in the v2 files; dates may share
  participants, so even the grouped numbers can be optimistic about new users.
- **Few dates.** The CV pool has 8 dates (1,455 recordings); fold std reflects
  date-to-date variation (+-0.013 on A, +-0.05-0.07 on B) with only 5 folds. Random-split std reflects the split seed
  only and is much smaller than the true uncertainty about new sessions.
- **The random-split numbers are NOT comparable with the repo's headline numbers** (24-class, date-grouped test
  accuracy 0.888 logreg, 0.922 GRU) and must not be quoted next to them. The 5-class numbers are also not comparable
  with the 24-class ones.
- The grouped logreg row selects C inside each training part, but fold assignment used one seed (0). GRU: only 3
  seeds, 3 random splits (cost); weight decay and epochs were fixed in advance, not tuned for this subset.
- The paper's controller benchmark cannot be reproduced: the v2 files contain no controller data (schema audit).

## Reproduce

```
python -m dataset_v2.paper_comparison --npz <dir>/vrgestures_v2.npz --recordings-root <root> --cache <dir>/paper_cache.npz \
    --out-dir dataset_v2/results_hand_v1/paper_comparison --models logreg
python -m dataset_v2.paper_comparison --cache <dir>/paper_cache.npz --out-dir dataset_v2/results_hand_v1/paper_comparison \
    --models gru --gru-random-splits 3 --feature-sets A_hand_v1          # and B_paper_positions (two files)
python -m dataset_v2.paper_comparison --cache <dir>/paper_cache.npz --out-dir dataset_v2/results_hand_v1/paper_comparison \
    --models sktime --random-splits 5                                    # in an environment with sktime + pycatch22
```
