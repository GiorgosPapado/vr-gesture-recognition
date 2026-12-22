# Training handover: VR gesture recognition

Written 2026-12-12, updated for the pre-training fixes (`docs/PRE_TRAINING_FIXES.md`). **State: baselines only, no final model.** Older numbers (logistic regression 0.397, GRU 0.409 on a session-grouped split) came from a split that is now retired; baselines are re-run on the date-grouped split (see below) and only those numbers should be compared. The ONNX files in this repo are of unknown provenance (`MODELS.md`).

CPU is enough; the recorded deep baselines took about 1 hour.

## Data

Recordings are **not in git** and are never committed. The data is public on Zenodo: DOI 10.5281/zenodo.8027807, licence CC BY 4.0 (hand-gesture dataset zip, about 18 GB, with the `meta` check file). Download it, verify the checksum Zenodo lists, and keep it outside the repo.

1. Unzip the recordings and rebuild the session folders. `dataset_v2/manifest.csv` lists every included recording with its session folder (`relative_path`); recreate that folder layout under one root so each `relative_path` resolves. The 24 loose files that sit directly in the zip root (`LeftBack.json` etc., pseudo-session `(root)`) are not used.
2. Point the tools at it:
   - `VRG_V2_RECORDINGS_ROOT=<recordings root>`
   - `VRG_V2_CHECK_FILE=<path to hand_gestures_filter.json from meta/>`

**Check-file difference.** The Zenodo check file marks the 24 loose root files `False`; an earlier private copy had them `True`. The `(root)` pseudo-session is therefore dropped, and the earlier committed split could not be reproduced from the public data. Use the Zenodo check file as the reference.

## Split

The split is **date-grouped**: all recordings of one recording date (parsed from the session folder name) are in one of train/val/test, found by a deterministic seed search; the seed and grouping key are in `dataset_v2/splits_report.json`. Recordings carry no participant id, so participant independence is not claimed; say "date-grouped" in every result. The old session-grouped test split is **spent** (the earlier baselines scored it): do not report numbers from it. Do model selection with date-grouped CV over train+val (`dataset_v2.grouped_cv`), and score the test split once at the end (`--score-test`, logged).

## Setup and reproduce

```bash
git clone https://github.com/GiorgosPapado/vr-gesture-recognition.git
cd vr-gesture-recognition && git checkout <branch>
python -m venv .venv
.venv/Scripts/python -m pip install -r dataset_v2/requirements.txt   # exact pins; torch CPU: see the file
export VRG_V2_RECORDINGS_ROOT=<recordings root>
export VRG_V2_CHECK_FILE=<check json from meta/>
python -m dataset_v2.build_manifest
python -m dataset_v2.splits
python -m dataset_v2.loader --out <outside-repo>/vrgestures_v2.npz --workers 4
python -m dataset_v2.baselines --npz <outside-repo>/vrgestures_v2.npz --out <outside-repo>/baselines.json
python -m dataset_v2.deep_baseline --npz <outside-repo>/vrgestures_v2.npz \
    --baselines-json <outside-repo>/baselines.json --out <outside-repo>/deep_baseline.json --seeds 0 1 2 --epochs 120
python -m dataset_v2.grouped_cv --npz <outside-repo>/vrgestures_v2.npz --model logreg --out <outside-repo>/cv_logreg.json
python -m dataset_v2.grouped_cv --npz <outside-repo>/vrgestures_v2.npz --model gru --out <outside-repo>/cv_gru.json   # --epochs = GRU epoch cap, default 120; grid weight_decay 0, 1e-6, 1e-5, 1e-4
# Final scoring: read cv_gru.json -> selected.weight_decay, gru.refit_epochs (check selected_on_grid_edge and
# gru.hit_epoch_cap_any_fold), then ONCE: deep_baseline with those settings and --score-test
python -m dataset_v2.deep_baseline --npz <outside-repo>/vrgestures_v2.npz --baselines-json <outside-repo>/baselines.json \
    --models gru --weight-decay <selected> --epochs <refit_epochs> --seeds 0 1 2 3 4 --out <outside-repo>/final_gru.json --score-test
# ONCE, at the very end (fresh test set, never for model selection): add --score-test to baselines,
# deep_baseline (and grouped_cv); each logs "SCORE-TEST" and records test_scored: true
```

Logistic regression grid: C 1e-3..1e2, max_iter 5000; the results report `selected_on_grid_edge` and the iterations used, so an optimum on the grid edge or an unconverged fit is visible, not hidden. The GRU CV result records the CV-chosen epoch per fold and `hit_epoch_cap_any_fold`.

Without `--score-test` the tools use train and val only, write `test_scored: false` and no test metrics. Model selection goes through `grouped_cv`; the test split is scored once, at the end, with the flag. `deep_baseline` needs `baselines.json` to hold the npz hash (written by `dataset_v2.baselines`) and refuses a baselines json without one.

Run `git diff` after `build_manifest` and `splits`: `manifest.csv` and `splits.csv` should be unchanged against the committed ones. If they changed, the data or the root folder is wrong. `deep_baseline` has no default output path and stops if the npz hash or the logreg refit differs from the baselines json. Results report 24-way and within-hand accuracy / macro-F1. Within-hand is an **oracle** metric: it restricts the prediction to the classes of the TRUE hand group (uses the label, an upper bound). Hand presence is observable at serving time, so the results also give a `predicted_group` variant (group taken from the model's own 24-way argmax); report the 24-way number as the headline. Bootstrap CIs are over test dates and all seeds; the test split has only a few dates, so they are very wide.

## Toward a final model (not done)

1. Improve on the baselines using train and validation only (augmentation, tuning, ROCKET or other classical classifiers from `training/research-report.md`). A mirror augmentation must swap Left/Right class labels (`dataset_v2/classes.py`).
2. Add saving and ONNX export to the training script (`deep_baseline.py` is a benchmark), with a model card and a row in `MODELS.md`.
3. Check the export against the client preprocessing: Unity, the bridge and WebXR do not preprocess identically (`parity/`).
