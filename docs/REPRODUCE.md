# Reproduce the hand-gesture results

How to rebuild the dataset, the baselines, the test scores and the exported model with `dataset_v2/`. A CPU is enough; the recorded deep baselines took about one hour.

## 1. Data

The recordings are not in git. They are public on Zenodo: DOI [10.5281/zenodo.8027807](https://doi.org/10.5281/zenodo.8027807), CC BY 4.0 (hand-gesture zip, about 18 GB, with a `meta` folder that holds the check file).

1. Download the zip, verify the checksum Zenodo lists, and keep the data outside this repository.
2. Unzip it and rebuild the session folders: `dataset_v2/manifest.csv` lists every recording with its session folder (`relative_path`). Recreate that layout under one root so that each `relative_path` resolves.
3. Leave out the 24 loose files in the zip root (`LeftBack.json` and so on, pseudo-session `(root)`).

**Use the Zenodo check file.** It marks those 24 loose files `false`; an earlier private copy marked them `true`, so older counts (7,182 included) differ from the committed manifest (7,158 included). An older session-grouped split was built with that copy, cannot be reproduced from the public data, and is retired.

## 2. Setup

Python 3.12, from the repository root:

```bash
python -m venv .venv                                   # then activate it
pip install -r dataset_v2/requirements.txt pytest      # exact pins, CPU build of PyTorch
export VRG_V2_RECORDINGS_ROOT=<recordings root>        # or --recordings-root
export VRG_V2_CHECK_FILE=<hand_gestures_filter.json from meta/>
```

`<outside-repo>` below is any directory outside the working tree.

## 3. Features and split

```bash
python -m dataset_v2.build_manifest
python -m dataset_v2.splits
python -m dataset_v2.loader --out <outside-repo>/vrgestures_v2.npz --workers 4      # hand-v1 features
```

Run `git diff` after the first two commands: `manifest.csv` and `splits.csv` should not change. If they do, the data or the root folder is wrong.

The split is grouped by recording date, parsed from the recording file name: 6 / 2 / 2 dates for train / validation / test, found by a deterministic seed search and recorded in `dataset_v2/splits_report.json`. The files carry no participant id, so participant independence is not claimed. The loader rejects 23 of the 7,158 recordings because a used hand has more than 50% invalid frames, which leaves 7,135.

## 4. Validation and cross-validation

```bash
python -m dataset_v2.baselines --npz <outside-repo>/vrgestures_v2.npz --out <outside-repo>/baselines.json
python -m dataset_v2.deep_baseline --npz <outside-repo>/vrgestures_v2.npz \
    --baselines-json <outside-repo>/baselines.json --out <outside-repo>/deep_baseline.json --seeds 0 1 2 --epochs 120
python -m dataset_v2.grouped_cv --npz <outside-repo>/vrgestures_v2.npz --model logreg --out <outside-repo>/cv_logreg.json
python -m dataset_v2.grouped_cv --npz <outside-repo>/vrgestures_v2.npz --model gru --out <outside-repo>/cv_gru.json
```

- Without `--score-test` these tools use train and validation only and write `test_scored: false`.
- Logistic regression searches C from 1e-3 to 1e2 (`max_iter` 5000). The GRU searches weight decay 0, 1e-6, 1e-5 and 1e-4 with a cap of 120 epochs.
- An optimum on the edge of the grid, an unconverged fit and a hit epoch cap are written to the results (`selected_on_grid_edge`, `n_iter_reached_max_iter`, `hit_epoch_cap_any_fold`).
- `deep_baseline` has no default output path. It stops if the npz hash differs from the one in the baselines file.
- `within_hand` metrics use the true hand group, so they are an upper bound. The headline is always the 24-class number.

## 5. Test scores

**The current test split is spent: each model was scored on it once.** Do not tune against it, and do not report a new model on it. A new model needs new, unseen recording dates. The recorded runs were:

```bash
python -m dataset_v2.grouped_cv --npz <outside-repo>/vrgestures_v2.npz --model logreg --out <outside-repo>/final_logreg.json --score-test
python -m dataset_v2.grouped_cv --npz <outside-repo>/vrgestures_v2.npz --model gru --out <outside-repo>/final_gru.json --score-test
```

Each picks its setting by cross-validation over the 8 train and validation dates, refits on them, and scores the 2 test dates. Results: `dataset_v2/results_hand_v1/test_scored_logreg.json` and `test_scored_gru.json`.

## 6. Final fit and ONNX export

```bash
python -m dataset_v2.final_fit --npz <outside-repo>/vrgestures_v2.npz --out <outside-repo>/models
python -m dataset_v2.export_onnx --model-dir <outside-repo>/models --npz <outside-repo>/vrgestures_v2.npz
```

The fit uses train and validation only. The model's interface and hashes are in [contracts/hand-v1-model.md](contracts/hand-v1-model.md).

## 7. Tests

```bash
python -m pytest -q dataset_v2
npm ci --prefix parity
python -m pytest -q parity          # Python against JavaScript; needs Node (set VRG_NODE if it is not on PATH)
node --test webxr/tests/
```

All of these use synthetic data. [parity/README.md](../parity/README.md) describes the optional checks on real recordings and on the real model.

## Related

- [evaluation/hand-v1-baselines.md](evaluation/hand-v1-baselines.md): results, protocol and caveats.
- [evaluation/paper-comparison.md](evaluation/paper-comparison.md): the comparison with the paper and its commands.
- If you add mirror augmentation, swap the Left and Right labels (`dataset_v2/classes.py`).
