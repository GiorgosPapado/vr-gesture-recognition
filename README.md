# vr-gesture-recognition

Real-time VR gesture recognition: train a model in Python, export it to ONNX, and run it in Unity (C#/ML.NET) or in the browser (WebXR/JavaScript). The legacy clients use a controller trajectory; the current Python pipeline and the shipped model (`hand-v1-gru-r1`) use hand tracking (see "Results" and "Shipped model").

> Builds on [VRGestures](https://doi.org/10.1007/978-3-031-50075-6_26) (Papadopoulos, Doumanoglou, Zarpalas, CGI 2023). On the same 5 right-hand gestures, the paper reports up to 75.3% accuracy; joint-rotation features here reach about 97% (date-grouped cross-validation). The setups differ, so this is indicative only. [Details](#comparison-with-the-paper).

<p align="center">
  <img src="docs/images/headset.jpg" alt="Georgios wearing a VR headset, hand raised to make a gesture" height="260">
  <img src="docs/images/gesture-trails.jpg" alt="Eight in-VR views of hand-drawn gesture trails: S, e, D, infinity, M, greater-than, C and L" height="260">
</p>
<p align="center"><em>Figures from the <a href="https://doi.org/10.1007/978-3-031-50075-6_26">VRGestures paper</a> (CGI 2023).</em></p>
<p align="center"><sub>Figures are from G. Papadopoulos, A. Doumanoglou, D. Zarpalas, "VRGestures: Controller and Hand Gesture Datasets for Virtual Reality", CGI 2023, DOI <a href="https://doi.org/10.1007/978-3-031-50075-6_26">10.1007/978-3-031-50075-6_26</a>, and are reproduced here by the paper's author. The repository's MIT licence does not apply to these figures; see the paper/publisher for reuse terms.</sub></p>

## Repository layout

```
unity/      Unity package (VRGestures update.unitypackage), C# scripts, gesture legend prefab
webxr/      browser version: gesture_engine.js, index.html, webxr_vr_paint.html, example data
training/   Hydra + Nevergrad hyperparameter search and sktime benchmarks (components/, research-report.md)
unity-webxr-bridge/  Unity-to-WebXR bridge samples: ML.NET/ONNX inference script, JS gesture engine, JS integration page, example data and ONNX models
dataset_v2/ hand-gesture dataset tooling, baselines, hand-v1 features, final fit and ONNX export (code and metadata only)
docs/       contracts, evaluation write-ups, plans
```

## Quick start

### Unity
1. Import `unity/VRGestures update.unitypackage` into your project.
2. Add `VRControllerGestureInput` to your controller object and copy the ONNX model `unity/vr-controller-gestrec-ext-wneg.onnx` to `Assets/StreamingAssets/gestures/` (the inference component loads it from there; the file name and an optional absolute path override are serialized fields on `MLNETVRControllerGestureInference`).
3. The Unity version, XR plugin requirements and ML.NET/ONNX runtime package versions are not recorded in this repository yet.

### WebXR / browser
```bash
cd webxr
npx light-server -s . -p 8080
```
Open http://localhost:8080/ in a WebXR-capable browser (three.js and ONNX Runtime Web load from a CDN, so it needs internet access). (`npx` ships with npm; no separate install needed.)

### Training
Run from `training/components/ml/src` (Hydra configs live in `conf/`).

**Python version:** the training requirements (numpy 1.22, sktime 0.15.1, ...) are pinned for Python 3.10 only; use a Python 3.10 environment. Other Python versions were not tested for training (the pins, e.g. numpy 1.22 and tensorflow 2.11, predate newer interpreters); CI only runs the CPU `dataset_v2` tests and lint. The `dataset_v2` tools are separate and have their own pins (`dataset_v2/requirements.txt`).

Nevergrad is pinned to a git commit in `training/components/ml/training-pins.txt` because a release was not verified compatible with the patched sweeper (see the comment there).

Install dependencies, including the vendored Nevergrad sweeper (an edited copy of the PyPI archive, patched for numpy/nevergrad version incompatibilities):
```bash
cd training/components/ml
pip install -r training-pins.txt
pip install deps/hydra-nevergrad-sweeper-1.2.0.tar
```

Machine-specific settings come from `conf/environment/local.yaml`, overridable through environment variables:
`VRG_PYTHON`, `VRG_SRC_DIR` (also the MLflow `mlruns` location), `VRG_CONTROLLER_DATASET_DIR`, `VRG_HAND_DATASET_DIR`, `VRG_ONNX_MODEL` (model used by `evaluate_onnx`).
```bash
cd training/components/ml/src
export VRG_CONTROLLER_DATASET_DIR=/path/to/controller-gesture-dataset
python train.py --config-name train-all -m
```
- `train.py` has no default `train` config file, so pass `--config-name` (available: `train-all`, `train-alex`, `train-george`; other entry points: `bench.py` with `bench-all`, `bench-controller`, `bench-left-hands`, `bench-right-hands`; `evaluate_cv.py` (default config `test`, used by `run_evaluation.bat`); `export_onnx_cli.py` and `test_onnx.py` (default config `onnx`); `bench.py` defaults to `bench-all`). See the `run_*.bat` scripts for Windows examples.
- `.vscode/launch.json` reads dataset locations from `VRG_DATASET_ROOT_A` (root holding `controller-gesture-dataset/` and `hand-gesture-dataset/`) and `VRG_DATASET_ROOT_B` (root holding the `vcl3d-*` datasets, e.g. `vcl3d-hand-gesture-dataset/`). Set both before using those launch configurations.
- Dataset format and download location: not documented yet (the dataset is on Zenodo, doi 10.5281/zenodo.8027807).
- Sweep results and ONNX export workflow of this legacy pipeline: not documented yet (the `dataset_v2` pipeline below is the current one).
- Run outputs (`mlruns/`, `multirun/`) are git-ignored.

## VRGestures v2 hand-gesture pipeline (`dataset_v2/`)

Manifest, loader, date-grouped splits, baselines, final fit and ONNX export for the cleaned hand-gesture set (24 classes: 11 gestures per hand + Teleportation + Zoom). **No recordings are stored in this repository** (npz/data are git-ignored); `dataset_v2/` holds only code and derived metadata (`manifest.csv`, `splits.csv`, summaries). Recordings are kept locally (path via `VRG_V2_RECORDINGS_ROOT` or `--recordings-root`) and are never committed. See `dataset_v2/DATA_CARD.md`.

Only a recording the author's check file marks `true` is included (7,182 in the manifest, 7,180 in the 24-class vocabulary); `false` and unchecked recordings are excluded. The hand-v1 npz used for the results below holds 7,135 recordings (train 5128, val 1081, test 926). **Not verified / unknown** (see "Not yet documented" in the data card): headset and tracking SDK, capture protocol, number of participants, exact consent/ethics wording (the author states participants consented), licence for v2, and the relation to the Zenodo v1 record. The v2 files contain no controller poses (see [docs/contracts/v2-schema-audit.md](docs/contracts/v2-schema-audit.md)), so only the hand track is modelled here.

### Features and split

- **Features (`hand-v1`, frozen 2026-12-13):** 24 joint quaternions per used hand plus an HMD-relative hand-root track, resampled to 64 steps, 198 channels. Full definition: [docs/contracts/hand-track-input.md](docs/contracts/hand-track-input.md).
- **Split:** grouped by recording date (6 / 2 / 2 dates for train / val / test; 8 dates for cross-validation). There is no participant id in the files, so **participant independence is not claimed**: a person recorded on several dates can appear on both sides.

## Results (VRGestures v2, 24 classes, hand-v1, date-grouped split)

Chance: 0.042 (uniform), 0.043 (majority class); hand-presence-only baseline 0.038 macro-F1. Detail and caveats: [docs/evaluation/hand-v1-baselines.md](docs/evaluation/hand-v1-baselines.md).

| model | validation macro-F1 | validation accuracy | date-grouped CV macro-F1 (8 dates, 5 folds) | test accuracy | test macro-F1 |
|---|---|---|---|---|---|
| logistic regression | 0.865 | 0.873 | 0.891 | 0.888 | 0.876 |
| GRU (3 seeds, mean +/- std) | 0.897 +/- 0.004 | n/a | 0.925 | 0.922 | 0.918 |
| 1D-CNN (3 seeds, mean +/- std) | 0.865 +/- 0.002 | n/a | not run | not test-scored | not test-scored |

- **Validation** is 2 dates (1081 recordings); the CNN hit its epoch cap, so it may be under-trained. LDA reached 0.899 validation macro-F1 with its shrinkage at the edge of the grid; it was not CV'd or test-scored.
- **Test** is 2 dates (926 recordings), scored **once** for logistic regression and for the GRU, after the features were frozen and with hyper-parameters chosen by date-grouped CV on the other 8 dates; nothing was retuned afterwards. The GRU grid and epoch cap were widened after seeing earlier validation results, so this is not a pre-registered result. **Wide uncertainty; no confidence intervals were computed**, so do not rank logistic regression against the GRU on one 2-date split. LDA and the CNN were not test-scored.
- **Weakest classes (test recall, GRU):** LeftClick 0.649, RightOpenPalm 0.725, LeftClose 0.737, Zoom 0.740; ten classes are at 1.000. Per-class recalls rest on a few dozen recordings each. Table: `dataset_v2/BASELINES.md`.
- **Ablation (validation macro-F1; GRU is a 3-seed mean):** the rotations carry the signal.

| channels | logistic regression | GRU | date-grouped CV, logistic regression |
|---|---|---|---|
| all (198) | 0.865 | 0.897 | 0.891 |
| rotations only (192) | 0.818 | 0.881 | 0.857 |
| root only (6) | 0.504 | 0.515 | 0.469 |

The earlier 150-channel features (validation macro-F1 about 0.48 logistic regression, 0.43 GRU, session-grouped split) were effectively root-trajectory models: the joint positions in the recordings are a constant bind-pose table, so they carried no gesture information ([docs/contracts/v2-schema-audit.md](docs/contracts/v2-schema-audit.md)). Those numbers are superseded and not comparable with the table above.

Sources: `dataset_v2/baselines_results.json`, `dataset_v2/deep_baseline_results.json` and `dataset_v2/results_hand_v1/*.json` (each records its command, seeds, hashes and `feature_version: hand-v1`).

### Shipped model

`hand-v1-gru-r1` is a GRU (about 52k parameters) fitted on train+val only with the recipe of the scored GRU run, and exported to ONNX (input `hand_v1` `[B, 64, 198]`, outputs `logits` and `probabilities`). Interface, hashes, caveats and client status: [docs/contracts/hand-v1-model.md](docs/contracts/hand-v1-model.md) and the "Released artifacts" section of [MODELS.md](MODELS.md). **The weights are not in git**; they are to be published as a GitHub release asset (release link to be added). The test numbers above belong to the scored run of the same recipe, not to a fresh measurement of the artifact file. The model has no "none" class and its probabilities are uncalibrated. The current Unity and WebXR clients do not feed it yet (hand adapter not built).

## Comparison with the paper

The [VRGestures paper](https://doi.org/10.1007/978-3-031-50075-6_26) (Springer, CGI 2023) benchmarks time-series classifiers on its controller and hand datasets. The table sets its reported accuracies beside this repository's numbers on the same 5-class right-hand subset (RightInfinity, RightScroll, RightBack, RightGrab, RightPoint; 1,455 train+val recordings, 8 dates; test split not read). Full method, caveats and JSONs: [docs/evaluation/paper-comparison.md](docs/evaluation/paper-comparison.md).

| Paper (accuracy) | Catch22 | KNN | Rocket | IndividualTDE |
|---|---|---|---|---|
| controller, 5 classes | 0.995 | 0.992 | 0.997 | 0.899 |
| controller, 10 classes | 0.992 | 0.992 | 0.994 | 0.862 |
| hand, 5 right-hand classes | 0.753 | 0.368 | 0.692 | 0.559 |

| This repo, 5 right-hand classes (accuracy) | date-grouped CV (5 folds over 8 dates) | random 70/30 (paper-like, same-session leakage) |
|---|---|---|
| hand-v1 features, logistic regression | 0.974 | 0.992 |
| hand-v1 features, GRU | 0.971 | 0.994 |
| position-only features (paper-style), logistic regression | 0.571 | 0.605 |
| position-only features (paper-style), GRU | 0.538 | 0.559 |
| our run of the paper's setup: sktime Rocket (position-only) | not run | 0.733 |
| our run of the paper's setup: sktime Catch22 (position-only) | not run | 0.727 |

The Rocket and Catch22 rows are a sanity check that the position-only setup roughly reproduces the paper's hand numbers (0.733 vs 0.692 and 0.727 vs 0.753). On all 24 classes (the paper did not report this): date-grouped test accuracy 0.888 (logistic regression) and 0.922 (GRU), see "Results" above. The 5-class and 24-class numbers, and the random-split and date-grouped numbers, are not comparable with each other.

**What is and is not comparable.** This is indicative, not a head-to-head.
- The dataset version may differ from the paper's `.bin` data, and the paper's split method is not stated here (a random sample-level 70/30 split is assumed). Our classifiers differ (logistic regression and GRU; sktime Rocket and Catch22 with default settings, not the paper's tuned setup).
- Our headline protocol is date-grouped; the random-split columns above are not comparable with the headline numbers and must not be quoted next to them.
- The paper's controller track cannot be reproduced: the v2 hand data has no controller poses.

**What we improved, as far as the evidence supports.**
1. **Joint rotations instead of positions only.** In this data the joint positions are a constant bind-pose table: after the paper-style frame-0 subtraction all 72 joint-position channels are exactly 0 (measured on the 1,455 recordings), so position-only features see only the 3 hand-root channels. With hand-v1 (joint rotations plus HMD-relative root), the same 5 classes reach about 0.97 date-grouped accuracy, against 0.54 to 0.73 for position-only features (the upper end is Rocket/Catch22 on random splits). The 24-class ablation points the same way (rotations only 0.818 vs root only 0.504 validation macro-F1 for logistic regression). We claim no more than these ablations show.
2. **Scope.** All 24 classes (11 per hand plus the two two-handed gestures), including the left hand, are evaluated; the paper's hand benchmark covered 5 right-hand gestures.
3. **A stricter, documented, leakage-checked split:** grouped by recording date, with duplicate and hash checks and the spent test split recorded.
4. **A reproducible pipeline:** a versioned input contract, a parity-tested JavaScript feature extractor (Python vs Node) and a shipped ONNX model with recorded hashes.

**What remains.** There is no "none/unknown" class (the paper itself prefers an unknown output to a wrong one); no participant-independent evaluation is possible (no participant ids); the controller track is not evaluated here; and the clients are not yet wired to the hand model.

## Reproduce

Run from the repository root with the pinned environment (`pip install -r dataset_v2/requirements.txt`; PyTorch needed for the GRU/CNN steps). Placeholders: `<outside-repo>` is a directory outside the working tree; recordings and the check file come from the environment.

```bash
export VRG_V2_RECORDINGS_ROOT=<recordings root>      # or --recordings-root
export VRG_V2_CHECK_FILE=<check json>                # author's check file
python -m dataset_v2.build_manifest
python -m dataset_v2.splits
python -m dataset_v2.loader --out <outside-repo>/vrgestures_v2.npz --workers 4          # hand-v1 features
python -m dataset_v2.baselines --npz <outside-repo>/vrgestures_v2.npz --out <outside-repo>/baselines.json
python -m dataset_v2.deep_baseline --npz <outside-repo>/vrgestures_v2.npz \
    --baselines-json <outside-repo>/baselines.json --out <outside-repo>/deep_baseline.json --seeds 0 1 2 --epochs 120
python -m dataset_v2.grouped_cv --npz <outside-repo>/vrgestures_v2.npz --model logreg --out <outside-repo>/cv_logreg.json
python -m dataset_v2.grouped_cv --npz <outside-repo>/vrgestures_v2.npz --model gru --out <outside-repo>/cv_gru.json
# final fit and export (train+val only), then parity and unit tests
python -m dataset_v2.final_fit --npz <outside-repo>/vrgestures_v2.npz --out <outside-repo>/models
python -m dataset_v2.export_onnx --model-dir <outside-repo>/models --npz <outside-repo>/vrgestures_v2.npz
python -m pytest -q dataset_v2
python -m pytest parity -q          # Python vs Node feature parity; needs Node (set VRG_NODE if not on PATH)
node --test webxr/tests/
```

`--score-test` on `baselines`, `deep_baseline` and `grouped_cv` scores the test split and must be used once, at the very end; the current test split is already spent. Full setup, flags and the paper-comparison commands: [docs/TRAINING_HANDOVER.md](docs/TRAINING_HANDOVER.md) and [docs/evaluation/paper-comparison.md](docs/evaluation/paper-comparison.md).

## Architecture and preprocessing consistency

See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for the pipeline diagram and a side-by-side table of the preprocessing each client applies. The Unity, bridge C# and WebXR JS clients do **not** preprocess identically (channel count, reference frame, z sign, time channel). `parity/` runs the real `webxr/gesture_engine.js` under Node against a Python reference; the known differences are recorded as strict expected failures (`python -m pytest parity -q`, needs `npm ci --prefix parity`). The reference is the translation-only transform, so this shows the clients differ from each other, not yet how any of them differs from the training preprocessing. The hand-v1 extractor `webxr/hand_features.js` is parity-tested against the Python pipeline separately. Model files are listed with hashes in [MODELS.md](MODELS.md); which legacy ONNX was trained on what is unknown.

## Gestures

Gesture set shown in `unity/` legend images. The legacy clients recognise the controller trajectory (see `GestureType.cs`); the hand-v1 model classifies the 24 hand gestures listed in [docs/contracts/hand-v1-model.md](docs/contracts/hand-v1-model.md).

<p align="center">
  <img src="docs/images/gesture-vocabulary.png" alt="Ten gesture shapes with arrows showing the drawing direction: C, e, S, L, D, V, M, O, greater-than and infinity" height="220">
  &nbsp;&nbsp;&nbsp;
  <img src="docs/images/hand-joints.png" alt="Diagram of the hand joints, numbered 1 to 24 and connected from the wrist to the fingertips" height="220">
</p>
<p align="center"><em>Left: gesture shapes and drawing direction. Right: numbered hand joints. From the <a href="https://doi.org/10.1007/978-3-031-50075-6_26">VRGestures paper</a> (CGI 2023).</em></p>

## Models

> **Legacy ONNX files: unverified provenance.** The models in `unity/`, `unity-webxr-bridge/` and `webxr/pyrocket3.onnx` have unknown training data, class order and accuracy. They are kept only because the existing Unity and WebXR clients load them. Do not use them as baselines or as a preprocessing reference. They are not the `hand-v1` model.

| File | Used by | Notes |
|---|---|---|
| unity/vr-controller-gestrec-ext-wneg.onnx | Unity (canonical copy; also byte-identical to the former `training/components/ml/src/model.onnx`, sha256 852cc3a7...a05da5, which was removed - set `VRG_ONNX_MODEL` to evaluate it). An unreferenced near-duplicate, `training/components/ml/src/model1.onnx`, was also removed | Classes, input shape and accuracy not documented yet |
| webxr/pyrocket3.onnx | WebXR | Not documented yet |
| unity-webxr-bridge/pyrocket2.onnx | bridge samples | Purpose and differences from pyrocket3 not documented yet |
| unity-webxr-bridge/vr-controller-gestrec-ext-wneg.onnx | bridge samples | same file name as the Unity model but contents differ (binary compare); the difference is not documented yet |

The hand model `hand-v1-gru-r1` is not in git (see "Shipped model").

## Research notes

`training/research-report.md` lists the goals, the sktime benchmark and related work.

## Citation

```
G. Papadopoulos, A. Doumanoglou, D. Zarpalas. VRGestures: Controller and Hand Gesture Datasets for Virtual Reality.
Computer Graphics International (CGI), 2023. DOI 10.1007/978-3-031-50075-6_26
Dataset: doi 10.5281/zenodo.8027807
```

If you use the data, the derived files or the model, please cite the paper and the dataset above.

## Data, licence and attribution

- **Recordings are not in this repository.** They are the VRGestures dataset (Zenodo, DOI [10.5281/zenodo.8027807](https://doi.org/10.5281/zenodo.8027807), CC BY 4.0) by Papadopoulos, Doumanoglou and Zarpalas, EU INFINITY project (grant 883293). Participant consent is described by the dataset authors; see `dataset_v2/DATA_CARD.md`.
- Files in this repo derived from the data (`dataset_v2/manifest.csv`, `splits.csv`, `manifest_summary.*`, `splits_report.json`, result files) carry that attribution under CC BY 4.0 as applicable. The parity fixtures are synthetic (not recordings).
- **Code** is MIT, see [LICENSE](LICENSE).
- **Model weights** `hand-v1-gru-r1` are derived from the CC BY data; their licence: to be stated with the release.
- **Figures** in `docs/images/` come from the VRGestures paper and are not covered by the MIT licence (see the credit under the first figures).

## License

MIT for the code, see [LICENSE](LICENSE). See "Data, licence and attribution" above for data, weights and figures.
