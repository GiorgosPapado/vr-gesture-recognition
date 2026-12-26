# VR gesture recognition

- **Goal:** Tell hand gestures apart from VR hand-tracking data.
- **What I did:** Cleaned the recordings, compared models and exported the best one to ONNX.
- **Result:** 0.92 test accuracy on 24 gestures, on recording dates not used for training.
- **Not included:** A headset client for this model, a "no gesture" class, published weights.
- **Finished:** 26 December 2026

Tells 24 hand gestures apart from VR hand-tracking data: a Python pipeline cleans the recordings, trains the model and exports it to ONNX. The repository also holds earlier Unity and browser (WebXR) clients, which recognise controller gestures with older models and do not use the hand model yet.

<p align="center">
  <img src="docs/images/gesture-trails.jpg" alt="Eight in-VR views of hand-drawn gesture trails: S, e, D, infinity, M, greater-than, C and L" width="640">
</p>
<p align="center"><em>Gestures drawn in VR, from the <a href="https://doi.org/10.1007/978-3-031-50075-6_26">VRGestures paper</a> (CGI 2023). The hand model below covers a different set, such as Grab, Push and Zoom. <a href="#data-licence-and-attribution">Figure credit and licence</a>.</em></p>

## Main result

**0.92 test accuracy on 24 hand gestures** (GRU; macro-F1 0.918; chance is 0.04). Logistic regression reaches 0.888.

- **Split:** by recording date. The model was fitted on 8 dates (6,209 recordings) and scored once on 2 other dates (926 recordings).
- **What the number does not say:** the files carry no participant id, so the same person can appear on both sides. This is not an estimate for a new person. With only 2 test dates the uncertainty is wide, and no confidence intervals were computed.
- **What mattered most:** an audit showed that the recorded joint *positions* never change, so they carry no gesture information. The model uses joint *rotations* instead, plus the path of the hand relative to the head.

**Try a gesture in the browser:** [gpapadopoulos.dev, "Try it: draw a gesture"](https://gpapadopoulos.dev/#demo). That demo is a small template matcher written for that page. It is not this model.

## Quick start

Run the tests. They use synthetic data, so no download of the recordings is needed. Python 3.12 and Node 20 or newer:

```bash
git clone https://github.com/GiorgosPapado/vr-gesture-recognition.git
cd vr-gesture-recognition
pip install -r dataset_v2/requirements.txt pytest
npm ci --prefix parity
python -m pytest -q dataset_v2
python -m pytest -q parity
node --test webxr/tests/
```

Open the WebXR controller demo (legacy model). It loads three.js and ONNX Runtime Web from a CDN, so it needs internet access:

```bash
cd webxr
npx light-server -s . -p 8080      # then open http://localhost:8080/ in a WebXR-capable browser
```

To rebuild the features, baselines, scores and ONNX file from the public recordings, follow [docs/REPRODUCE.md](docs/REPRODUCE.md).

<details>
<summary>Unity</summary>

1. Import `unity/VRGestures update.unitypackage` into your project.
2. Add `VRControllerGestureInput` to your controller object and copy `unity/vr-controller-gestrec-ext-wneg.onnx` to `Assets/StreamingAssets/gestures/`. The file name and an optional absolute path are serialized fields on `MLNETVRControllerGestureInference`.
3. The Unity version, XR plugin requirements and ML.NET/ONNX runtime versions are not recorded in this repository.

</details>

## Repository layout

| Folder | What it holds |
|---|---|
| `dataset_v2/` | current hand-gesture pipeline: manifest, splits, features, baselines, final fit, ONNX export |
| `docs/` | [how to reproduce](docs/REPRODUCE.md), [input and model contracts](docs/contracts/README.md), evaluation write-ups, [architecture](docs/ARCHITECTURE.md) |
| `parity/` | tests that the JavaScript features match the Python ones |
| `webxr/` | browser client, and `hand_features.js`, the JavaScript version of the hand features |
| `unity/`, `unity-webxr-bridge/` | Unity package and scripts; Unity-to-WebXR samples |
| `training/` | legacy sktime pipeline ([how to run it](training/components/ml/README.md)) and [research notes](training/research-report.md) |

## Results in detail

VRGestures v2 recordings, 24 classes: 11 gestures per hand, plus Teleportation and Zoom with both hands. Chance is 0.042 (uniform) or 0.043 (majority class); knowing only which hand is present gives 0.038 macro-F1.

| model | validation macro-F1 | validation accuracy | date-grouped CV macro-F1 (8 dates, 5 folds) | test accuracy | test macro-F1 |
|---|---|---|---|---|---|
| logistic regression | 0.865 | 0.873 | 0.891 | 0.888 | 0.876 |
| GRU | 0.897 +/- 0.004 | n/a | 0.925 | **0.922** | 0.918 |
| 1D-CNN | 0.865 +/- 0.002 | n/a | not run | not scored | not scored |

- GRU and CNN validation scores are the mean and standard deviation over 3 seeds. CV and test scores come from one seed.
- **Validation** is 2 dates (1,081 recordings). The CNN hit its epoch cap, so it may be under-trained. LDA reached 0.899 validation macro-F1 with its setting at the edge of the grid; it was not cross-validated or test-scored.
- **Test** was scored once per model, after the features were frozen and with settings chosen by cross-validation on the other 8 dates. The GRU grid and epoch cap had been widened after seeing earlier validation results, so this is not a pre-registered result. Do not rank logistic regression against the GRU on one 2-date split.
- **Weakest classes** (GRU test recall): LeftClick 0.649, RightOpenPalm 0.725, LeftClose 0.737, Zoom 0.740. Ten classes are at 1.000. Each rests on a few dozen recordings or fewer.

**Which features matter** (macro-F1; validation GRU is a 3-seed mean):

| channels | validation, logistic regression | validation, GRU | date-grouped CV, logistic regression |
|---|---|---|---|
| all (198) | 0.865 | 0.897 | 0.891 |
| joint rotations only (192) | 0.818 | 0.881 | 0.857 |
| hand position relative to the head only (6) | 0.504 | 0.515 | 0.469 |

Full protocol and caveats: [docs/evaluation/hand-v1-baselines.md](docs/evaluation/hand-v1-baselines.md). Per-class table: [dataset_v2/BASELINES.md](dataset_v2/BASELINES.md). Result files: `dataset_v2/baselines_results.json`, `dataset_v2/deep_baseline_results.json` and `dataset_v2/results_hand_v1/`.

### Features and split

- **Features (`hand-v1`):** 24 joint quaternions per used hand plus the hand position relative to the headset, resampled to 64 steps, 198 channels. Definition: [docs/contracts/hand-track-input.md](docs/contracts/hand-track-input.md).
- **Recordings:** 7,158 are included in the manifest; 23 are rejected for poor tracking, which leaves 7,135 (train 5,128, validation 1,081, test 926). Only recordings marked `true` in the dataset's check file are included. See the [data card](dataset_v2/DATA_CARD.md).
- **Split:** 6 / 2 / 2 recording dates for train / validation / test. Duplicate files are checked by hash. The test split is spent: a new model needs new recording dates.

### Exported model

`hand-v1-gru-r1` is a GRU with about 52,000 parameters, fitted on train and validation with the recipe of the scored run and exported to ONNX. Its test accuracy was not measured separately: 0.922 belongs to the scored run. **The weights are not published**; hashes are in [MODELS.md](MODELS.md) and the interface is in [docs/contracts/hand-v1-model.md](docs/contracts/hand-v1-model.md).

## Comparison with the paper

This work builds on [VRGestures](https://doi.org/10.1007/978-3-031-50075-6_26) (Papadopoulos, Doumanoglou, Zarpalas, CGI 2023). On the same 5 right-hand gestures (Infinity, Scroll, Back, Grab, Point), the paper reports up to 75.3% accuracy and the joint-rotation features here reach about 97% in date-grouped cross-validation. **The setups differ, so this is indicative, not a head-to-head.**

| 5 right-hand gestures (accuracy) | date-grouped CV (8 dates) | random 70/30 split |
|---|---|---|
| hand-v1 features, logistic regression | 0.974 | 0.992 |
| hand-v1 features, GRU | 0.971 | 0.994 |
| positions only, as in the paper, logistic regression | 0.571 | 0.605 |
| positions only, as in the paper, GRU | 0.538 | 0.559 |
| our run of the paper's setup, Rocket | not run | 0.733 |
| our run of the paper's setup, Catch22 | not run | 0.727 |
| **reported in the paper:** Catch22 / Rocket / IndividualTDE / KNN | | 0.753 / 0.692 / 0.559 / 0.368 |

- The data may be a different version from the paper's, the classifiers and their tuning differ, and the paper's way of drawing its 70/30 split is assumed, not known.
- The random split puts recordings from one session on both sides. Do not quote those numbers next to the date-grouped ones, or the 5-gesture numbers next to the 24-gesture ones.
- In this data, subtracting the first frame leaves all 72 joint-position channels at exactly 0, so position-only features see only the path of the hand.
- The paper's controller benchmark (accuracy 0.862 to 0.997) cannot be repeated here: the v2 files hold no controller data.

These runs used 1,455 train and validation recordings and never read the test split. Method and all caveats: [docs/evaluation/paper-comparison.md](docs/evaluation/paper-comparison.md).

## Clients and preprocessing

The Unity, bridge and WebXR clients do **not** preprocess controller data identically (channel count, reference frame, z sign, time channel). [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) compares them side by side, and `parity/` records the known differences as expected failures. The hand features are separate: `webxr/hand_features.js` is tested to match the Python pipeline.

The legacy ONNX files in `unity/`, `unity-webxr-bridge/` and `webxr/` have **unknown training data, class order and accuracy**. They are kept only because the clients load them; do not use them as baselines. Every file is listed with its hash in [MODELS.md](MODELS.md).

<p align="center">
  <img src="docs/images/gesture-vocabulary.png" alt="Ten gesture shapes with arrows showing the drawing direction: C, e, S, L, D, V, M, O, greater-than and infinity" height="220">
  &nbsp;&nbsp;&nbsp;
  <img src="docs/images/hand-joints.png" alt="Diagram of the hand joints, numbered 1 to 24 and connected from the wrist to the fingertips" height="220">
</p>
<p align="center"><em>Left: the paper's drawn gesture shapes. Right: the 24 hand joints. From the VRGestures paper.</em></p>

## Limits and what is left

- **New people:** accuracy for a person who is not in the data is unknown.
- **No "none" class:** the model always answers with one of the 24 gestures, and its probabilities are uncalibrated. A client needs its own idle handling and threshold; none has been chosen.
- **Not connected:** the WebXR hand adapter is not built, and the exported model has not been tested on a headset.
- **Not documented for the v2 recordings:** headset, tracking SDK, capture protocol and number of participants. See the [data card](dataset_v2/DATA_CARD.md#not-yet-documented).

## Citation

```
G. Papadopoulos, A. Doumanoglou, D. Zarpalas. VRGestures: Controller and Hand Gesture Datasets for Virtual Reality.
Computer Graphics International (CGI), 2023. DOI 10.1007/978-3-031-50075-6_26
Dataset: doi 10.5281/zenodo.8027807
```

If you use the data, the derived files or the model, please cite the paper and the dataset.

## Data, licence and attribution

- **Code** is MIT, see [LICENSE](LICENSE).
- **Recordings are not in this repository.** They are the VRGestures dataset (Zenodo, DOI [10.5281/zenodo.8027807](https://doi.org/10.5281/zenodo.8027807), CC BY 4.0) by Papadopoulos, Doumanoglou and Zarpalas, EU INFINITY project (grant 883293). Participant consent is described by the dataset authors; see the [data card](dataset_v2/DATA_CARD.md).
- **Files derived from the data** (`dataset_v2/manifest.csv`, `splits.csv`, `manifest_summary.*`, `splits_report.json`, result files) carry that attribution under CC BY 4.0 as applicable. The hand-v1 parity fixtures are synthetic.
- **Model weights** `hand-v1-gru-r1` are derived from the CC BY data and are not published.
- **Figures** in `docs/images/` are from G. Papadopoulos, A. Doumanoglou, D. Zarpalas, "VRGestures: Controller and Hand Gesture Datasets for Virtual Reality", CGI 2023, DOI [10.1007/978-3-031-50075-6_26](https://doi.org/10.1007/978-3-031-50075-6_26), reproduced here by the paper's author. The MIT licence does not apply to them; see the paper or publisher for reuse terms.

## Finished

Finished on 26 December 2026. No further work is planned.
Known limits: see [Limits and what is left](#limits-and-what-is-left).
