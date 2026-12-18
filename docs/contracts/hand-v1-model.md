# Contract: model `hand-v1-gru-r1`

Status: the artifact exists and is exported. No client uses it yet (see "Client status"). Plan: `docs/plans/final-model-fit-onnx-export.md`. Input features: [`hand-track-input.md`](hand-track-input.md) (`hand-v1`, frozen by the owner on 2026-12-13). Registry row and hashes: `MODELS.md` ("Released artifacts"). Machine-readable provenance: the sidecar `hand-v1-gru-r1.json` (a release asset, not in git).

## Purpose and scope

- Classifies one segmented hand gesture (start to stop, already cut by the client) into one of 24 classes. **Hand track only.** There is no controller model (controller track is a non-goal, `controller-track-input.md`).
- Class order (index = output position; source `dataset_v2/classes.py`, `CLASSES`):
  - 0 to 10, left hand: LeftClick, LeftClose, LeftGrab, LeftHome, LeftInfinity, LeftOpenPalm, LeftPush, LeftRotate, LeftPoint, LeftScroll, LeftBack.
  - 11 to 21, right hand: RightClick, RightClose, RightGrab, RightHome, RightInfinity, RightOpenPalm, RightPush, RightRotate, RightPoint, RightScroll, RightBack.
  - 22: Teleportation (two hands). 23: Zoom (two hands).
- The same ordered list is in the ONNX `metadata_props` key `classes` (JSON) and in the sidecar. A client reads names from there and does not hard-code the order.

## Interface

| | Name | Type | Shape | Meaning |
|---|---|---|---|---|
| input | `hand_v1` | float32 | `[B, 64, 198]` | raw `hand-v1` features exactly as in `hand-track-input.md` |
| output | `logits` | float32 | `[B, 24]` | raw class scores, order of the class list |
| output | `probabilities` | float32 | `[B, 24]` | softmax of `logits`, **uncalibrated** |

- Opset 18, exported with the dynamo exporter. Only the batch axis is dynamic; 64 steps and 198 channels are fixed.
- **Standardisation is baked into the graph** (scaler fit on train+val). A client must feed the raw features and must **not** standardise, or the model sees double-scaled input.
- Wrong rank, wrong step or channel count, and float64 input are rejected by ONNX Runtime (checked: `InvalidArgument` for each). The input name differs from the legacy models (`input`), so a legacy engine fails loudly.
- Channel order and names: `hand-track-input.md`; the sidecar carries `channel_names_sha256` (`2c18d527dd73a8fcd76fb9f137fb42927f6ba517b783312ccd6cc99a9c46c51f`).

## Behaviour a client must handle

- **No reject / "none" class.** The model returns one of the 24 classes for every input, including idle motion and non-gestures.
- **Probabilities are uncalibrated.** Do not read them as confidences.
- **Open client requirement (not done, not tuned):** a confidence threshold and idle handling are needed before the output can drive an action. No threshold value is defined here; none has been chosen or evaluated, and picking one needs validation data that is not the test split. Until then a client must gate only on segmentation, duration (accepted 0.65 to 10 s) and the input-contract rejection rules, and must treat the output as "most likely of 24 known gestures".
- **Hand selection and start rule** (from `hand-track-input.md`, owner decision): a one-hand gesture is started with that hand's start pose and only that hand's block is filled; Teleportation and Zoom are started with both hands and fill both blocks. The block of a hand that did not start the gesture is exactly 0. A recording with no hand, no HMD rotation, or more than 50% invalid frames of a used hand is rejected: no prediction.

## Provenance

| Item | Value |
|---|---|
| Model id | `hand-v1-gru-r1` (GRU 198 to 64, 1 layer, dropout 0.3, linear 64 to 24; about 52k parameters per the plan) |
| Fit data | train + val only (8 recording dates, 6209 recordings); the 2 test dates are excluded (0 test rows in the fit) |
| Recipe | seed 0, Adam, lr 0.002, batch 64, weight decay 1e-5, 94 epochs, last-epoch weights, no early stopping. Recipe from `dataset_v2/results_hand_v1/test_scored_gru.json` (weight decay by date-grouped CV, epochs = median CV-chosen epoch) |
| Split | grouped by recording date; no participant id exists |
| Code | `python -m dataset_v2.final_fit` then `python -m dataset_v2.export_onnx`, commit `82eef4ffd808e120c7e492fe1345f47d513c89d0`, clean tree |
| Env (sidecar) | torch 2.15.0, onnx 1.23.2, onnxruntime 1.32.0, numpy 2.5.5, Python 3.12.9, CPU |

### Held-out numbers (test scored once, by the scored run of this recipe)

Source `dataset_v2/results_hand_v1/test_scored_gru.json`: test accuracy 0.9222, macro-F1 0.9176 (CV macro-F1 of the selected setting 0.9254). These belong to the scored run (CV selection, refit on train+val, test scored once). The shipped artifact is a separate fit with the same recipe and seed 0; its own test predictions were **not** computed (the sidecar records the identity check as not performed), so these numbers are the recipe's, not a measurement of the file.

Caveats that go with every use of these numbers:

- Date-grouped, not participant-grouped: a person recorded on several dates can be in both train and test. No claim of participant independence; **not an estimate of accuracy for a new person**.
- Test is 2 dates / 926 recordings: wide uncertainty; a single recording moves a class recall by several points. No confidence intervals were computed.
- The GRU grid and epoch cap were changed after seeing validation results, so this is not a pre-registered result.

### Weak classes (test recall, scored run)

LeftClick 0.649, RightOpenPalm 0.725, LeftClose 0.737, Zoom 0.740, RightClick 0.875, RightScroll 0.889. Ten classes have recall 1.000 (LeftGrab, LeftHome, LeftInfinity, LeftOpenPalm, LeftRotate, LeftPoint, LeftScroll, LeftBack, RightGrab, Teleportation). Per-class counts are a few dozen recordings each.

## Artifact hashes and location

Weights are **not in git** (new `*.onnx`, `*.pt`, `*.safetensors`, `*.ckpt` are ignored). They are published as a GitHub release asset; the upload is an owner action and has not been recorded here. The committed record is this contract, the `MODELS.md` row and the sidecar json content.

| File | Size (bytes) | sha256 |
|---|---|---|
| `hand-v1-gru-r1.pt` | 214191 | `1868aae5c77e41bf05c2969520a1bf9fb69caf1fea51f23d1b5bd45f514f2c52` |
| `hand-v1-gru-r1.onnx` | 239718 | `354753e15d7fa119ff2f8c266d0228bd30b8e739f89d7499c9b4dd7e04afd4bc` |
| `hand-v1-gru-r1.json` | 24261 | `0932d86d19d644bd8058d75c072ad7f8e93cd61612619864b7c76a4e6758fee6` |

A client must verify the sha256 of the downloaded `.onnx` before use.

## Verification evidence

- ONNX vs PyTorch on all 6209 train+val rows (batch 1, 3, 64 and whole pool): max abs logit difference 1.4e-5, max abs probability difference 2.4e-6, 0 argmax disagreements. Tolerances were 1e-4 and 1e-5. Test rows were not used.
- Class order: metadata classes equal `CLASSES`; per-class recall on train+val through the metadata names is at least 0.966 (a permutation sanity check on training data, not an estimate).
- Structure: `onnx.checker` passed; op types Concat, Div, Expand, GRU, Gather, Gemm, Shape, Slice, Softmax, Sub, Transpose, Unsqueeze. A CPU ONNX Runtime session loads it, runs a zero tensor and a pool row with finite outputs and probabilities summing to 1.
- JS extractor to ONNX end to end (`parity/test_hand_v1_model_e2e.py`): 200 of 200 real recordings agree in argmax with the Python pipeline (status handover; recordings are not in the repo). The synthetic fixture run accepted 23 and rejected 6 cases on both sides (figure as reported to the author; the test prints these counts, not re-run for this document).
- Not verified: behaviour in a browser, on a headset, or on any real WebXR hand-tracking stream.

## Client status

- Pinned runtime: `onnxruntime-web@1.31.1` (wasm provider) in `webxr/webxr_vr_paint.html` and `unity-webxr-bridge/JS_Integration.html`.
- **Browser load test (2026-12-18, desktop Chrome, ORT-web 1.31.1 pinned script with its SRI hash, wasm provider):** the model loads and runs, including the GRU operator. On 6 training-pool rows the outputs match Python ONNX Runtime within 3.8e-6 (logits) and 1.2e-7 (probabilities), all 6 argmax values agree, batch size 1 also matches, and a wrong-shaped input is rejected. Limits: this was a throwaway local page (not committed), desktop Chrome only, wasm provider only; WebGL/WebGPU and headset browsers are untested, and the inputs were pool rows rather than JS-extractor output (that path is covered by the Node parity tests).
- **Identity check:** the shipped files were exported with the identity check not requested. Earlier fits of the same recipe, seed and data produced a byte-identical `.pt` (same sha256) and passed the check against the scored run, so the metrics above apply to this weight file by hash identity, not by a fresh measurement.
- The WebXR adapter (P8: WebXR 25-joint to 24-joint mapping, Unity/WebXR conversion, start rule) is **not built**; its device check is NEEDS-HARDWARE.
- **Current clients are not compatible with this model.** `webxr/gesture_engine.js` and the Unity clients feed a controller tensor `[1, 3|4, T]` under the input name `input`; this model needs `hand_v1` `[1, 64, 198]` hand features. No client change is part of this artifact.

## Versioning

- Id scheme `hand-v1-gru-r<N>`. A refit with the same features and classes gets a new N.
- Any change to the features (`hand-v1` rules, channel order, reference quaternions), the class list or order, or the input contract bumps the model id (new feature version means a new prefix) and needs a new, unspent test set. The current test split is spent.
