# Model registry

> **UNVERIFIED PROVENANCE.** The legacy `.onnx` files below (`unity/`, `unity-webxr-bridge/`, `webxr/pyrocket3.onnx`) have unknown training data, class order and accuracy. They are kept only because the existing clients load them. They must not be used as baselines or as a preprocessing reference, and they are not the `hand-v1` model.

Every `*.onnx` tracked by git (`git ls-files`). Hashes and sizes come from `sha256sum` and `stat` on the working tree. Fields marked "unknown" cannot be established from the repository contents.

| Path | Size (bytes) | sha256 | Loaded by (in repo) | Classes | Accuracy | Training run |
|---|---|---|---|---|---|---|
| `webxr/pyrocket3.onnx` | 231705 | `a151088029b13496fd17a609a17d137a8177912afc7adca278248ee5100974a5` | `webxr/gesture_engine.js:14` (`./pyrocket3.onnx`) | unknown | unknown | unknown |
| `unity-webxr-bridge/pyrocket2.onnx` | 133600 | `fef49d7c92d0bb8c5db3d37d9a1a0652c4aba25d728f8be39bf6374e4fa48875` | `unity-webxr-bridge/gesture_engine.js:9` (`./pyrocket2.onnx`) | unknown | unknown | unknown |
| `unity-webxr-bridge/vr-controller-gestrec-ext-wneg.onnx` | 231705 | `0d1ed10ffa1b9ebe3f24469dca4d331afb581e62fbd33236addaa0a096e6d99d` | `unity-webxr-bridge/MLNETVRControllerGestureInference.cs:16` (default `m_ModelFileName`) | unknown | unknown | unknown |
| `unity/vr-controller-gestrec-ext-wneg.onnx` | 1020688 | `852cc3a75e4a6c8d3d197496bbe8d47c1425fe16ae66f0ba308aa0cefda05da5` | `unity/MLNETVRControllerGestureInference.cs:16` (default `m_ModelFileName`) | unknown | unknown | unknown |

## Notes

- The `unity/` and `unity-webxr-bridge/` copies of `vr-controller-gestrec-ext-wneg.onnx` share a filename but are different files: 1020688 vs 231705 bytes, different sha256.
- `unity-webxr-bridge/vr-controller-gestrec-ext-wneg.onnx` has the same size as `webxr/pyrocket3.onnx` (231705 bytes) but a different sha256; any relationship between them is unknown.
- `training/components/ml/src/model1.onnx` (1021332 bytes) was referenced by nothing and has been removed from the tree; it remains in git history.
- Which model is the "shipped" one is not determinable from the repository.
- Clients refer to models by filename only; the Unity default can be overridden through the serialized field, so the table shows code defaults, not necessarily what a scene uses.

## Released artifacts (not in git)

Weights are not tracked in git and **no release exists yet**; they are meant for a GitHub release asset. Provenance is committed in this row. The repository history was rewritten after the export, so the sidecar and the ONNX metadata carry the older ID of the commit named below; the file hashes are not affected.

Model behaviour to know before use: `hand-v1-gru-r1` outputs one of the 24 classes for every input. It has **no reject / "none" class** and its `probabilities` output (softmax of the logits) is **uncalibrated**, so a client must gate on segmentation, duration and the input-contract rejection rules and must not read the values as confidences. New `*.onnx`, `*.pt`, `*.safetensors`, `*.ckpt` and `*.onnx.data` files are git-ignored; the four legacy `.onnx` files above are the only tracked ones.

| Model id | Files (release assets) | Size (bytes) | sha256 | Feature version | Classes | Fit | Training run |
|---|---|---|---|---|---|---|---|
| `hand-v1-gru-r1` | `hand-v1-gru-r1.pt`, `hand-v1-gru-r1.onnx`, `hand-v1-gru-r1.json` | pt 214191; onnx 239718; sidecar 24261 | pt `1868aae5c77e41bf05c2969520a1bf9fb69caf1fea51f23d1b5bd45f514f2c52`; onnx `354753e15d7fa119ff2f8c266d0228bd30b8e739f89d7499c9b4dd7e04afd4bc`; sidecar `0932d86d19d644bd8058d75c072ad7f8e93cd61612619864b7c76a4e6758fee6` | hand-v1 | 24 (`dataset_v2/classes.py` order) | GRU, seed 0, train+val only (test dates excluded), recipe from `dataset_v2/results_hand_v1/test_scored_gru.json` | `python -m dataset_v2.final_fit` then `python -m dataset_v2.export_onnx` (dynamo, opset 18), code commit `92b98c7ed673d42fb0c1314d78e4f5d65d34421f` (the code commit of both runs, clean tree; not the commit that adds this row); held-out test numbers belong to the scored run of the same recipe (date-grouped, 2 test dates) |
