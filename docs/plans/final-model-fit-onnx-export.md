## Plan: final hand-v1 GRU fit, model artifact and ONNX export

Full plan: it produces the first deployable model (a new model artifact and a new model contract), adds dependencies and touches the inference path. Inputs: `docs/PRE_TRAINING_STATUS.md`, `docs/evaluation/hand-v1-baselines.md`, `docs/contracts/hand-track-input.md`, `docs/plans/input-contracts-two-tracks.md`.

### Objective
Fit the hand-v1 GRU once with the frozen recipe, save it with full provenance, export it to ONNX, and show that recording JSON -> JS extractor -> ONNX gives the same predictions as the Python pipeline. The result is the hand-track model only. The current clients feed a controller tensor `[1,3|4,T]` to unrelated legacy ONNX files. They cannot use this model until the WebXR adapter (P8) and a new engine module exist (see "Client work remaining").

### Decided (owner, 2026-12-13)
- **The fit uses train+val only (8 dates, 6209 recordings). The test dates are excluded.** The once-scored test result (accuracy 0.922, macro-F1 0.918) therefore stays a valid held-out estimate for the shipped recipe. This is not an open question.
- hand-v1 is frozen. Nothing in this plan selects or tunes anything on test.

### Framing
- Decision: which of 24 classes (`dataset_v2/classes.py` `CLASSES` order) a user performed in one start/stop-segmented gesture. Unit: one segment. Input: hand-v1 `[B,64,198]` float32.
- Recipe (frozen, from `results_hand_v1/test_scored_gru.json`): `deep_baseline.build_model("gru")`, i.e. GRU(198->64, 1 layer, batch_first), Dropout 0.3, Linear(64->24). Adam lr 2e-3, batch 64, weight_decay 1e-5. **94 epochs** (the median of the CV-chosen fold epochs), last-epoch weights, no validation and no early stopping (`train_one(..., Xva=None)`). Scaler: per-channel mean/std over the train+val samples and time (`standardise`, sd < 1e-6 -> 1). CPU, `use_deterministic_algorithms(warn_only)`, threads <= 4, as in the scored run.
- Read the recipe values from the committed json. Do not hard-code them twice. Fail if `feature_version != hand-v1`, if `test_scored` is not true, or if `selected_on_grid_edge` / `hit_epoch_cap_any_fold` differ from the recorded values.
- **Seeds (recommended rule, fixed in advance): ship seed 0.** It is the seed the scored refit used, so the shipped model is the same recipe and, if the run reproduces, the same weights. Do not train an ensemble: a seed average is a different, unscored model and could only be evaluated on test. Seed spread is already known from val (GRU 0.897 +/- 0.004 over 3 seeds), so extra seeds add no information for the choice. Optional diagnostic: seeds 1 to 4 are trained only to report the final train loss and the prediction agreement with seed 0 on train+val inputs. They are never shipped or scored.
- **Identity check (recommended):** the refit of seed 0 should reproduce the stored test accuracy and macro-F1 to 1e-6. This is the same pattern as `deep_baseline.check_refit_matches` for logreg. It is pass/fail only and cannot change which model ships. If it fails (thread count or version drift), seed 0 still ships. The sidecar then says "same recipe, weights not bit-identical to the scored run" and the test numbers are attributed to the recipe, not to these exact weights. Nothing is re-tuned. This needs owner sign-off (Q1) because it reads test labels once more.
- Caveats carried everywhere: splits are date-grouped (no participant independence); test is only 2 dates / 926 recordings; the GRU grid and epoch cap were changed after earlier val results; the probabilities are uncalibrated.

### Reuse Audit
- `deep_baseline.py`: reuse `build_model`, `train_one`, `standardise`, `_logits`, `_sha`, `_git_commit`, `redact_command` and the provenance-dict pattern. Do not modify them.
- `grouped_cv.py`: reuse `run_cv`'s pool definition and label mapping (`labels = sorted(unique(y))`, `np.searchsorted`). The new code asserts that all 24 ids are present, so index i == `CLASS_ID[CLASSES[i]]`.
- `npz_layout.load_layout` gives the version gate and `channel_names`. `classes.CLASSES` is the class order. `hand_contract.N_CHANNELS` / `N_STEPS` give the shapes.
- `baselines.load_split_vector` / `load_date_vector` read the splits. `splits.py` report: `seed_used` (19).
- `parity/`: `test_hand_v1_parity.py` (`_find_node`, `--require-js`, `--recordings-root`, `_py_features`), `hand_v1_runner.mjs`, `fixtures/hand_v1.json`. Extend these. Do not write a second runner.
- `webxr/hand_features.js` (`extractHandV1`) is the client feature path, already at parity within 1e-5.
- Nothing saves weights or exports ONNX today. The legacy `training/components/ml/src/export/` code and the committed `*.onnx` files have unknown provenance and are not reused (`MODELS.md`).

### File Structure
```
dataset_v2/final_fit.py                 new     fit seed 0 (opt. 1-4) on train+val -> state_dict + sidecar json; identity check
dataset_v2/export_onnx.py               new     wrapper (scaler + GRU + head + softmax) -> ONNX; numerics/class-order/ORT checks
dataset_v2/model_card.py                new     sidecar schema (keys, validation) shared by fit, export and tests; no logic beyond checks
dataset_v2/tests/test_final_fit.py      new     tiny synthetic data: recipe read, label mapping, sidecar keys, determinism
dataset_v2/tests/test_export_onnx.py    new     tiny random-weight model: export, ORT vs torch, dynamic batch, metadata_props
dataset_v2/requirements.txt             modify  onnx==, onnxruntime== (exact pins)
parity/test_hand_v1_model_e2e.py        new     JSON -> JS features -> ORT vs JSON -> loader -> torch (fixtures + env-gated real data)
parity/package.json (+ lock)            modify  only if Q4 = yes: onnxruntime-node pinned, dev-only
.gitignore                              modify  *.pt, *.pth, dataset_v2/models/ (new ONNX files stay untracked)
docs/contracts/hand-v1-model.md         new     model contract (I/O names, shapes, outputs, metadata keys, class order, no-reject caveat)
docs/contracts/README.md, hand-track-input.md   modify  links; remove "model export" from out of scope
MODELS.md, docs/ARCHITECTURE.md         modify  new row with known provenance; hand-track model box, not wired to clients
docs/evaluation/hand-v1-baselines.md    modify  "Shipped model" section: relation to the scored run, identity-check result
docs/PRE_TRAINING_STATUS.md             modify  status row
```

### Data Flow
npz (hand-v1) + `splits.csv` -> pool = train+val -> scaler on the pool -> `train_one` (94 epochs, seed 0) -> `HandV1GRU` wrapper (scaler as buffers + GRU + head) -> `model.pt` (state_dict, load with `weights_only=True`) + `model.json` sidecar -> `torch.onnx.export` -> `model.onnx` (+ the same metadata in `metadata_props`) -> checks -> `MODELS.md` row.
Serving (future): XRFrame -> `hand_input.js` (P8) -> `extractHandV1` -> ORT-web `hand_v1` `[1,64,198]` -> probabilities -> client rejection rules -> class name from the metadata.

### Artifact
- Files: `hand-v1-gru-r1.pt` (state_dict including the scaler buffers), `hand-v1-gru-r1.onnx`, `hand-v1-gru-r1.json` (sidecar). About 52k parameters, roughly 0.2 MB each.
- Sidecar keys: `model_id`, `feature_version: hand-v1`, `classes` (ordered list from `CLASSES`), `input` {name, shape `[B,64,198]`, dtype, `channel_names_sha256` plus the 198 names}, `outputs`, `scaler` {mean, std, fit_on: train+val}, `recipe` (the values above plus `refit_epochs_source`), `seed`, `fit_split: train+val (test dates excluded; owner decision)`, data {npz_sha256, splits_sha256, paths_sha256, split_seed_used, n_pool, n_dates_pool}, code {git_commit, dirty flag (refuse a dirty tree unless `--allow-dirty`, which is recorded)}, env {torch, onnx, onnxruntime, numpy, python, threads, deterministic}, `metrics_reference` (the scored run's exact test acc/macro-F1, CV 0.925, source file, `identity_check` result), `caveats` (date-grouped, 2 test dates, protocol change, uncalibrated, no reject class), `onnx` {opset, sha256}, `pt_sha256`.
- **Location and versioning (recommended):** no weights in git. This follows the mlforge invariant and the repo's own ignore policy for data arrays. `--out-dir` is a required argument with no default (the same pattern as `--out`). The release assets (`.onnx`, `.pt`, `.json`) are published outside git (Q2: a GitHub release or Zenodo next to the dataset). The sidecar json and the `MODELS.md` row (sha256, size, model_id, source run) **are** committed, so provenance is in git even though the weights are not. The id scheme is `hand-v1-gru-r<N>`: a new N for any refit, and a new feature version means a new prefix. Committing the 0.2 MB ONNX for the WebXR demo would need an explicit owner exception (Q2).

### ONNX export
- Wrapper module: standardise (constant buffers) -> GRU -> head -> outputs `logits` [B,24] and `probabilities` = softmax(logits) [B,24]. Dropout is inactive in eval mode. The client feeds raw hand-v1 features and never re-implements the scaler.
- Input name `hand_v1`, float32, shape `[batch, 64, 198]` with only the batch axis dynamic. The name differs from the legacy `input`, so a legacy engine fails loudly rather than silently. The existing `gesture_engine.js` treats `output` as probabilities. The new model exposes `probabilities` explicitly and the contract labels it uncalibrated.
- Opset 18 (recommended; it must be supported by the onnxruntime-web version the client pins, Q3). Exporter: torch 2.15's default (dynamo). If it fails or decomposes the GRU into unsupported ops, use `dynamo=False` if 2.15 still ships it. As a last resort, use an export-only unrolled GRU cell with the same weights, proven equal to `nn.GRU` in a unit test. Record the exporter path used in the sidecar. Run `onnx.checker.check_model` on the result.
- `metadata_props`: model_id, feature_version, classes (JSON), channel_names_sha256, opset, git_commit, sidecar sha256 link. Test: they equal the sidecar.
- Checks (in `export_onnx.py`, results written to the sidecar):
  - ORT CPU vs torch on all train+val inputs, at batch 1 and a ragged batch (e.g. 37). Max abs logit diff <= 1e-4, max abs probability diff <= 1e-5, argmax agreement 100% apart from cases with a top-2 logit margin < 1e-4 (count reported). Test inputs are not used: numerics need no held-out data.
  - Class order: metadata classes == `CLASSES`. On the pool, the per-class recall of the ORT argmax mapped through the metadata names is > 0.8 for every class. This is a permutation sanity check on training data, not an estimate.
  - Smoke test: a fresh `InferenceSession` (CPUExecutionProvider) loads the file, runs a zero hand-v1 tensor and one fixture input, and checks shapes, finite values and that the probabilities sum to 1 +/- 1e-5.
  - Wrong input shape or dtype is rejected by ORT (asserted).

### End-to-end check
- `parity/test_hand_v1_model_e2e.py`: for each synthetic fixture case and (env-gated `--recordings-root`, `--model-dir`) N real recordings, JS features from `hand_v1_runner.mjs` -> Python ORT, compared with `loader` -> torch wrapper. Probabilities within 1e-4 and identical argmax (margin rule as above). Rejections must match on both sides. Messages contain no file names. Skips without node or a model dir, and fails under `--require-js`.
- Optional (Q4): the same check fully in JS with `onnxruntime-node` (closer to ORT-web). This needs `npm install` in `parity/`.

### Client work remaining (out of scope, stated in the contract)
P8 adapter `hand_input.js`, a new engine module (the 24 class names from the metadata, the `hand_v1` tensor, segment duration 0.65 to 10 s, rejection handling), a pinned ORT-web version (the CDN script is unpinned today), wiring into the demo page and a device check (**NEEDS-HARDWARE**). `webxr/gesture_engine.js` and the Unity clients stay unchanged.

### Contracts Touched
- New `docs/contracts/hand-v1-model.md`: I/O, outputs, metadata keys, class order, opset, artifact naming, "no reject class; probabilities uncalibrated; client must gate".
- `hand-track-input.md`: link only, no change to hand-v1.
- Dependencies: `onnx`, `onnxruntime` pinned with `==` in `dataset_v2/requirements.txt`, at the latest releases that install on Python 3.12 and support the chosen opset when built. They are imported lazily, inside functions only, in line with the no-import-time-load invariant.

### Acceptance Criteria
- [ ] P0: the env check reports whether onnx and onnxruntime are installed (`pip show`). Pins are added and installed, and a test asserts installed == pinned.
- [ ] `final_fit` reads the recipe from `test_scored_gru.json`, fits on train+val with seed 0 for 94 epochs, and asserts that no test row is in the fit (test row count in the pool = 0). It writes `.pt` + sidecar with every key above. The identity-check result is recorded (pass, fail, or skipped by the owner).
- [ ] Unit tests (synthetic, CPU, < 60 s): label mapping equals `CLASSES`, sidecar validation rejects missing keys, and two runs with the same seed give identical state_dicts.
- [ ] ONNX checks pass at the tolerances above. `onnx.checker` passes, `metadata_props` == sidecar, dynamic batch works, and the ORT CPU smoke test passes.
- [ ] E2E: `pytest parity -q` passes the fixture cases. The real-data run (200 recordings, as in P7) passes on the training PC, and its counts are recorded without file names.
- [ ] No `.pt`/`.onnx` staged (`git status`). `MODELS.md` row with sha256. Evaluation doc "Shipped model" section with the caveats.
- [ ] DoD: ruff (`dataset_v2/ruff.toml`, `parity/ruff.toml`), `pytest dataset_v2/tests parity`, `python -m dataset_v2.export_js_constants --check`, `git diff --check`. mypy and `make` targets are reported as not run unless configured.

### Risks
- **GRU export:** dynamo or opset gaps, or the exporter emitting ops ORT-web lacks. Mitigation: the exporter fallback chain plus an ORT check. ORT-web op support is confirmed in Q3 / P8.
- **float32 drift** over 64 recurrent steps: the tolerance check on all pool inputs plus margin reporting.
- **Class-order skew** (sorted ids vs `CLASSES`, client name list): the assertion, metadata, the recall sanity check, and names taken from the metadata in the client.
- **Scaler skew:** baked into the graph. The sidecar copy is only for audit.
- **Non-reproducible refit** (threads, torch version): seed 0 ships regardless, with the attribution rule above. No re-selection.
- **No "none" class and no calibration:** the model always outputs one of 24 classes, including for non-gestures. The client needs a segmentation gate, the duration limits, the contract's rejection rules and a confidence threshold. A threshold cannot be tuned on test. It needs new recordings that include non-gestures (Q5). Flagged in the contract.
- **Test hygiene:** the only test access is the optional identity check, which is pass/fail. Numerics and sanity checks use train+val only.
- **Accidental weight commit:** `.gitignore` rules plus a staged-file check.

### Reviews
- `mlforge:ml-systems-reviewer` on P1 to P3 (fit protocol and test hygiene, train/serve skew, export numerics, class order).
- `mlforge:platform-engineer` on P0 (and on P3 if `onnxruntime-node` is added): pins and lockfile.
- No portability check: CPU only, and the ORT-web device check belongs to P8.

### Implementation Order
Each phase is one `mlforge:developer` call. Every phase loads `rules/code-quality.md`, `rules/testing.md` and `rules/ml-python.md`, plus `backend-conventions/references/ml-pipelines.md` (registry and artifact metadata).
1. **P0 Dependencies.** Check what is installed. Add the `onnx`/`onnxruntime` `==` pins and a pin-drift test. Update `.gitignore`. Load `rules/docker.md` (pin policy). AC: P0 above.
2. **P1 Final fit and artifact.** `model_card.py`, `final_fit.py` and tests. Run seed 0 (and seeds 1 to 4 only if the owner wants the diagnostic). Run the identity check only if Q1 = yes. AC: the fit, unit-test and no-weights-staged items.
3. **P2 ONNX export and checks.** `export_onnx.py` and tests (a random-weight tiny model for CI). Then export the real artifact and record the checks in the sidecar. Load `computer-vision/references/inference-and-serving.md` (ORT providers, lazy import, fixture-model smoke test). `Effort: high`: exporter fallback, numerics.
4. **P3 End-to-end parity.** `test_hand_v1_model_e2e.py` (Python ORT). Add `onnxruntime-node` only if Q4 = yes. Run the real-data test on the training PC.
5. **P4 Docs and contracts.** `hand-v1-model.md`, `MODELS.md` row, evaluation "Shipped model" section, ARCHITECTURE and status updates. Publish the artifact only on owner instruction (Q2).

### Open Questions
1. **Identity check.** May the seed-0 refit be compared once with the stored test metrics (pass/fail, no selection), following the logreg precedent? Recommended: yes.
2. **Artifact home.** GitHub release asset vs Zenodo (next to the dataset) vs a commit exception for the 0.2 MB ONNX. Recommended: a release asset, with the sidecar and `MODELS.md` row committed and no weights in git.
3. **Client runtime.** Which onnxruntime-web version will the client pin? This decides whether opset 18 and the exported GRU ops are supported. Recommended: pin it in P8 and keep opset 18.
   **Decision (2026-12-14): pin onnxruntime-web 1.31.1 (`ort.min.js` from jsDelivr with an SRI hash) and the `wasm` execution provider** in `webxr/webxr_vr_paint.html`, `unity-webxr-bridge/JS_Integration.html` and the two `gesture_engine.js` session calls. The only other third-party script loads without SRI are `es-module-shims@1.3.6` (unpkg) and `jquery-3.3.1` (code.jquery.com); they are left unchanged. **Browser support for the exported GRU graph (GRU op, opset 18) is unverified until a load test of `hand-v1-gru-r1.onnx` runs in the pinned ORT-web: NEEDS-HARDWARE/BROWSER.**
4. **onnxruntime-node** as a dev dependency in `parity/` for a pure-JS end-to-end check? Recommended: optional. The Python ORT path plus the existing 1e-5 feature parity covers correctness.
5. **Unknown-gesture handling.** Accept "no reject class" for r1, with a client threshold left untuned until non-gesture recordings exist? Separately: should the client restrict predictions to the started hand's classes? That changes behaviour relative to the scored model and needs its own evaluation.
6. **Extra seeds diagnostic** (seeds 1 to 4, not shipped): run it or skip it? Recommended: skip.
7. **Output names** `logits` + `probabilities` and input name `hand_v1`: confirm.
8. **Model id** `hand-v1-gru-r1`: confirm the naming scheme.

Approval is the only question left. On approval, the `mlforge:developer` agent builds it phase by phase, starting with P0.
