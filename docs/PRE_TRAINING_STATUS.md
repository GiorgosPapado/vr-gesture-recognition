# Pre-training fixes: status handover

Updated 2026-12-13. Branch `pre-training-fixes` (off `training-handover`), pushed to origin. Plans: `docs/PRE_TRAINING_FIXES.md`, `docs/plans/input-contracts-two-tracks.md`. Setup and reproduce commands: `docs/TRAINING_HANDOVER.md`.

## Current state

| Item | State |
|---|---|
| Date-grouped split, sha256/duplicate checks, explicit paths, label-mismatch handling, pins, handover doc | Done (earlier fixes 2, 5, 6, 8, 12, 13). |
| P1 schema audit | Done. No controller data in any usable recording. The controller track is a **non-goal** (not trainable from this dataset). |
| `hand-v1` contract | Drafted (`docs/contracts/hand-track-input.md`) and built (`dataset_v2/hand_contract.py`, `loader.py`, `npz_layout.py`): 198 channels, rotation based. |
| P4 val-only re-run on `hand-v1` | Done. Logreg val macro-F1 0.865, LDA 0.899 (grid edge), GRU 0.897 +/- 0.004, CNN 0.865 +/- 0.002 (hit epoch cap); grouped CV logreg 0.891, GRU 0.925; hand-presence floor 0.038. Joint rotations carry the signal (root-only about 0.5). Details: `docs/evaluation/hand-v1-baselines.md`. |
| `hand-v1` freeze | **Frozen by the owner on 2026-12-13.** No feature or contract changes without re-running P4/P5 and spending a new test set. |
| P5 test scoring (`grouped_cv --score-test`, CV selection then refit on train+val, test scored once per model) | **Logreg scored: test accuracy 0.888, macro-F1 0.876** (C=0.01; val 0.865, CV 0.891; `dataset_v2/results_hand_v1/test_scored_logreg.json`). **GRU scored: test accuracy 0.922, macro-F1 0.918** (weight decay 1e-5, refit 94 epochs, no cap hit; CV 0.925; `dataset_v2/results_hand_v1/test_scored_gru.json`). Both models are scored once; do not rerun or retune anything after seeing these numbers. Test is 2 dates / 926 recordings: wide uncertainty, date-grouped only. |
| P6 JS extractor `webxr/hand_features.js` | Done. Constants generated from `dataset_v2/hand_contract.py` (`export_js_constants.py`, drift-checked). 15 JS tests pass under Node (`node --test webxr/tests/`; Node 26 installed on the training PC). |
| P7 parity (Python vs JS) | Done. `parity/test_hand_v1_parity.py`: 33 synthetic cases within 1e-5 abs + 1e-5 rel, plus a real-data test via `--recordings-root` (200 recordings: max abs diff 8.9e-16, 2 rejected by both sides). |
| P8 WebXR adapter | **Not started.** Needs the WebXR 25-joint to 24-joint mapping, Unity<->WebXR conversion and the gesture start rule; its device check stays NEEDS-HARDWARE. |

The earlier 150-channel numbers (logreg about 0.48, GRU about 0.43) are superseded: those features were effectively root plus hand presence.

## Committed vs not

Everything through P7 (parity) and the test scores is committed and pushed on `pre-training-fixes`. The `/mlforge:init` files stay excluded locally via `.git/info/exclude` and must not be committed. Git history still contains an old username in a previous results file (not rewritten). No pull request has been opened.

## Next steps

1. P8: WebXR adapter (WebXR 25-joint to the 24 recorded joints mapping, Unity<->WebXR conversion, gesture start rule: one hand for one-hand gestures, both hands for Teleportation and Zoom). Needs a headset.
2. **Model artifact `hand-v1-gru-r1` exists (outside git).** GRU fit on train+val only (seed 0, weight decay 1e-5, 94 epochs; owner decision), exported to ONNX (opset 18, dynamic batch, input `hand_v1` [B,64,198], outputs `logits`/`probabilities`, uncalibrated, no reject/none class). Built by `dataset_v2/final_fit.py` and `export_onnx.py` from a clean commit; hashes in `MODELS.md`. ONNX matches PyTorch to 1.4e-5 (logits) on train+val, and the JS extractor -> ONNX path matches the Python pipeline (200/200 argmax). Files are in the local models folder, not in git: **upload `.pt`, `.onnx` and the sidecar `.json` as a GitHub release asset (owner action)**. Done: model contract doc `docs/contracts/hand-v1-model.md`; browser load test on desktop Chrome (ORT-web 1.31.1, wasm: loads, GRU runs, matches Python). Open: headset-browser and WebGL/WebGPU checks (NEEDS-HARDWARE), idle/none handling and a confidence threshold in the client.
3. Owner to confirm the GRU grid / epoch change reasoning (see the evaluation doc) and whether the CNN epoch cap should be raised.
4. Run the reviewers (ml-systems for the feature path, code-reviewer for the loader, audit, JS and parity) on any further diff, then open a pull request.

## Caveats to keep in every result

- Splits are **date-grouped**. There is no participant id, so participant independence is never claimed.
- Val is 2 dates, the test split is 2 dates (926 recordings in the npz), CV uses 8 dates; uncertainty is wide.
- The old test split is spent. Do not reuse old numbers or the legacy `training/components/ml` pipeline.
- Committed ONNX files have unknown provenance; do not use them as baselines.
- `within_hand` metrics are oracle and uninformative here.
- Local mlforge setup (`.claude/`, `CLAUDE.md`, `Makefile`, `contracts/`, `*.template`) exists on this machine only. The generated `Makefile` is CRLF, which GNU make usually rejects.

Checks last run: ruff on `dataset_v2` (new files), `pytest dataset_v2/tests` (86 passed, 9 skipped, last agent run), `python -m dataset_v2.export_js_constants --check`, `git diff --check`. Not run: JS tests (no Node), `make lint`, `make typecheck`, `make test-unit`, mypy.
