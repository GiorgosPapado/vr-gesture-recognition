# Pre-training fixes: status handover

Updated 2026-12-22 (see "Update 2026-12-21" below for the latest state; the table and sections after it were written 2026-12-13 and are kept for history). All work through the paper comparison is on `main` (history rewritten, hashes changed; see Branches below). Plans: `docs/PRE_TRAINING_FIXES.md`, `docs/plans/input-contracts-two-tracks.md`. Setup and reproduce commands: `docs/TRAINING_HANDOVER.md`.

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

## Update 2026-12-21

**Branches (verified 2026-12-22 after the history rewrite).** The owner rewrote the history of `main` and `paper-comparison-readme`: every commit hash changed, so any hash written before the rewrite no longer exists on `origin`. `origin/main` (`9058946`) now contains the whole `paper-comparison-readme` branch (paper comparison, README rewrite, public-readiness changes) plus the README summary, the WebXR demo CDN fix (PR #1) and the author-name change (PR #2); nothing on `origin/paper-comparison-readme` is missing from `main`. The stale pre-rewrite local copy of `paper-comparison-readme` was deleted on 2026-12-22 (tip `44eed63`); use `main` or a new branch off `origin/main`.

**Commit IDs after the rewrite.** `MODELS.md` and `docs/contracts/hand-v1-model.md` on `main` name the export commit `92b98c7ed673d42fb0c1314d78e4f5d65d34421f` (checked: it is an ancestor of `origin/main`). The pre-rewrite value `bb26597...` is gone from `main`. **Not fixable here:** `dataset_v2/deep_baseline_results.json` and `dataset_v2/results_hand_v1/deep_gru_*.json` record `git_commit` `08bf57ce28efdf4ff6dfe2127427cbe2337653b9`, which exists in no local or remote history; and the `hand-v1-gru-r1.json` sidecar / ONNX metadata (outside git) carry the pre-rewrite commit. Treat those as pre-rewrite IDs: the code is the same content under a different hash, but the old-to-new mapping was not recomputed. The model sidecar hashes (`.pt`, `.onnx`, npz sha256) are content hashes and are unaffected.

**Paper comparison (done, `docs/evaluation/paper-comparison.md`, JSONs in `dataset_v2/results_hand_v1/paper_comparison/`, module `dataset_v2/paper_comparison.py`, 9 tests).** 5 right-hand classes (Infinity, Scroll, Back, Grab, Point), train+val only, test never read. Accuracy, date-grouped 5-fold CV / random 70/30: hand-v1 logreg 0.974 / 0.992, hand-v1 GRU 0.971 / 0.994, position-only (paper-style) logreg 0.571 / 0.605, GRU 0.538 / 0.559; our sktime Rocket 0.733 and Catch22 0.727 (random 70/30) vs the paper's 0.692 and 0.753. After the paper's frame-0 subtraction all 72 joint-position channels are exactly 0 (measured on 1,455 recordings), so position-only features see only the 3 root channels; joint rotations are the improvement. Caveats: dataset version may differ from the paper's `.bin` data; the paper's split method is unknown; classifiers differ; the random-split numbers are not comparable with the headline date-grouped numbers. sktime ran only in a throw-away venv (scikit-learn 1.9.1, not the pinned 1.10.0); pins untouched. IndividualTDE and KNN not run. GRU had 3 seeds / 3 random splits.

**Public-readiness decisions (owner, 2026-12-21).** The repo is already publicly reachable. Done on `paper-comparison-readme`: removed the Word document `docs/VRController-Gesture Recognition.docx` (last edited by a co-author; still in git history) and the unreferenced `training/components/ml/src/model1.onnx` (still in history); kept the four paper figures with a credit line (not covered by the MIT licence); kept the four legacy `.onnx` files the clients load with an UNVERIFIED PROVENANCE notice in README and `MODELS.md`; added a "Data, licence and attribution" section to README and `dataset_v2/DATA_CARD.md` (owner confirmed the v2 JSON set is the Zenodo CC BY 4.0 release, DOI 10.5281/zenodo.8027807; weights licence "to be stated with the release").
**Open items for the owner.**
1. ~~Open and merge the `paper-comparison-readme` pull request.~~ Done: its content is on `main` (see Branches).
2. Upload the release assets (`.pt`, `.onnx`, sidecar `.json` from the `-final` model folder) as a GitHub pre-release, state the weights licence in the release notes, then give the release URL to be added to `MODELS.md` and the README ("release link to be added" today).
3. History rewrite: done by the owner (hashes changed). Not re-verified here: that the old username, e-mail address, Word document and `model1.onnx` blobs are gone from `origin` (a quick `git log --all -S` / `git rev-list --objects` check would confirm). Old commit links no longer resolve.
4. Confirm the GRU grid / epoch-change reasoning (still "to be confirmed by the owner" in `docs/evaluation/hand-v1-baselines.md`).
5. ~~`docs/TRAINING_HANDOVER.md` shows 60 epochs for `deep_baseline`~~ Fixed to 120 (matches README and the evaluation doc).
6. Verify the paper numbers and wording in README / DATA_CARD against the published version (taken from text pasted by the owner, not checked against Springer).
7. Branch `readme-paper-figures` no longer exists locally or on `origin`: nothing to do. Local branch `backup/pre-rewrite/training-handover` (old-history copy, tip `e5d3be9`) was deleted on 2026-12-22 with the owner's agreement. Its old objects stay in the local object store until git prunes them.
8. Engineering still open: P8 WebXR adapter (NEEDS-HARDWARE), idle/none handling and a confidence threshold in the clients, WebGL/WebGPU and headset-browser checks of the ONNX, `make lint` / `typecheck` / `test-unit` and mypy never run, CNN epoch cap, LDA never test-scored.

**Standing rules for whoever continues.** Never commit weights, secrets or host paths / the OS username (use placeholders and env vars). Do not add Co-Authored-By or other attribution lines to commits or PR descriptions (owner request). The test split is spent: never re-tune or rerun on it; ablations are never test-scored. The `/mlforge:init` files stay excluded locally and uncommitted. Forced pushes and merges on `main` are done by the owner. Claude cannot merge PRs.

**Related projects (same parent folder).** `spatial-vqa` and `spatial-captioning` have their own 2026-12-21 plan updates and handovers (image recovery, rule relaxation); nothing there is run yet. They are independent of this repo.

## Committed vs not (as of 2026-12-13, kept for history)

Everything through P7 (parity) and the test scores was committed and pushed on `pre-training-fixes`, since merged to `main`. The `/mlforge:init` files stay excluded locally via `.git/info/exclude` and must not be committed.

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

Checks last run (2026-12-21): `pytest dataset_v2/tests` 153 passed (agent run, before the docs-only public-readiness commit), ruff on the new files, `node --test webxr/tests/` 15 pass, `pytest parity --require-js` 11 passed / 8 skipped (skips not individually inspected), `python -m dataset_v2.export_js_constants --check`, `git diff --check`. Not run: `make lint`, `make typecheck`, `make test-unit`, mypy, the CI workflow itself, ruff format.
