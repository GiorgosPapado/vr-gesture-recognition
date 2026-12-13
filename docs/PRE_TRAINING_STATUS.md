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
| P5 test scoring (`grouped_cv --score-test`, CV selection then refit on train+val, test scored once per model) | **Logreg scored: test accuracy 0.888, macro-F1 0.876** (C=0.01; val 0.865, CV 0.891; `dataset_v2/results_hand_v1/test_scored_logreg.json`). **GRU: run was in progress when this was written; its result is NOT in the repo.** Do not rerun logreg or retune anything after seeing these numbers. If the GRU run is lost, rerunning it is allowed once (it was not completed, not re-tuned), and must be noted. Test is 2 dates / 926 recordings: wide uncertainty, date-grouped only. |
| P6 JS extractor `webxr/hand_features.js` | Written, with generated constants (`webxr/hand_contract.js` from `dataset_v2/export_js_constants.py`, drift-checked by `dataset_v2/tests/test_js_constants.py`). **Its 15 JS tests (`webxr/tests/hand_features.test.mjs`) have NOT been run: Node is not installed on the training PC.** Install Node >= 18, run `node --test webxr/tests/`, expect a possible first-run fix. |
| P7 parity (Python vs JS), P8 WebXR adapter | **Not started.** P7 needs Node. P8 device check stays NEEDS-HARDWARE. Use a float tolerance for parity (resampling differs from numpy by about 1e-16). |

The earlier 150-channel numbers (logreg about 0.48, GRU about 0.43) are superseded: those features were effectively root plus hand presence.

## Committed vs not

Everything up to the P4 results is committed and pushed on `pre-training-fixes`. The P5 logreg test result, the P6 JS extractor with its generator and tests, and this update are in the latest commit. The `/mlforge:init` files stay excluded locally via `.git/info/exclude` and must not be committed. Git history still contains an old username in a previous results file (not rewritten). No pull request has been opened.

## Next steps

1. Get the GRU test score (see the P5 row), add it to `dataset_v2/results_hand_v1/` and `docs/evaluation/hand-v1-baselines.md`, and regenerate `BASELINES.md` with test rows (the renderer currently has a val-only branch; check the scored branch).
2. Install Node >= 18 and run the P6 JS tests; fix any first-run failures.
3. P7: parity fixture in `parity/` (Python builder vs JS `buildHandV1` on the same recordings, float tolerance; real-recording tests env-gated, no real recording committed).
4. P8: WebXR adapter (WebXR 25-joint to the 24 recorded joints mapping, Unity<->WebXR conversion, gesture start rule: one hand for one-hand gestures, both hands for Teleportation and Zoom). Needs a headset.
5. Owner to confirm the GRU grid / epoch change reasoning (see the evaluation doc) and whether the CNN epoch cap should be raised.
6. Run the reviewers (ml-systems for the feature path, code-reviewer for the loader and audit) on any further diff, then open a pull request.

## Caveats to keep in every result

- Splits are **date-grouped**. There is no participant id, so participant independence is never claimed.
- Val is 2 dates, the test split is 2 dates (926 recordings in the npz), CV uses 8 dates; uncertainty is wide.
- The old test split is spent. Do not reuse old numbers or the legacy `training/components/ml` pipeline.
- Committed ONNX files have unknown provenance; do not use them as baselines.
- `within_hand` metrics are oracle and uninformative here.
- Local mlforge setup (`.claude/`, `CLAUDE.md`, `Makefile`, `contracts/`, `*.template`) exists on this machine only. The generated `Makefile` is CRLF, which GNU make usually rejects.

Checks last run: ruff on `dataset_v2` (new files), `pytest dataset_v2/tests` (86 passed, 9 skipped, last agent run), `python -m dataset_v2.export_js_constants --check`, `git diff --check`. Not run: JS tests (no Node), `make lint`, `make typecheck`, `make test-unit`, mypy.
