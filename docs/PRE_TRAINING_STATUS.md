# Pre-training fixes: status handover

Updated 2026-12-13. Branch `pre-training-fixes` (off `training-handover`). **Nothing is committed or pushed.** Plans: `docs/PRE_TRAINING_FIXES.md`, `docs/plans/input-contracts-two-tracks.md`. Setup and reproduce commands: `docs/TRAINING_HANDOVER.md`.

## Current state

| Item | State |
|---|---|
| Date-grouped split, sha256/duplicate checks, explicit paths, label-mismatch handling, pins, handover doc | Done (earlier fixes 2, 5, 6, 8, 12, 13). |
| P1 schema audit | Done. No controller data in any usable recording. The controller track is a **non-goal** (not trainable from this dataset). |
| `hand-v1` contract | Drafted (`docs/contracts/hand-track-input.md`) and built (`dataset_v2/hand_contract.py`, `loader.py`, `npz_layout.py`): 198 channels, rotation based. |
| P4 val-only re-run on `hand-v1` | Done. Logreg val macro-F1 0.865, LDA 0.899 (grid edge), GRU 0.897 +/- 0.004, CNN 0.865 +/- 0.002 (hit epoch cap); grouped CV logreg 0.891, GRU 0.925; hand-presence floor 0.038. Joint rotations carry the signal (root-only about 0.5). Details: `docs/evaluation/hand-v1-baselines.md`. |
| P5 test scoring | **Held** until the owner freezes `hand-v1`. Test is not scored anywhere. |
| JS extractor, parity fixture, WebXR adapter | **Not started.** |

The earlier 150-channel numbers (logreg about 0.48, GRU about 0.43) are superseded: those features were effectively root plus hand presence.

## Committed vs not

Nothing on this branch is committed. Working tree holds: modified `dataset_v2/*` (loader, baselines, deep_baseline, grouped_cv, renderer, tests, DATA_CARD, BASELINES.md, the two `*_results.json` now holding hand-v1 val-only results), new `dataset_v2/{hand_contract,npz_layout,schema_audit,derive_sign_reference}.py`, new tests, `dataset_v2/results_hand_v1/` (CV and deep ablation JSONs), `docs/contracts/`, `docs/evaluation/`, `docs/plans/`, and edits to `docs/ARCHITECTURE.md` and `docs/TRAINING_HANDOVER.md`. The `/mlforge:init` files stay excluded locally via `.git/info/exclude` and must not be committed. `manifest.csv` and `splits.csv` are CRLF from regeneration; verify `* text=auto` normalises them on commit. Git history still contains an old username in a previous results file (not rewritten).

## Next steps

1. Owner decisions: freeze (or change) `hand-v1`; confirm the GRU grid / epoch settings that were changed after seeing validation (see the evaluation doc); decide whether to extend the CNN epoch cap.
2. P5: score test once with `--score-test` and the selected settings, log it, no tuning afterwards; regenerate `BASELINES.md`.
3. Then the JS extractor, parity fixture in `parity/` and WebXR adapter.
4. Review, then commit in logical commits and push.

## Caveats to keep in every result

- Splits are **date-grouped**. There is no participant id, so participant independence is never claimed.
- Val is 2 dates, the test split is 2 dates (926 recordings in the npz), CV uses 8 dates; uncertainty is wide.
- The old test split is spent. Do not reuse old numbers or the legacy `training/components/ml` pipeline.
- Committed ONNX files have unknown provenance; do not use them as baselines.
- `within_hand` metrics are oracle and uninformative here.
- Local mlforge setup (`.claude/`, `CLAUDE.md`, `Makefile`, `contracts/`, `*.template`) exists on this machine only. The generated `Makefile` is CRLF, which GNU make usually rejects.

Checks last run (this update): ruff on `dataset_v2`, `pytest dataset_v2/tests`, `git diff --check`; see the final report of the session. Not run: `make lint`, `make typecheck`, `make test-unit`, mypy.
