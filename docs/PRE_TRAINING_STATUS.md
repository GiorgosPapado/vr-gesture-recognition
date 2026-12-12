# Pre-training fixes: status handover

Written 2026-12-12. Branch `pre-training-fixes` (off `training-handover`). **Nothing is committed or pushed.** Plan: `docs/PRE_TRAINING_FIXES.md`. Setup and reproduce commands: `docs/TRAINING_HANDOVER.md`.

## Done (uncommitted in the working tree)

| Fix | State |
|---|---|
| 2 date-grouped split | Done. 6/2/2 dates (train/val/test), seed 19, 5,143 / 1,086 / 929 recordings. `(root)` dropped. Reviewed. |
| 3 fresh test split | Gating done (`--score-test` on `baselines`, `deep_baseline`, `grouped_cv`). Test NOT scored yet. |
| 5 sha256 + duplicates | Done. 0 exact duplicate groups. Exact hashes only, no near-duplicates. |
| 6 explicit paths, hash failure | Done. `deep_baseline` requires `--baselines-json` and `--out`; missing or mismatched npz hash raises. |
| 7 within_hand metrics | Done, but oracle (uses the true hand group) and identical to 24-way accuracy on this data, because the hand group is always predicted correctly. Uninformative. |
| 8 label mismatch | Done, redefined (file `class_ID` is a legacy per-name id). 0 files excluded on the real data. |
| 9 mirror augmentation | None exists. Any future mirror must swap Left/Right via `classes.py`. |
| 10 bootstrap over all seeds | Done for `deep_baseline`. `baselines.py` bootstrap is single-seed (`n_seeds: 1` in its JSON). |
| 11 username scrub | Code redacts new provenance. The committed `deep_baseline_results.json` command was hand-redacted. Git history still contains the old value (not rewritten). |
| 12 pins | `dataset_v2/requirements.txt`. |
| 13 handover doc | `docs/TRAINING_HANDOVER.md` rewritten. |
| legacy mark | `training/components/ml/README.md`. |

Corrections to the plan (found in the data): the date is in the **file name** (`<Class> <n> <hash> <DD> <Month> <HH> <MM> <k>.json`), because the two numbers in the session folder name are hour and minute, so there are 10 dates, not 18. The in-file `class_ID` is not the global id.

Checks last run: ruff (`dataset_v2/ruff.toml`, via a separate install) pass; `pytest dataset_v2/tests` 54 passed; `git diff --check` clean. Not run: `make lint`, `make typecheck`, `make test-unit`, mypy.

## Fix 4: in progress

A validation-only run (no test scoring) with the widened tuning (logreg C up to 100, `max_iter` 5000; GRU `grouped_cv --epochs 60`) was started. Its outputs are in the session scratch folder, not the repo, and are lost if that is cleaned. Earlier run with the narrower grid (stale, for reference only), validation macro-F1: logreg 0.483 (best C at grid edge, unconverged), GRU 0.435 +/- 0.013 over 3 seeds, CNN 0.292, hand-presence-only 0.038, chance about 0.042. Grouped CV over 8 train+val dates: logreg 0.461, GRU 0.384.

Remaining for fix 4:
1. Re-run in order: `loader`, `baselines`, `deep_baseline --seeds 0 1 2 --epochs 60`, `grouped_cv --model logreg`, `grouped_cv --model gru --epochs 60`. Env vars `VRG_V2_RECORDINGS_ROOT` and `VRG_V2_CHECK_FILE` point at the rebuilt recordings and the Zenodo check file (see TRAINING_HANDOVER.md). Run `baselines` before `deep_baseline`.
2. Check `selected_on_grid_edge`, `n_iter_reached`, and `hit_epoch_cap_any_fold` in the outputs.
3. Score the test split **once**, with `--score-test`, using the selected settings. Log it. Do not tune after that.
4. Copy the final JSONs into `dataset_v2/` (this replaces the stale session-split results) and regenerate `BASELINES.md` (`render_baselines_md.py`).
5. Final review, then commit in logical commits and push `pre-training-fixes`. The `/mlforge:init` files are excluded locally via `.git/info/exclude` and must not be committed. `manifest.csv` and `splits.csv` are CRLF from the regeneration; `* text=auto` should normalize on commit, verify.

## Not started: fix 1 (input contracts)

Two tracks, each needs a client-compatible input contract (shape, channel order, units, resampling, normalisation) under `contracts/` or `docs/`:
- **Hand track:** the v2 loader builds 150 channels (24 joint positions per hand plus HMD-relative root, resampled to 64 steps). No client computes these. Needs a WebXR extractor and a parity fixture in `parity/`.
- **Controller track:** clients send a controller-translation tensor `[1,3|4,T]`. First check whether the v2 JSON carries controller poses. If not, record that and train the hand track only.

Next step agreed with the owner: plan this with the `mlforge:planner` agent after the push.

## Caveats to keep in every result

- Splits are **date-grouped**. There is no participant id, so participant independence is never claimed.
- The test split is 2 dates (929 recordings); CIs are very wide.
- The old test split is spent. Do not reuse old numbers or the legacy `training/components/ml` pipeline.
- Committed ONNX files have unknown provenance; do not use them as baselines.
- Local mlforge setup (`.claude/`, `CLAUDE.md`, `Makefile`, `contracts/`, `*.template`) exists on this machine only. The generated `Makefile` is CRLF, which GNU make usually rejects.
