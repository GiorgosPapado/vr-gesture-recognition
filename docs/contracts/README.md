# Input contracts

What each model input contains, how it is computed, and what the exported model expects.

| Document | Status | What it is |
|---|---|---|
| [`v2-schema-audit.md`](v2-schema-audit.md) | done | What the v2 recordings contain; the controller gate (NO-CONTROLLER-DATA); the finding that the 24 joint `pos` vectors are a constant bind-pose table |
| [`hand-track-input.md`](hand-track-input.md) | frozen (2026-12-13) | `hand-v1`: `[1, 64, 198]`, 24 joint rotations plus HMD-relative root per used hand. Built by `dataset_v2/loader.py` |
| [`hand-v1-model.md`](hand-v1-model.md) | artifact built, no client yet | Model `hand-v1-gru-r1`: ONNX I/O (`hand_v1` `[B,64,198]` to `logits`/`probabilities`), 24 classes, no reject class, uncalibrated, provenance, hashes, client status |
| [`controller-track-input.md`](controller-track-input.md) | non-goal | No controller data in the dataset; no model input defined |

Rules shared by all contracts:

- A contract is draft until the owner freezes it after the validation-only baselines. Numbers produced on the old 150-channel features are superseded and are not a baseline for `hand-v1`.
- Real recordings never enter the repository; committed fixtures are synthetic. Real-data checks are gated by the environment variables `VRG_V2_RECORDINGS_ROOT` and `VRG_V2_CHECK_FILE`.
- The test split is not scored until the feature set is frozen.
- Splits are date-grouped; no participant independence is claimed.
