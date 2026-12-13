# Controller track: non-goal (NO-CONTROLLER-DATA)

Status: documented, no model input defined. Source: `docs/plans/input-contracts-two-tracks.md` (P1 gate).

## Gate result

- No controller-named key was **found** in the v2 recordings (the audit's key walk is sampled inside lists, so this is not a proof): no key matching `controller|ctrl|grip|aim|trigger|button` at any depth in any of the 7,158 usable recordings (0 unexpected key paths; `v2-schema-audit.md`).
- The hand-root `*_hand_global` pose is not a controller stand-in.
- The controller track therefore cannot be trained from this dataset. It is a non-goal of this plan; it would need new data and a separate plan.

## What the clients send today (not a contract)

- The existing clients send a controller-translation tensor of shape `[1, 3|4, T]` to their ONNX model (see `docs/ARCHITECTURE.md`, "Preprocessing comparison"). Which model and which exact preprocessing is shipped is not established by the repository.
- The v1 Zenodo controller data and `webxr/gesture_data_*.json` are out of scope. No committed ONNX file may be used as a baseline (unknown provenance).

## Rule

Until controller data exists and a plan is approved, no input shape, channel order or normalisation is defined or promised for a controller model.
