## Plan: input contracts for the hand track; controller track documented as a non-goal (pre-training fix 1)

Full plan: it sets a client/model input contract, replaces the training features (train/serve skew), re-runs the fix-4 baselines and spends the test split once.

### Status
- **P1 done.** Gate = **NO-CONTROLLER-DATA**: no controller key in any of the 7,158 usable recordings (`docs/contracts/v2-schema-audit.md`). The controller track cannot be trained from this dataset. It is a documented non-goal, not a phase.
- **Audit finding.** The 24 joint `pos` vectors are one constant bind-pose table (parent-relative bone offsets) in every frame. 144 of the 150 channels of the current loader features are constant. The gesture is in the 24 joint rotations and in the root trajectory relative to the HMD. The fix-4 numbers so far (logreg about 0.48, GRU about 0.43 val macro-F1) therefore came from root trajectory plus hand presence. They are superseded and are not a baseline for `hand-v1`.
- **Owner decisions.** The hand features are the joint rotations (24 quaternions per used hand) plus the HMD-relative root trajectory. At serving time only the hand that started the gesture is used. The test split is not scored until the feature set is final.
- **P2/P3 built (2026-12-13).** Contract draft and the `hand-v1` builder exist. Deviations from the text below, measured in P3: the sign rule is the causal continuity rule with a per-joint frame-0 reference from train recordings (joint 0 has `|w| < 0.1` in every frame), a recording without HMD rotation is rejected, a zero-norm HMD rotation is a dropout frame, the heading threshold is 1e-2; 23 of 7,158 recordings are rejected. See `docs/contracts/hand-track-input.md`.
- **Protocol change, recorded for P4.** The GRU grid and epoch cap were changed after validation and CV results were seen: `weight_decay` grid (1e-5, 1e-4, 1e-3) -> (0, 1e-6, 1e-5, 1e-4); `grouped_cv` default epochs 60 -> 120. Details and the reason are in `docs/evaluation/hand-v1-baselines.md`; every GRU result must state it.
- **Measured.** Frame rate: median about 69 Hz, p5 36, minimum 12. T ranges from 37 to 721 frames (0.65 to 10 s). Tracking loss shows as an all-zero position: left root 4,594 frames in 96 files, right root 5,108 frames in 108 files, HMD 858 frames in 5 files. No NaN anywhere. Axes: Unity, left-handed, +z forward, +x right, +y up. Quaternions are stored xyzw.

### Objective
Define `hand-v1`, a hand-track input that a WebXR client can reproduce exactly, then:
- build it in `dataset_v2` as a versioned feature set;
- re-run fix 4 on it (val only);
- score the test split once after the owner freezes the features;
- port the features to JS with a parity test;
- add the WebXR adapter (device check is NEEDS-HARDWARE).

No model is exported in this plan.

### Framing
- Decision supported: which of 24 classes (`dataset_v2/classes.py`) a user performed after an explicit start/stop.
- Unit: one segmented recording.
- Metric: 24-way macro-F1 on the date-grouped split (6/2/2 dates), plus grouped CV over the 8 train+val dates. No participant independence is claimed.
- Baselines: logreg and GRU, both re-run on `hand-v1`. Reference floors: hand-presence-only 0.038, chance about 0.042.
- Ablations (val only): root-only and rotations-only, to show what the rotations add.
- Platform: WebXR with hand tracking, CPU. Language policy: not applicable.

### Reuse Audit
- `dataset_v2/loader.py` already has `local_rot` (xyzw) and `global_pos` in `FEATURE_DIMS`, plus `feature_names`, `resample_linear` and `save_npz`. Extend these. Do not write a second loader.
- `dataset_v2/baselines.py`:
  - `hand_presence` assumes a zero-filled half per hand. It still holds.
  - `local_pos_channels` and the `ablation_local_pos_only` key assume the 72+3 layout. Both must follow the npz meta instead.
- `dataset_v2/deep_baseline.py` and `grouped_cv.py`: reuse them as they are, with `--score-test` gating already in place.
- `dataset_v2/schema_audit.py`: reuse its readers for the P3 measurements.
- `render_baselines_md.py`: regenerate the baselines doc.
- `parity/` pattern: pytest calls `node <runner>.mjs`, with `VRG_NODE`, `VRG_REQUIRE_JS` and strict xfail. Reuse it.
- `webxr/gesture_engine.js`: leave it unchanged.
- Missing today:
  - a quaternion canonicaliser;
  - a dropout filler;
  - a HMD-frame transform;
  - a `feature_version` field in the npz meta;
  - any hand extractor in a client.

### File Structure
```
docs/contracts/README.md, hand-track-input.md, controller-track-input.md   new
dataset_v2/hand_contract.py          new     version id, channel names, joint table, constants (no logic)
dataset_v2/loader.py                 modify  hand-v1 builder (canonicalise, dropout fill, HMD frame), feature_version in meta;
                                             legacy 150-ch path kept behind an explicit flag, marked deprecated; docstring facts fixed
dataset_v2/baselines.py              modify  ablations driven by meta channel names (rotations-only, root-only)
dataset_v2/tests/test_hand_v1.py     new     synthetic tests for the builder
dataset_v2/BASELINES.md, *_results.json, DATA_CARD.md   modify (P4/P5 outputs, links)
docs/evaluation/hand-v1-baselines.md new     val results, then the single test result
webxr/hand_features.js               new     pure ES module: v2-shaped frameData -> Float32Array [1,64,198]
webxr/hand_input.js                  new     WebXR adapter -> v2-shaped frameData
parity/make_hand_fixture.py, fixtures/hand_*.json, hand_runner.mjs, test_hand_parity.py   new
parity/README.md, docs/ARCHITECTURE.md   modify  links
```

### Data Flow
- **Training:** v2 JSON -> `read_recording` -> hand-v1 builder, per used hand:
  1. dropout fill;
  2. root minus HMD, in the HMD frame;
  3. canonicalise each quaternion;
  4. resample to 64 steps.
  The result goes to the npz with `feature_version=hand-v1`.
- **Serving:** XRFrame -> `hand_input.js`, which selects the starting hand, maps joints, converts handedness and builds per-joint local rotations. Its output is v2-shaped `frameData`. `hand_features.js` turns that into `[1,64,198]`.
- **Parity:** the same v2-shaped JSON goes through Python and JS. The adapter has no recorded ground truth. Synthetic pose tests and the device check cover it.

### Contracts Touched
- **`hand-v1`** (`docs/contracts/hand-track-input.md`). Items marked (P3) are confirmed by measurement before the contract is frozen.
  - **Shape:** `[1, 64, 198]` float32, time-major. Per hand: 96 rotation channels, then 3 root channels. Left block first, then right.
  - **Channel order:** `feature_names(("local_rot","global_pos"))`, i.e. `{side}_j{0..23}_q{x,y,z,w}` then `{side}_root_{x,y,z}`.
  - **Quaternions:** stored xyzw, parent-relative joint rotations in the recorder's (OVR) bone frames. Each is renormalised to unit length.
  - **Sign canonicalisation:** applied per frame, before resampling. Make w >= 0. If w = 0, make the first non-zero of (x, y, z) positive. (P3) If more than 1% of frames fall within 0.1 of w = 0 for some joint, switch to the continuity rule: flip q to match the previous frame, with the first frame canonicalised. Record which rule is used.
  - **Resampling:** linear over the normalised frame index, not over timestamps; a single frame is repeated. Quaternion channels are renormalised after interpolation. Accepted segment range: 0.65 to 10 s. Outside that range there is no prediction.
  - **Root:** hand-root position minus HMD position, rotated by the inverse HMD **yaw only**, so it is heading-invariant and gravity stays on y. Units: metres. See Q3 for the alternative of world axes.
  - **Dropout:** a frame is invalid if its root or HMD position is exactly (0,0,0), or (serving) if the pose is null.
    - Invalid values are filled by linear interpolation over the frame index from the nearest valid frames; at the edges the nearest valid frame is held.
    - Rotations are filled the same way only if P3 shows that they freeze or zero out on those frames.
    - If more than 50% of a used hand's frames are invalid, the recording is rejected (training: listed in `problems`; serving: no prediction).
  - **Missing hand:** its whole 99-channel block is exactly 0. A zero quaternion is a sentinel, not a rotation.
  - **Normalisation:** none in the features. The scaler belongs to the model artifact.
  - **Coordinates:** recorded in Unity (left-handed, +z forward). Conversion from WebXR, done in the adapter only:
    - positions (x,y,z) -> (x,y,-z);
    - rotations (x,y,z,w) -> (-x,-y,z,w);
    - per-joint frame offsets to map WebXR joint frames onto OVR bone frames, one table per hand (P8).
  - **Hand selection:** only the hand that started the gesture; the other block is zero (see Q2 for two-hand classes).
  - **Joint table:** index -> OVR name (hypothesis) -> WebXR joint, or "none".
- **Legacy `v0-pos150`:** documented as deprecated and not used. Its numbers are not comparable with `hand-v1`.
- **Controller** (`controller-track-input.md`): non-goal. It records NO-CONTROLLER-DATA with counts, documents what the clients send today (`[1,3|4,T]`, linked to ARCHITECTURE.md) and defines no model input. The v1 Zenodo controller data and `webxr/gesture_data_*.json` are out of scope.
- **Model contract:** not yet. `hand-v1` must later go into the ONNX metadata.

### Acceptance Criteria
- [ ] The npz meta carries `feature_version`. Baselines, deep_baseline and grouped_cv refuse an npz without `feature_version`, or with a legacy one, unless given an explicit `--allow-legacy` flag.
- [ ] Unit tests on synthetic recordings:
  - q and -q produce identical features;
  - the dropout fill is exact on a known linear trajectory;
  - more than 50% invalid frames means a rejection;
  - an absent hand is exactly 0;
  - a heading rotation of the whole scene leaves the root channels unchanged;
  - left data lands in the left block;
  - T = 1, 2, 64 and 721 all work.
- [ ] The P3 report (no paths) gives:
  - the near-w=0 rate per joint and the rule chosen;
  - the rotation behaviour on dropout frames;
  - the per-joint rotation variance and which channels are constant;
  - the number of recordings rejected.
- [ ] P4: logreg, `deep_baseline --seeds 0 1 2 --epochs 60`, and `grouped_cv` (logreg and GRU) run on `hand-v1`, val only. Every output has `test_scored=false`, and `selected_on_grid_edge`, `n_iter_reached` and `hit_epoch_cap_any_fold` are checked and reported. The root-only and rotations-only ablations are reported. Results go to `docs/evaluation/hand-v1-baselines.md`.
- [ ] P5 runs only after the owner has frozen `hand-v1`. The test split is scored exactly once with the selected settings and the run is logged. No tuning afterwards. `BASELINES.md` is regenerated and the older results are marked superseded.
- [ ] Parity: |JS - Py| <= 1e-5 abs + 1e-5 rel on all fixtures, including:
  - frame counts 1, 2, 64 and >64;
  - one-hand and two-hand recordings;
  - q/-q flips;
  - dropout runs at the start, in the middle and at the end;
  - irregular timestamps;
  - a mirror check.
- [ ] An env-gated real-recording parity test (one left, one right, one two-hand recording) passes on the training PC before P7 is signed off.
- [ ] Adapter Node tests with synthetic XR poses pass: a known transform gives the expected v2 frame for both hands, dropouts are handled, and the starting-hand selection is correct.
- [ ] DoD: ruff (`dataset_v2/ruff.toml`, `parity/ruff.toml`), `pytest dataset_v2/tests parity` and `git diff --check` pass. mypy is reported as not run unless it gets configured. The device check is reported as **NEEDS-HARDWARE** until it has been done.

### Risks
- **Quaternion sign ambiguity.** q and -q are the same rotation but give different features, and interpolating across a flip passes through a non-rotation. Mitigation: one canonical rule in the contract, applied before resampling, with renormalisation; P3 measures the near-w=0 rate; q/-q tests in Python and in parity.
- **WebXR joint order and frames vs OVR are unverified.**
  - The file carries no joint names; the OVR order is a hypothesis.
  - WebXR has 25 joints with different anatomy and different joint-local axes.
  - Parent-relative rotations only match if the per-joint frame offsets are right, and an error is silent.
  - Mitigation: the joint table states the hypothesis; the offsets are calibrated and checked on device (P8, NEEDS-HARDWARE); Q4 keeps a fallback.
- **Left/right mirror.**
  - OVR left-hand bone axes are mirrored relative to the right hand.
  - A wrong side mapping silently swaps classes 0-10 and 11-21.
  - Mitigation: separate offset tables per hand, and mirror tests in parity and adapter.
- **Hand presence is still a strong cue.** Starting-hand-only serving keeps the cue consistent for one-hand classes but conflicts with the two-hand classes (Q2).
- **Hand orientation is not in the features.** Click, Home, OpenPalm, Point and Back show few moving joints (median 0). Their val F1 may stay low. P4 reports per-class F1 so the gap is visible (Q5).
- **Dropout fill invents motion** across long gaps. Mitigation: the 50% rejection rule; P3 reports the gap-length distribution.
- **Resampling.** Index-based resampling at 12 to 73 Hz assumes a uniform gesture pace. The rule is fixed in the contract and the parity test uses irregular timestamps.
- **Spending the test split.** It is scored only after the owner freezes `hand-v1` and only once. The ablations and the Q3 variant are chosen on val.
- **Float precision.** JS computes in float64 and casts at the end.
- **Data policy.** Committed fixtures are synthetic only; real-recording tests are env-gated.

### Reviews
- `mlforge:ml-systems-reviewer` on P2 to P4 and P6 to P8 (skew, contract fidelity, evaluation protocol).
- `mlforge:code-reviewer` on P3 and P7.
- Optional third: `mlforge:adversarial-reviewer` on P8.
- No portability check (CPU only).

### Implementation Order
Each phase is one `mlforge:developer` call. Every phase loads `rules/code-quality.md` and `rules/testing.md`. P1 is done.

1. **P2 Contracts (docs only).** Write `docs/contracts/README.md`, `hand-track-input.md` (draft `hand-v1`, with the P3 items marked) and `controller-track-input.md` (non-goal). Add links in ARCHITECTURE.md and DATA_CARD.md. The owner approves the draft before P3.
2. **P3 hand-v1 builder.**
   - Load `backend-conventions/references/ml-pipelines.md`.
   - Add `hand_contract.py`. Make the loader build `hand-v1` by default and write `feature_version`.
   - Keep the legacy builder behind an explicit flag with a deprecation warning.
   - Drive the baselines ablations from the meta. Fix the loader docstring (frame rate, T range, the static-`pos` finding).
   - Write the tests, run the measurements and set the P3 contract items.
   - `Effort: high`: quaternion conventions fail silently.
3. **P4 Re-run fix 4 on hand-v1, val only.**
   - Run the loader, then `baselines`, `deep_baseline --seeds 0 1 2 --epochs 60`, `grouped_cv --model logreg` and `grouped_cv --model gru --epochs 60`.
   - Also run a logreg-only val run for the Q3 variant and, if the owner agrees, for Q4.
   - Write `docs/evaluation/hand-v1-baselines.md`. The owner then freezes `hand-v1`.
4. **P5 Single test scoring.** Run `--score-test` once with the frozen settings. Copy the JSONs into `dataset_v2/`, regenerate `BASELINES.md` and append the result to the evaluation doc.
5. **P6 JS extractor.** Write `hand_features.js`: pure, no three.js or ort, float64 math, float32 output, the same canonicalisation, dropout and resampling rules.
6. **P7 Parity.** Fixture generator, runner and tests as in the acceptance criteria; update the README.
7. **P8 WebXR adapter.** Write `hand_input.js` and its Node tests. It covers:
   - the joint mapping;
   - handedness conversion and the per-joint offsets;
   - starting-hand selection;
   - segmentation (Q1);
   - dropouts;
   - a debug dump of a session as v2-shaped JSON.

   Device check: record each class a few times, run the loader on the dumps and compare per-channel distributions with training (**NEEDS-HARDWARE**; the owner or the main session runs it). Not wired into `webxr_vr_paint.html`. `Effort: high`.

Non-goal: controller-track training (NO-CONTROLLER-DATA). It would need new data and a separate plan.

### Open Questions
1. **Joint mapping to WebXR's 25 joints.** The OVR 24-joint order is unverified (no names in the files). ForearmStub and the thumb base likely have no WebXR equivalent. How should the per-joint frame offsets be calibrated: an open-hand pose against the dataset's median OpenPalm rotations, on device? Unmapped joints are filled with the canonical identity rotation by default.
2. **Gesture start/stop in WebXR, and two-hand classes.** Training used voice start/stop. Should the WebXR trigger be pinch-hold, a button or voice? Under the starting-hand rule, when are both blocks filled for Teleportation and Zoom: (a) both hands make the start gesture, (b) the second hand moves above a threshold, (c) the two-hand classes are excluded from the WebXR model? Recommended: (a).
3. **Root frame.** The default is HMD-relative in a yaw-aligned frame (heading-invariant). The alternative is world axes, as before. P4 compares both with logreg on val. Confirm the default.
4. **Portability fallback.** Should P4 also run a logreg val check of forward-kinematics joint positions (rotations plus the bone table)? WebXR gives those directly, without per-joint frame offsets. Recommended: yes, before freezing. It is information for the owner only; `hand-v1` stays rotation-based unless the owner changes it.
5. **Hand orientation.** Leave the root rotation out (owner decision), or add the HMD-relative root quaternion if P4 shows the static-hand classes stay weak? Default: leave it out.
6. **Real recording as a parity fixture** (CC BY 4.0, with attribution)? Default: no; those tests stay env-gated.

Approval is the only question left. On approval, the `mlforge:developer` agent builds it phase by phase, starting with P2.
