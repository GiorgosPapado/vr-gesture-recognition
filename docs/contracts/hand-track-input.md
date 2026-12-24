# Contract: hand-track input `hand-v1`

Status: frozen on 2026-12-13, after the validation runs and before the test split was scored. Any change to the features needs a new version and a new, unspent test set. Reference implementation: `dataset_v2/loader.py` (`recording_to_hand_v1`) and `dataset_v2/hand_contract.py`. A client must reproduce this exactly; the JavaScript port is `webxr/hand_features.js`, checked by `parity/test_hand_v1_parity.py`. Items marked **(measured)** come from the real data; see "Measurements" below.

## Input to the model

- **Shape:** `[1, 64, 198]`, float32, time-major (64 steps, 198 channels). Resampled from the segmented gesture (one start/stop-delimited recording).
- **Version tag:** `feature_version = "hand-v1"`. The training npz carries it (array `feature_version` and `meta.json`); it must go into the model metadata when a model is exported.
- **Channel order:** per hand, 96 rotation channels then 3 root channels (99); left block first, then right block. Names: `{side}_j{0..23}_q{x,y,z,w}`, then `{side}_root_{x,y,z}` (`feature_names(("local_rot", "global_pos"))`).
- **Normalisation:** none in the features. A scaler belongs to the model artifact.

## Which hand is filled

- The dataset has 11 left-hand classes, 11 right-hand classes and 2 two-hand classes (Teleportation, Zoom).
- **Client start rule (owner decision).** A one-hand gesture is started with that one hand's start pose; a two-hand gesture (Teleportation, Zoom) is started with **both hands** making the start gesture. Only the hand(s) that started the gesture are used. The block of a hand that did not start the gesture is exactly 0.
- This matches the data: in all 7,158 usable files a one-hand class has the other hand empty, and both two-hand classes have both hands (`v2-schema-audit.md`).
- A recording with no hand is rejected (no prediction).

## Joint rotations (96 channels per used hand)

- 24 joints, quaternions stored **xyzw**, **parent-relative** (each joint relative to its parent) in the recorder's bone frames. The per-joint `pos` in the files is a constant bind-pose table and is **not** a feature.
- Each quaternion is renormalised to unit length per frame.
- **Sign rule: causal continuity, all 24 joints, before resampling.** Per segment and per joint: frame 0 is unit-normalised and signed so its dot product with the fixed reference quaternion `REFERENCE_QUATS[side][joint]` is `>= 0` (a zero dot falls back to `w >= 0`, then to the first non-zero of `(x, y, z)` positive). Every later frame is unit-normalised and flipped so its dot product with the **previous canonicalised frame** is `>= 0` (a zero dot keeps the `w >= 0` sign). Each frame depends only on past frames, so a client can run it frame by frame. A zero-norm quaternion is replaced by the identity `(0,0,0,1)` before the rule. Rule id in the npz meta: `quaternion_rule = continuity_causal_ref`. The reference table and how it was derived are under "Measurements". The start frame of a segment is the first frame after the start gesture (same convention in training and serving). The per-frame `w >= 0` rule was rejected by measurement (see below).
- Joint names are not in the files; the order is a hypothesis (OVRSkeleton: 0 WristRoot, 1 ForearmStub, 2-5 Thumb0..3, 6-8 Index1..3, 9-11 Middle1..3, 12-14 Ring1..3, 15-18 Pinky0..3, 19-23 tips thumb to pinky). Mapping WebXR joints onto these is the job of a WebXR adapter, which is not built, and is unverified.

## Root trajectory (3 channels per used hand)

- Hand-root world position minus HMD world position, rotated by the **inverse HMD yaw only** (rotation about +y). The result is heading-invariant, gravity stays on y, and head pitch and roll do not change it. Units: metres.
- The orientation of the hand root relative to the head is not a feature (owner decision).
- HMD yaw = `atan2(fx, fz)` of the HMD forward axis `(0,0,1)` rotated by the HMD quaternion: `fx = 2(xz + wy)`, `fz = 1 - 2(x^2 + y^2)`. Inverse yaw applied to `d = root - hmd`: `x' = dx cos(yaw) - dz sin(yaw)`, `y' = dy`, `z' = dx sin(yaw) + dz cos(yaw)`. A hand straight ahead of the head is at `+z`.
- When the head looks nearly straight up or down (horizontal forward norm below `HEADING_MIN_HORIZONTAL = 1e-2`, i.e. pitch beyond about 89.4 degrees) the heading is undefined; those frames' heading is filled like dropout frames (linear interpolation of the horizontal forward components over the frame index, nearest held at the edges).
- A recording **without HMD rotation is rejected** (no yaw can be defined); it is counted with the other rejections.
- Meta: `root_frame = hmd_yaw_only`.

## Dropout and rejection

- A frame is **invalid** if the hand-root position or the HMD position is exactly `(0, 0, 0)` or the HMD rotation quaternion has zero norm (tracking loss shows as all-zero, not NaN) or, when serving, if the pose is null.
- Root and HMD positions (and the HMD heading) are filled by linear interpolation over the **frame index** from the nearest valid frames; before the first / after the last valid frame the nearest valid frame is held.
- Joint rotations are **not** dropout-filled. **(measured)** On dropout frames the rotations are bit-identical to the previous frame in 5,563 of 5,775 frames (the tracker holds them) and never zero, so there is nothing to repair.
- A used hand with **more than 50%** invalid frames (invalid = root or HMD) makes the recording rejected: training lists it under `problems` (`HandV1Rejected`); serving gives no prediction.
- Accepted segment range: 0.65 to 10 s (T 37 to 721 at the recorded rates). Outside it there is no prediction at serving time. The training builder does not enforce the range (all training files are inside it).

## Resampling

- Linear over the **normalised frame index** (not timestamps) to 64 steps; a single frame is repeated.
- Quaternion channels are **renormalised after interpolation**. All-zero blocks stay exactly 0.
- Recorded rates differ (median about 69 Hz, p5 36, minimum 12); index-based resampling ignores real time and assumes a uniform gesture pace.

## Coordinates

- Recorded in Unity: left-handed, +x right, +y up, +z forward; quaternions xyzw.
- WebXR conversion (for the adapter, not built): positions `(x,y,z) -> (x,y,-z)`; rotations `(x,y,z,w) -> (-x,-y,z,w)`; per-joint frame offsets map WebXR joint frames onto the recorder's bone frames, one table per hand (unverified, needs a device).

## Measurements (real data, 7,158 usable recordings; no file names)

- Built `[7135, 64, 198]` float32; **0 NaN, 0 inf**. 23 recordings (0.3%) were rejected for more than 50% invalid frames of a used hand (left and right hands both occur, Teleportation included). The date-grouped split files are not changed; those rows are simply absent from the npz.
- After resampling every used quaternion has norm 1 (min 0.99999994).
- Constant channels: the absent-hand blocks (all 99 per absent hand) plus 15 of 99 constant channels inside the used left block (joints whose rotation never changes, e.g. joint 1, 20 to 22).
- Per-joint rotation variance (left, used recordings; measured under the earlier per-frame `w >= 0` rule, so joint 0's 0.735 was sign noise): median 0.049, lowest at joints 1, 20, 21, 22. Not re-measured under the continuity rule.
- **Near `w = 0` (|w| < 0.1) frame rate: joint 0 (hand root) 100%**, every other joint at most 1%. Under a per-frame `w >= 0` rule, 38% of consecutive frames of joint 0 flip sign (dot product below 0) and the other 23 joints 0.0% (sample of every 10th recording, 714 files, 128,687 frame pairs). The trigger set in advance (>1% near `w = 0`) was met, so the causal continuity rule above was adopted for all joints.
- **Continuity rule** (same sample): consecutive-frame flip rate (dot < 0) is 0.0 for every joint, and the smallest consecutive dot is 0.65 (joint 10), so no frame pair is ambiguous; joint 0 has smallest dot 1.0 (its rotation is essentially constant, only its sign was noisy).
- **Frame-0 anchor.** A `w >= 0` start would still give joint 0 a random sign per recording (w is near 0 in every frame). Frame 0 is therefore signed against the fixed per-side, per-joint reference `REFERENCE_QUATS` (`dataset_v2/hand_contract.py`), derived from the train-split recordings only (2,627 left, 2,870 right) by `python -m dataset_v2.derive_sign_reference`: top eigenvector of the mean `q q^T` of all frames (recordings weighted equally), sign fixed by making its largest-magnitude component positive. Measured on all 7,158 recordings (diagnostic): a `w >= 0` frame 0 would disagree with the reference for joint 0 in 24.3% of left and 39.6% of right recordings (0.0% for joints 1 to 23), i.e. a coin flip; with the anchor, 0% of recordings have `|dot| < 0.1` with the reference for any joint, so the anchor is never ambiguous. The reference is a constant of the contract; changing it changes `hand-v1`.
- **Rejections after all rules (HMD rotation required, zero-norm HMD rotation as dropout, heading threshold 1e-2): 23** of 7,158, unchanged; no recording lacks HMD rotation.
- Rotation on dropout frames: see the dropout section.

## Out of scope here

- Controller track: `controller-track-input.md` (non-goal).
- Model export and ONNX metadata: `hand-v1-model.md`. WebXR adapter: not built.
- Legacy `v0-pos150` (24 joint positions plus root, 150 channels, 144 constant): **deprecated**, reproducible only behind `--feature-version v0-pos150` in `dataset_v2/loader.py`; not comparable with `hand-v1`.
