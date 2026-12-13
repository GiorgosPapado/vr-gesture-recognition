# v2 recordings: schema audit and controller gate

Phase P1 of `docs/plans/input-contracts-two-tracks.md`. Read-only; no data was written and no file name or host path appears here.

Reproduce: `python -m dataset_v2.schema_audit --recordings-root "$VRG_V2_RECORDINGS_ROOT" --out <summary.json>` (about 45 s with 6 workers). The audit covers every `usable_rows` recording of `dataset_v2/manifest.csv`: **7,158 files, 0 read errors**, all 24 classes present.

Limit: inside a list the key walk checks the keys of every element one level deep but descends fully into only a sample (first 3, last 2, middle). A key that appears only deep inside a few frames could be missed. The numeric checks (lengths, dropouts, bones, axes, timing) use all frames.

## Controller gate: NO-CONTROLLER-DATA

- Keys matching `controller|ctrl|grip|aim|trigger|button`: **none found in any of the 7,158 files** (0 matching key paths in the walked keys; see the limit above: deep keys inside list elements are only sampled). Wording: "no controller-named key found", not a proof that no controller information exists in some other field.
- Union of key paths: exactly the documented schema, **0 unexpected paths** (top level `class_name`, `class_ID`, `frameData`; under `frameData`: `left_hand`, `right_hand`, `left_hand_global`, `right_hand_global`, `hmd`, `timestamps`).
- Hand-root `*_hand_global` is not a controller stand-in (plan rule). The controller track has no training data in v2; the hand track goes on alone. Controller contract status: untrained, documents what the clients send today.

## Hand presence per class (files)

A hand's list is empty when that hand was not used. Every one-hand class has the other hand empty in every file (no exceptions); both two-hand classes have both hands in every file.

| Group | Classes | Files | Left present | Right present |
|---|---|---|---|---|
| Left* | 11 classes, 263 to 292 files each | 3,048 | all | none |
| Right* | 11 classes, 318 to 354 files each | 3,667 | none | all |
| Teleportation | 1 | 174 | all | all |
| Zoom | 1 | 269 | all | all |

Totals: left present in 3,491 files (3,048 + 443), right in 4,110 (3,667 + 443). No file has neither hand.

Per-class counts: LeftBack 282, LeftClick 275, LeftClose 283, LeftGrab 284, LeftHome 263, LeftInfinity 292, LeftOpenPalm 290, LeftPoint 268, LeftPush 266, LeftRotate 273, LeftScroll 272; RightBack 322, RightClick 318, RightClose 344, RightGrab 353, RightHome 327, RightInfinity 354, RightOpenPalm 333, RightPoint 327, RightPush 326, RightRotate 342, RightScroll 321.

## Array lengths

- `timestamps`, `hmd.pos`, `hmd.rotation`: length T in every file (T from 37 to 721 frames; p5 87, median 147, p95 309).
- A used hand: `*_hand`, `*_hand_global.pos`, `*_hand_global.rotation` all have length T. An unused hand: all three are length 0. No other length occurs.
- Every hand frame has exactly **24** joint positions and **24** joint quaternions (1,270,299 of 1,270,299 frames).

## Joints

- Count: **24**. The files carry no joint names (no name key at any depth). Names are therefore a hypothesis (plan Q7), not a finding.
- Hypothesis, unverified: the OVRSkeleton bone order (0 WristRoot, 1 ForearmStub, 2-5 Thumb0..3, 6-8 Index1..3, 9-11 Middle1..3, 12-14 Ring1..3, 15-18 Pinky0..3, 19-23 tips thumb to pinky). The bone-offset table below fits it: joints 0 and 1 sit at the origin, joints 6, 9 and 12 (finger bases) have the largest offsets (0.09 to 0.10 m), the five tips about 0.02 m.

## Finding that changes the feature definition: `pos` is a constant bind-pose table

- In **every** hand stream (7,601 of 7,601: 3,491 left + 4,110 right) the 24 `pos` vectors are **exactly identical in all frames** (coefficient of variation 0.0 for all joints, 0 joints vary).
- Across files there is **one** distinct table for the left hand and **one** for the right hand (per-joint norms, metres: j0 0, j1 0, j2 0.0254, j3 0.0249, j4 0.0325, j5 0.0338, j6 0.0991, j7 0.0379, j8 0.0243, j9 0.0957, j10 0.0429, j11 0.0276, j12 0.0906, j13 0.0390, j14 0.0266, j15 0.0422, j16 0.0457, j17 0.0307, j18 0.0203, j19-23 about 0.022 to 0.025). Left and right norms are equal.
- Reading: `pos` is the **parent-relative bone offset** (bind pose), not a tracked position. It carries no gesture information, and it is not root-relative (root-relative fingertip norms would be 0.1 m or more and would vary with the finger pose).
- The finger pose is in the joint **rotations**: `rotation` varies over time in 7,598 of 7,601 streams (3 are exactly constant). Joints with a rotation change above 0.05 (any component) per stream: median 5 of 24, p95 15. By class (median joints): LeftGrab/RightGrab 15, Infinity 13, Close and Rotate 11 to 12, Push 5, Click/Home/OpenPalm/Point/Back 0.
- Consequence for the current default features (`local_pos` + HMD-relative `global_pos`, 150 channels): 144 channels are constant (the static table, or zeros for an absent hand) and only the 6 root-minus-HMD channels move. The recorded baselines therefore score a root-trajectory plus hand-presence model. This needs an owner decision in P2 (plan Q2 widens: use `local_rot`, or compute joint positions by forward kinematics from the rotations and the bone table, before `hand-v1` is frozen). Not changed in P1.

## Dropout signatures

| Stream | Files | Non-finite frames | All-zero frames (files) | Repeated-previous frames (files) |
|---|---|---|---|---|
| hand `pos` (left, right) | 3,491 / 4,110 | 0 | 0 | repeated because constant (see above) |
| left hand-root position | 3,491 | 0 | 4,594 (96 files) | 4,934 (265) of 555,125 |
| right hand-root position | 4,110 | 0 | 5,108 (108 files) | 5,490 (202) of 715,174 |
| HMD position | 7,158 | 0 | 858 (5 files) | 3,906 (93) of 1,212,461 |

- No NaN or infinity anywhere.
- Tracking loss shows as an **all-zero root or HMD position** (about 0.8% of hand-root frames, 204 of 7,601 hand streams (2.7%) for the root; 5 files for the HMD), not NaN. With `global_pos = root - HMD`, a zero root frame becomes `-HMD` and a zero HMD frame becomes `+root`: both are spurious large jumps. The contract needs a dropout rule (P2).

## Bone lengths and axes

- Bone-length constancy: see the finding above (parent-relative, static). j0 max norm over all files: 0.0 (the hand root is the origin).
- HMD position per-axis mean (m): x 0.029, **y 1.520**, z -0.282 (std over files 0.30, 0.18, 0.53). The height axis is **y** (hands are on average 0.29 m below the HMD on y).
- Hand-root minus HMD, mean in the HMD's own frame (identity world frame, quaternion applied conjugate; x right, y up, z forward): left hand (-0.141, -0.256, +0.345), right hand (+0.140, -0.283, +0.347). Hands sit about 0.35 m in front (+z), 0.14 m to their own side (left = -x, right = +x) and 0.26 to 0.28 m below. This supports +z forward, +x right, +y up (Unity, left-handed), as assumed in the plan, and left/right on the expected sides. It is an average over frames, not a per-frame proof.

## Timestamps

- Monotonic in all files (0 non-monotonic, 0 with a zero step, 0 files shorter than 2 frames).
- Duration: 0.65 to 10.0 s (p5 1.5 s, median 3.0 s, p95 5.6 s).
- Frame rate (1 / median step): **median 69 Hz**, p5 35.8, p95 71.9, minimum 12.3, maximum 73.5. This differs from the 30 to 40 Hz in the `dataset_v2/loader.py` docstring.
- Frame count T ranges over 37 to 721 in the usable rows, wider than the 61 to 551 (1 to 8 s) range assumed in the plan.

## Open points for P2

1. `pos` is static: decide the hand feature set (rotations, forward kinematics, or root trajectory only) before `hand-v1` is frozen; fix-4 results change if the features change.
2. Per-frame dropout rule for all-zero root/HMD frames.
3. Update the frame-rate and frame-count ranges in the contract and the loader docstring.
4. Joint names remain unverified (Q7).
