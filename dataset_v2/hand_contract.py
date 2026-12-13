"""Constants of the ``hand-v1`` input contract (docs/contracts/hand-track-input.md). No logic.

Channel order per hand: 96 joint-rotation channels ``{side}_j{0..23}_q{x,y,z,w}`` then 3 root channels
``{side}_root_{x,y,z}``; left block first, then right block. A hand that did not start the gesture is all 0.
"""

HAND_V1 = "hand-v1"
LEGACY_V0 = "v0-pos150"  # deprecated: 144 of its 150 channels are constant (see docs/contracts/v2-schema-audit.md)
FEATURE_VERSIONS = (HAND_V1, LEGACY_V0)

N_JOINTS = 24
HAND_V1_FEATURES = ("local_rot", "global_pos")
LEGACY_FEATURES = ("local_pos", "global_pos")
N_STEPS = 64
CHANNELS_PER_HAND = N_JOINTS * 4 + 3  # 99
N_CHANNELS = 2 * CHANNELS_PER_HAND  # 198

MAX_INVALID_FRACTION = 0.5  # a used hand with more invalid frames than this is rejected
# Causal continuity: frame 0 of a segment gets the sign with a non-negative dot product with REFERENCE_QUATS[side][joint]
# (a zero dot falls back to w >= 0, then the first non-zero of x, y, z positive); each later frame is flipped to a
# non-negative dot product with the previous canonicalised frame.
QUATERNION_RULE = "continuity_causal_ref"
ROOT_FRAME = "hmd_yaw_only"  # (hand root - HMD) rotated by the inverse HMD yaw about +y
HEADING_MIN_HORIZONTAL = 1e-2  # HMD forward with a horizontal norm below this (looking ~straight up/down) has no heading

# Frame-0 sign anchors, xyzw, per side and joint. Derived from the TRAIN-split recordings only (date-grouped split,
# 2,627 left-hand and 2,870 right-hand recordings) by ``python -m dataset_v2.derive_sign_reference``: the top
# eigenvector of the mean of q q^T over all frames (each recording weighted equally), with its own sign fixed so that
# its largest-magnitude component is positive. A change of this table changes hand-v1 (bump the version).
REFERENCE_QUATS = {
    "left": (
        (-0.000000, 1.000000, 0.000000, -0.000000),
        (0.000000, 0.000000, 0.000000, 1.000000),
        (0.375387, -0.424584, 0.007779, 0.823864),
        (0.260604, -0.007588, -0.131596, 0.956405),
        (-0.082666, 0.066927, -0.033315, 0.993769),
        (0.082291, -0.061924, 0.024657, 0.994377),
        (0.028034, 0.013186, -0.165748, 0.985681),
        (-0.026110, 0.000188, -0.259807, 0.965308),
        (-0.016692, 0.024361, -0.084722, 0.995967),
        (-0.030443, 0.051739, -0.313830, 0.947579),
        (-0.012878, -0.001886, -0.500584, 0.865590),
        (-0.066010, -0.010181, -0.245306, 0.967142),
        (-0.088606, 0.081839, -0.365787, 0.922849),
        (-0.041518, -0.014875, -0.519300, 0.853453),
        (-0.018986, -0.029094, -0.311145, 0.949727),
        (-0.205735, 0.139461, -0.018197, 0.968449),
        (0.067421, 0.058716, -0.365124, 0.926656),
        (-0.076927, 0.017185, -0.496298, 0.864567),
        (0.001705, -0.046446, -0.294172, 0.954622),
        (0.000000, 0.000000, 0.000000, 1.000000),
        (0.000000, 0.000000, 0.000000, 1.000000),
        (-0.000000, -0.000000, 0.000000, 1.000000),
        (0.000000, -0.000000, -0.000000, 1.000000),
        (0.000000, -0.000000, 0.000000, 1.000000),
    ),
    "right": (
        (-0.000000, 1.000000, 0.000000, -0.000000),
        (0.000000, 0.000000, 0.000000, 1.000000),
        (0.375387, -0.424584, 0.007779, 0.823864),
        (0.263971, 0.001723, -0.134700, 0.955077),
        (-0.082914, 0.067206, -0.032509, 0.993756),
        (0.082783, -0.063064, 0.036557, 0.993898),
        (0.028765, 0.024491, -0.188664, 0.981315),
        (-0.026197, 0.000276, -0.257445, 0.965938),
        (-0.016743, 0.024448, -0.084439, 0.995988),
        (-0.031439, 0.055871, -0.337703, 0.939067),
        (-0.012912, -0.001889, -0.501820, 0.864873),
        (-0.066529, -0.010372, -0.249717, 0.965975),
        (-0.090307, 0.083119, -0.382926, 0.915589),
        (-0.041623, -0.014925, -0.520954, 0.852439),
        (-0.019217, -0.029159, -0.315922, 0.948142),
        (-0.206316, 0.139855, -0.018248, 0.968267),
        (0.066278, 0.052286, -0.379543, 0.921314),
        (-0.077448, 0.016909, -0.502571, 0.860894),
        (0.001730, -0.046480, -0.301319, 0.952388),
        (0.000000, -0.000000, 0.000000, 1.000000),
        (0.000000, 0.000000, -0.000000, 1.000000),
        (0.000000, -0.000000, -0.000000, 1.000000),
        (-0.000000, -0.000000, -0.000000, 1.000000),
        (-0.000000, 0.000000, 0.000000, 1.000000),
    ),
}
