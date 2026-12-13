"""Generates parity/fixtures/hand_v1.json: synthetic hand-v1 recordings (no real data), seeded and reproducible.

Needs: numpy and dataset_v2 (REFERENCE_QUATS). Run from the repo root:
    python parity/gen_hand_v1_fixtures.py          # rewrites the fixture
    python parity/gen_hand_v1_fixtures.py --check  # exit 1 if the committed fixture differs

Case format: {"name", "expect": "ok" | "rejected", "timestamps": [...] (irregular; the contract resamples by frame
index, so they must not matter), "rec": {hmd_pos, hmd_rot, left_rot, left_gpos, right_rot, right_gpos}} with
the same layout as the `rec` of webxr/hand_features.js. An absent hand is null. Dropouts are all-zero positions
(an all-zero HMD rotation for HMD rotation dropouts), the only form Python and JS both read from the recorder.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from dataset_v2.hand_contract import REFERENCE_QUATS  # noqa: E402

OUT = HERE / "fixtures" / "hand_v1.json"
SEED = 20240611


def _quat_mul(a, b):
    ax, ay, az, aw = a[..., 0], a[..., 1], a[..., 2], a[..., 3]
    bx, by, bz, bw = b[..., 0], b[..., 1], b[..., 2], b[..., 3]
    return np.stack([aw * bx + ax * bw + ay * bz - az * by, aw * by - ax * bz + ay * bw + az * bx,
                     aw * bz + ax * by - ay * bx + az * bw, aw * bw - ax * bx - ay * by - az * bz], axis=-1)


def _axis_angle(axis, angle):
    axis = axis / np.linalg.norm(axis, axis=-1, keepdims=True)
    return np.concatenate([axis * np.sin(angle / 2)[..., None], np.cos(angle / 2)[..., None]], axis=-1)


def hand_rotations(rng, T, side, flips="none"):
    """(T, 24, 4): reference pose composed with a smooth random walk. flips: none | random (q or -q per frame and
    joint, non-causal) | sparse (a few whole-frame flips)."""
    ref = np.array(REFERENCE_QUATS[side])
    walk = np.cumsum(rng.normal(0, 0.05, (T, 24, 3)), axis=0)
    angle = np.linalg.norm(walk, axis=-1) + 1e-9
    delta = _axis_angle(walk, angle)
    q = _quat_mul(delta, np.broadcast_to(ref, (T, 24, 4)))
    q = q * rng.uniform(0.5, 2.0, (T, 24, 1))  # un-normalised on purpose: the extractor must normalise
    if flips == "random":
        q = q * np.where(rng.random((T, 24, 1)) < 0.5, -1.0, 1.0)
    elif flips == "sparse":
        for t in rng.choice(T, size=max(1, T // 6), replace=False):
            q[t] = -q[t]
    return q


def hmd_track(rng, T, pitch=None):
    """HMD (pos, rot): slow yaw sweep plus small pitch/roll; `pitch` overrides the pitch per frame (radians)."""
    yaw = np.cumsum(rng.normal(0.02, 0.03, T)) + rng.uniform(-3, 3)
    pit = rng.normal(0, 0.1, T) if pitch is None else pitch
    roll = rng.normal(0, 0.05, T)
    qy = _axis_angle(np.tile([0.0, 1.0, 0.0], (T, 1)), yaw)
    qx = _axis_angle(np.tile([1.0, 0.0, 0.0], (T, 1)), pit)
    qz = _axis_angle(np.tile([0.0, 0.0, 1.0], (T, 1)), roll)
    rot = _quat_mul(_quat_mul(qy, qx), qz)
    pos = np.array([0.1, 1.6, -0.2]) + np.cumsum(rng.normal(0, 0.003, (T, 3)), axis=0)
    return pos, rot


def root_track(rng, hmd, T):
    return hmd + np.array([0.2, -0.3, 0.45]) + np.cumsum(rng.normal(0, 0.01, (T, 3)), axis=0)


def make_case(name, rng, T, sides=("left",), flips="none", pitch=None, expect="ok", drop=None, hmd_drop=None,
              hmd_rot_drop=None, no_hmd_rot=False):
    """drop: {side: [(start, stop), ...]} zeroed root frames; hmd_drop / hmd_rot_drop: [(start, stop)] runs."""
    hpos, hrot = hmd_track(rng, T, pitch)
    rec = {"hmd_pos": hpos, "hmd_rot": hrot, "left_rot": None, "left_gpos": None, "right_rot": None, "right_gpos": None}
    for side in sides:
        rec[f"{side}_rot"] = hand_rotations(rng, T, side, flips)
        rec[f"{side}_gpos"] = root_track(rng, hpos, T)
        for a, b in (drop or {}).get(side, []):
            rec[f"{side}_gpos"][a:b] = 0.0
    for a, b in hmd_drop or []:
        rec["hmd_pos"][a:b] = 0.0
    for a, b in hmd_rot_drop or []:
        rec["hmd_rot"][a:b] = 0.0
    if no_hmd_rot:
        rec["hmd_rot"] = None
    ts = np.cumsum(rng.uniform(0.005, 0.04, T))  # irregular, ignored by the contract
    return {"name": name, "expect": expect, "timestamps": ts.round(6).tolist(),
            "rec": {k: (None if v is None else v.round(5).tolist()) for k, v in rec.items()}}  # 5 dp: small file


def build_cases():
    rng = np.random.default_rng(SEED)
    both = ("left", "right")
    cases = []
    for T in (1, 2, 3, 64, 65, 150, 721):
        cases.append(make_case(f"left_T{T}", rng, T))
    cases += [
        make_case("both_hands", rng, 90, both),
        make_case("right_only", rng, 80, ("right",)),
        make_case("both_hands_long", rng, 250, both, flips="sparse"),
        make_case("q_flips_random_left", rng, 70, flips="random"),
        make_case("q_flips_sparse_both", rng, 120, both, flips="sparse"),
        make_case("dropout_start", rng, 80, drop={"left": [(0, 10)]}),
        make_case("dropout_middle", rng, 80, drop={"left": [(30, 45)]}),
        make_case("dropout_end", rng, 80, drop={"left": [(70, 80)]}),
        make_case("dropout_exactly_half", rng, 40, drop={"left": [(10, 30)]}),
        make_case("dropout_both_hands_different", rng, 100, both, drop={"left": [(5, 20)], "right": [(60, 70), (90, 100)]}),
        make_case("hmd_pos_dropout", rng, 90, both, hmd_drop=[(0, 4), (40, 50), (85, 90)]),
        make_case("hmd_rot_dropout", rng, 90, hmd_rot_drop=[(20, 30), (88, 90)]),
    ]
    T = 100
    sweep = np.deg2rad(np.concatenate([np.linspace(80, 89.95, 25), np.full(50, 89.9), np.linspace(89.95, -80, 25)]))
    cases.append(make_case("heading_degenerate_look_up", rng, T, pitch=sweep))
    cases.append(make_case("heading_degenerate_look_down", rng, T, pitch=-sweep))
    near = np.deg2rad(np.full(60, 89.3))  # horizontal forward norm about 0.0122, just above the threshold
    cases.append(make_case("heading_near_threshold_above", rng, 60, pitch=near))
    below = np.deg2rad(np.concatenate([np.full(30, 89.5), np.full(30, 60.0)]))  # horizontal norm 0.0087 < 1e-2 first
    cases.append(make_case("heading_near_threshold_below", rng, 60, pitch=below))
    cases.append(make_case("reject_heading_undefined_everywhere", rng, 60, pitch=np.deg2rad(np.full(60, 89.5)),
                           expect="rejected"))
    cases += [
        make_case("reject_no_hand", rng, 50, sides=(), expect="rejected"),
        make_case("reject_no_hmd_rotation", rng, 50, no_hmd_rot=True, expect="rejected"),
        make_case("reject_over_half_invalid", rng, 40, drop={"left": [(5, 27)]}, expect="rejected"),
        make_case("reject_second_hand_over_half", rng, 60, both, drop={"right": [(0, 40)]}, expect="rejected"),
        make_case("reject_hmd_drop_over_half", rng, 40, hmd_drop=[(0, 30)], expect="rejected"),
    ]
    return cases


def render():
    return json.dumps({"seed": SEED, "cases": build_cases()}, separators=(",", ":")) + "\n"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--check", action="store_true", help="fail if the committed fixture differs")
    args = ap.parse_args(argv)
    text = render()
    if args.check:
        return 0 if OUT.read_text(encoding="utf-8") == text else 1
    OUT.write_text(text, encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
