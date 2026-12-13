"""Synthetic tests of the hand-v1 builder (docs/contracts/hand-track-input.md). No real data."""
import json

import numpy as np
import pytest

from dataset_v2 import loader
from dataset_v2.hand_contract import CHANNELS_PER_HAND, LEGACY_V0, N_CHANNELS, REFERENCE_QUATS

IDENT = np.array([0.0, 0.0, 0.0, 1.0])


def qmul(a, b):
    """Hamilton product of xyzw quaternions a * b."""
    ax, ay, az, aw = a
    bx, by, bz, bw = b
    return np.array([aw * bx + ax * bw + ay * bz - az * by, aw * by - ax * bz + ay * bw + az * bx,
                     aw * bz + ax * by - ay * bx + az * bw, aw * bw - ax * bx - ay * by - az * bz])


def yaw_q(theta):
    return np.array([0.0, np.sin(theta / 2), 0.0, np.cos(theta / 2)])


def pitch_q(theta):
    return np.array([np.sin(theta / 2), 0.0, 0.0, np.cos(theta / 2)])


def rot_y(v, theta):
    """Unity rotation of vectors (T, 3) by ``theta`` about +y (maps +z towards +x)."""
    c, s = np.cos(theta), np.sin(theta)
    return np.stack([v[:, 0] * c + v[:, 2] * s, v[:, 1], -v[:, 0] * s + v[:, 2] * c], axis=1)


def make_rec(T, sides=("left",), root=None, hmd_pos=None, hmd_rot=None, rots=None, seed=0):
    rng = np.random.RandomState(seed)
    t = np.arange(T, dtype=float)[:, None]
    rec = {"timestamps": np.arange(T) * 0.0145, "class_name": "X", "class_id": 0,
           "hmd_pos": np.tile([0.1, 1.5, -0.2], (T, 1)) if hmd_pos is None else hmd_pos,
           "hmd_rot": np.tile(IDENT, (T, 1)) if hmd_rot is None else hmd_rot}
    for side in ("left", "right"):
        if side not in sides:
            for k in ("pos", "rot", "gpos", "grot"):
                rec[f"{side}_{k}"] = None
            continue
        q = rng.randn(T, 24, 4) if rots is None else rots
        rec[f"{side}_pos"] = np.zeros((T, 24, 3))
        rec[f"{side}_rot"] = q
        rec[f"{side}_gpos"] = (np.array([0.2, 1.2, 0.3]) + t * [0.01, 0.02, 0.03]) if root is None else root
        rec[f"{side}_grot"] = np.tile(IDENT, (T, 1))
    return rec


def test_canonicalisation_sign_and_unit():
    q = np.random.RandomState(1).randn(50, 24, 4)
    a, b = loader.canonicalise_quaternions(q), loader.canonicalise_quaternions(-q)
    assert np.array_equal(a, b)
    assert np.all(a[..., 3] >= 0) and np.allclose(np.linalg.norm(a, axis=-1), 1.0)
    tie = loader.canonicalise_quaternions(np.array([[0.0, -3.0, 4.0, 0.0], [-1.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0]]))
    assert np.allclose(tie[0], [0, 0.6, -0.8, 0]) and np.allclose(tie[1], [1, 0, 0, 0])
    assert np.array_equal(tie[2], IDENT)  # zero norm -> identity


def smooth_quats(T, seed=0, near_w0=False):
    """Slowly rotating unit quaternions (T, 24, 4); ``near_w0`` puts them around a 180 degree rotation (w ~ 0)."""
    rng = np.random.RandomState(seed)
    axis = rng.randn(24, 3)
    axis /= np.linalg.norm(axis, axis=1, keepdims=True)
    ang = (np.pi if near_w0 else 0.5) + 0.02 * np.arange(T)[:, None] * (1 + rng.rand(24))[None]
    q = np.concatenate([np.sin(ang / 2)[..., None] * axis[None], np.cos(ang / 2)[..., None]], axis=-1)
    return q


def test_continuity_rule_is_causal_and_sign_invariant():
    q = smooth_quats(60, near_w0=True)
    ref = loader.canonicalise_sequence(q)
    assert np.all((ref[1:] * ref[:-1]).sum(-1) >= 0)  # no flips between consecutive frames (joint 0 near w = 0 too)
    assert np.all(ref[0, :, 3] >= 0) and np.allclose(np.linalg.norm(ref, axis=-1), 1.0)
    rng = np.random.RandomState(2)
    flipped = q * rng.choice([-1.0, 1.0], size=(60, 24, 1))  # arbitrary per-frame input signs
    assert np.allclose(loader.canonicalise_sequence(flipped), ref)
    assert np.array_equal(loader.canonicalise_sequence(-q), ref)  # whole-sequence negation
    cut = loader.canonicalise_sequence(q[:30])  # causal: a prefix gives the same frames
    assert np.array_equal(cut, ref[:30])
    # the old per-frame w >= 0 rule does flip sign on this near-w=0 data
    per_frame = loader.canonicalise_quaternions(q)
    assert np.any((per_frame[1:] * per_frame[:-1]).sum(-1) < 0)


def test_continuity_rule_edge_cases():
    one = loader.canonicalise_sequence(np.array([[[0.0, 0.0, 0.0, -2.0]]]))  # 1 frame, w < 0
    assert np.array_equal(one, [[[0.0, 0.0, 0.0, 1.0]]])
    seq = np.array([[[0.0, 0.0, 0.0, 0.0]], [[0.0, 0.6, 0.0, -0.8]], [[0.0, 0.0, 0.0, 0.0]]])  # zero quaternions
    out = loader.canonicalise_sequence(seq)
    assert np.array_equal(out[0], [[0, 0, 0, 1]]) and np.array_equal(out[2], [[0, 0, 0, 1]])
    assert np.allclose(out[1], [[0, -0.6, 0, 0.8]])  # dot with identity is 0.8 >= 0 -> sign chosen by continuity


def test_frame0_sign_is_anchored_to_the_reference():
    ref = np.asarray(REFERENCE_QUATS["left"])
    assert ref.shape == (24, 4) and np.allclose(np.linalg.norm(ref, axis=1), 1.0, atol=1e-5)
    rng = np.random.RandomState(4)
    q = smooth_quats(10, seed=9)
    # joint 0 reference is (0, 1, 0, 0): w ~ 0, so a w >= 0 anchor would be arbitrary there
    q[:, 0] = [0.0, 1.0, 0.0, 1e-3]
    q[:, 0] /= np.linalg.norm(q[:, 0], axis=-1, keepdims=True)
    outs = []
    for sign in (1.0, -1.0):
        qq = q * sign * rng.choice([-1.0, 1.0], size=(10, 24, 1))  # +-q input, any per-frame signs
        o = loader.canonicalise_sequence(qq, ref)
        assert np.all((o[0] * ref).sum(-1) >= 0)  # reference applied to frame 0
        outs.append(o)
    assert np.allclose(outs[0], outs[1])
    assert outs[0][0, 0, 1] > 0  # joint 0 follows the reference (+y), whatever the input sign
    # a quaternion orthogonal to the reference falls back to w >= 0
    o = loader.canonicalise_sequence(np.array([[[1.0, 0.0, 0.0, 0.0]], [[1.0, 0.0, 0.0, 0.0]]]), np.array([[0.0, 1.0, 0.0, 0.0]]))
    assert np.array_equal(o[0], [[1.0, 0.0, 0.0, 0.0]])


def test_builder_uses_the_side_reference():
    def unit(a):
        a = np.asarray(a)
        return a / np.linalg.norm(a, axis=-1, keepdims=True)

    ref_l, ref_r = unit(REFERENCE_QUATS["left"]), unit(REFERENCE_QUATS["right"])
    rots = np.tile(ref_l, (5, 1, 1))
    left = loader.recording_to_hand_v1(make_rec(5, sides=("left",), rots=-rots))  # input sign opposite to the reference
    assert np.allclose(left[:, :96], np.tile(ref_l.reshape(-1), (5, 1)), atol=1e-12)
    right = loader.recording_to_hand_v1(make_rec(5, sides=("right",), rots=-np.tile(ref_r, (5, 1, 1))))
    assert np.allclose(right[:, 99:195], np.tile(ref_r.reshape(-1), (5, 1)), atol=1e-12)


def test_q_and_minus_q_give_identical_features():
    rec = make_rec(30)
    rec2 = {**rec, "left_rot": -rec["left_rot"]}
    assert np.array_equal(loader.recording_to_hand_v1(rec), loader.recording_to_hand_v1(rec2))


def test_resample_renormalises_quaternions():
    T = 2
    rots = np.tile(IDENT, (T, 24, 1))
    rots[1] = [np.sin(np.pi / 4), 0, 0, np.cos(np.pi / 4)]  # 90 degrees about x
    s = loader.recording_to_hand_v1(make_rec(T, rots=rots))
    raw = loader.resample_linear(s, 5)
    mid = raw[2, :96].reshape(24, 4)
    assert np.all(np.linalg.norm(mid, axis=1) < 0.99)  # interpolation shrinks the norm
    fixed = loader.renormalise_hand_v1(raw)
    assert np.allclose(np.linalg.norm(fixed[:, :96].reshape(5, 24, 4), axis=-1), 1.0)
    assert np.array_equal(fixed[:, 99:], np.zeros((5, 99)))  # absent right hand stays exactly 0


def test_dropout_fill_is_exact_on_linear_trajectory():
    T = 12
    t = np.arange(T, dtype=float)[:, None]
    root = np.array([0.5, 1.0, 0.2]) + t * [0.01, -0.02, 0.03]
    hmd = np.tile([0.1, 1.5, -0.2], (T, 1))
    truth = root - hmd
    bad = root.copy()
    bad[[0, 4, 5, 6, 11]] = 0.0  # a run at the start, in the middle and at the end (edges held)
    s = loader.recording_to_hand_v1(make_rec(T, root=bad, hmd_pos=hmd))
    got = s[:, 96:99]
    mid = [3, 4, 5, 6, 7]
    assert np.allclose(got[mid], truth[mid], atol=1e-12)
    assert np.allclose(got[0], truth[1]) and np.allclose(got[11], truth[10])  # held at the edges


def test_hmd_dropout_is_filled_too():
    T = 9
    hmd = np.tile([0.1, 1.5, -0.2], (T, 1))
    hmd[3] = 0.0
    s = loader.recording_to_hand_v1(make_rec(T, hmd_pos=hmd))
    ref = loader.recording_to_hand_v1(make_rec(T))
    assert np.allclose(s, ref)


def test_more_than_half_invalid_is_rejected():
    T = 10
    root = np.ones((T, 3))
    root[:6] = 0.0
    with pytest.raises(loader.HandV1Rejected):
        loader.recording_to_hand_v1(make_rec(T, root=root))
    root[5] = 1.0  # exactly 50% invalid is still accepted
    assert loader.recording_to_hand_v1(make_rec(T, root=root)).shape == (T, N_CHANNELS)
    with pytest.raises(loader.HandV1Rejected):  # HMD lost for most frames
        loader.recording_to_hand_v1(make_rec(T, hmd_pos=np.zeros((T, 3))))
    with pytest.raises(loader.HandV1Rejected):  # no hand at all
        loader.recording_to_hand_v1(make_rec(T, sides=()))


def test_root_is_heading_invariant_and_yaw_only():
    T = 20
    rng = np.random.RandomState(3)
    root = rng.randn(T, 3) + [0.0, 1.0, 0.5]
    hmd = rng.randn(T, 3) * 0.1 + [0.0, 1.5, 0.0]
    hmd_rot = np.stack([qmul(yaw_q(0.3 + 0.05 * i), pitch_q(0.2)) for i in range(T)])
    base = loader.recording_to_hand_v1(make_rec(T, root=root, hmd_pos=hmd, hmd_rot=hmd_rot))
    th = 1.1  # rotate the whole scene about +y
    rot = np.stack([qmul(yaw_q(th), q) for q in hmd_rot])
    turned = loader.recording_to_hand_v1(make_rec(T, root=rot_y(root, th), hmd_pos=rot_y(hmd, th), hmd_rot=rot))
    assert np.allclose(base[:, 96:99], turned[:, 96:99], atol=1e-10)
    # yaw only: head pitch must not change the root; gravity stays on y
    flat = np.stack([yaw_q(0.3 + 0.05 * i) for i in range(T)])
    nopitch = loader.recording_to_hand_v1(make_rec(T, root=root, hmd_pos=hmd, hmd_rot=flat))
    assert np.allclose(base[:, 96:99], nopitch[:, 96:99], atol=1e-10)
    assert np.allclose(base[:, 97], (root - hmd)[:, 1])
    # a hand straight ahead of a head that has turned by 90 degrees sits at +z in the head frame
    s = loader.recording_to_hand_v1(make_rec(3, root=np.tile([1.0, 0, 0], (3, 1)), hmd_pos=np.tile([0, 0, 1e-9], (3, 1)),
                                             hmd_rot=np.tile(yaw_q(np.pi / 2), (3, 1))))
    assert np.allclose(s[0, 96:99], [0, 0, 1], atol=1e-6)


def test_hmd_without_rotation_is_rejected():
    rec = make_rec(10)
    rec["hmd_rot"] = None
    with pytest.raises(loader.HandV1Rejected, match="HMD rotation"):
        loader.recording_to_hand_v1(rec)


def test_zero_norm_hmd_rotation_is_a_dropout_frame():
    T = 9
    hmd_rot = np.tile(yaw_q(0.4), (T, 1))
    ref = loader.recording_to_hand_v1(make_rec(T, hmd_rot=hmd_rot))
    hmd_rot = hmd_rot.copy()
    hmd_rot[3] = 0.0
    got = loader.recording_to_hand_v1(make_rec(T, hmd_rot=hmd_rot))
    assert np.allclose(got, ref, atol=1e-12)  # filled, not read as the identity heading
    hmd_rot[:6] = 0.0  # more than 50% of the frames invalid
    with pytest.raises(loader.HandV1Rejected):
        loader.recording_to_hand_v1(make_rec(T, hmd_rot=hmd_rot))


def test_heading_is_filled_across_an_hmd_dropout_with_a_turned_head():
    T = 9
    yaws = 0.2 + 0.1 * np.arange(T)
    hmd = np.tile([0.1, 1.5, -0.2], (T, 1))
    hmd[3:6] = 0.0  # HMD lost; its rotation values are junk (identity) on those frames
    rot = np.stack([yaw_q(a) for a in yaws])
    rot[3:6] = IDENT
    root = np.tile([0.5, 1.2, 0.9], (T, 1))
    s = loader.recording_to_hand_v1(make_rec(T, root=root, hmd_pos=hmd, hmd_rot=rot))
    f4 = 0.5 * np.array([np.sin(yaws[2]), np.cos(yaws[2])]) + 0.5 * np.array([np.sin(yaws[6]), np.cos(yaws[6])])
    yaw4 = np.arctan2(f4[0], f4[1])
    d = np.array([0.5, 1.2, 0.9]) - [0.1, 1.5, -0.2]
    want = [d[0] * np.cos(yaw4) - d[2] * np.sin(yaw4), d[1], d[0] * np.sin(yaw4) + d[2] * np.cos(yaw4)]
    assert np.allclose(s[4, 96:99], want, atol=1e-12)
    assert not np.allclose(s[4, 96:99], d)  # not the identity heading


def test_pitch_near_90_degrees_is_filled_but_85_degrees_is_used():
    T = 7
    root = np.tile([0.3, 1.0, 0.8], (T, 1))
    base = np.tile(qmul(yaw_q(0.7), pitch_q(0.2)), (T, 1))
    ref = loader.recording_to_hand_v1(make_rec(T, root=root, hmd_rot=base))
    for deg, filled in ((89.9, True), (-89.9, True), (85.0, False), (-85.0, False)):
        rot = base.copy()
        rot[3] = qmul(yaw_q(2.5), pitch_q(np.deg2rad(deg)))  # a different heading on frame 3
        got = loader.recording_to_hand_v1(make_rec(T, root=root, hmd_rot=rot))
        if filled:  # no horizontal heading: frame 3 takes its neighbours' heading
            assert np.allclose(got[:, 96:99], ref[:, 96:99], atol=1e-12)
        else:  # still has a heading: frame 3 uses its own (yaw 2.5)
            assert not np.allclose(got[3, 96:99], ref[3, 96:99], atol=1e-3)
            assert np.allclose(got[[0, 6], 96:99], ref[[0, 6], 96:99], atol=1e-12)
    # yaw-only: a pitched head with the same heading gives the same root
    steep = np.tile(qmul(yaw_q(0.7), pitch_q(np.deg2rad(85.0))), (T, 1))
    assert np.allclose(loader.recording_to_hand_v1(make_rec(T, root=root, hmd_rot=steep))[:, 96:99], ref[:, 96:99], atol=1e-12)


def test_missing_hand_is_exactly_zero_and_sides_do_not_mix():
    rots = np.random.RandomState(5).randn(8, 24, 4)  # same rotations on whichever side is used
    left = loader.recording_to_hand_v1(make_rec(8, sides=("left",), rots=rots))
    right = loader.recording_to_hand_v1(make_rec(8, sides=("right",), rots=rots))
    both = loader.recording_to_hand_v1(make_rec(8, sides=("left", "right"), rots=rots))
    assert np.array_equal(left[:, CHANNELS_PER_HAND:], np.zeros((8, 99))) and np.any(left[:, :99] != 0)
    assert np.array_equal(right[:, :CHANNELS_PER_HAND], np.zeros((8, 99))) and np.any(right[:, 99:] != 0)
    assert np.array_equal(both[:, :99], left[:, :99]) and np.array_equal(both[:, 99:], right[:, 99:])


@pytest.mark.parametrize("T", [1, 2, 64, 721])
def test_frame_counts(T):
    s = loader.recording_to_hand_v1(make_rec(T))
    x = loader.renormalise_hand_v1(loader.resample_linear(s, 64))
    assert x.shape == (64, N_CHANNELS) and np.isfinite(x).all()


def _write(path, rec):
    def pose(p, q):
        return {"pos": [dict(zip("xyz", v.tolist())) for v in p], "rotation": [dict(zip("xyzw", v.tolist())) for v in q]}

    T = len(rec["timestamps"])
    fd = {"timestamps": rec["timestamps"].tolist(), "hmd": pose(rec["hmd_pos"], rec["hmd_rot"])}
    for side in ("left", "right"):
        if rec[f"{side}_pos"] is None:
            fd[f"{side}_hand"], fd[f"{side}_hand_global"] = [], {"pos": [], "rotation": []}
            continue
        fd[f"{side}_hand"] = [pose(rec[f"{side}_pos"][i], rec[f"{side}_rot"][i]) for i in range(T)]
        fd[f"{side}_hand_global"] = pose(rec[f"{side}_gpos"], rec[f"{side}_grot"])
    path.write_text(json.dumps({"class_name": "LeftClick", "class_ID": 1, "frameData": fd}), encoding="utf-8")


def test_json_round_trip_gives_known_values_and_legacy_flag(tmp_path):
    T = 17
    t = np.arange(T, dtype=float)[:, None]
    root = np.array([0.4, 1.0, 0.7]) + t * [0.01, 0.02, -0.03]  # linear in the frame index
    hmd = np.tile([0.1, 1.5, -0.2], (T, 1))
    ref_l = np.asarray(REFERENCE_QUATS["left"])
    rots = -np.tile(ref_l, (T, 1, 1))  # stored with the sign opposite to the reference
    rec = make_rec(T, sides=("left", "right"), root=root, hmd_pos=hmd, rots=rots)
    f = tmp_path / "r.json"
    _write(f, rec)
    arr, n, _ = loader.load_fixed(f, length=64)
    k = np.arange(64) * (T - 1) / 63.0  # frame index of each resampled step
    want_root = np.array([0.4, 1.0, 0.7]) + k[:, None] * [0.01, 0.02, -0.03] - [0.1, 1.5, -0.2]  # identity heading
    unit_l = ref_l / np.linalg.norm(ref_l, axis=-1, keepdims=True)
    assert n == T and arr.shape == (64, 198)
    assert np.allclose(arr[:, :96], np.tile(unit_l.reshape(-1), (64, 1)), atol=1e-6)  # sign anchored to the reference
    assert np.allclose(arr[:, 96:99], want_root, atol=1e-6)
    assert np.allclose(np.linalg.norm(arr[:, 99:195].reshape(64, 24, 4), axis=-1), 1.0, atol=1e-6)  # right block
    with pytest.warns(DeprecationWarning):  # the old 150-channel builder is still reproducible behind the flag
        old, _, _ = loader.load_fixed(f, length=64, feature_version=LEGACY_V0)
    ref = loader.resample_linear(loader.recording_to_series(loader.read_recording(f)), 64)
    assert old.shape == (64, 150) and np.allclose(old, ref, atol=1e-6)
    with pytest.raises(ValueError):
        loader.load_fixed(f, feature_version="hand-v2")
    with pytest.raises(ValueError):
        loader.load_fixed(f, features=("local_pos", "global_pos"))  # hand-v1 has fixed features


def test_rejection_lands_in_problems(tmp_path):
    _write(tmp_path / "ok.json", make_rec(12))
    _write(tmp_path / "bad.json", make_rec(12, hmd_pos=np.zeros((12, 3))))
    rows = [{"included": "True", "class_in_vocabulary": "True", "relative_path": n, "class_name_canonical": "LeftClick",
             "session_id": "s", "class_id": "1", "file_class_id": "1"} for n in ("ok.json", "bad.json")]
    X, y, _, _, paths, _, problems = loader.build_arrays(rows, str(tmp_path), length=8, workers=1)
    assert X.shape == (1, 8, 198) and paths == ["ok.json"]
    assert len(problems) == 1 and problems[0][0] == "bad.json" and problems[0][1].startswith("HandV1Rejected")


def test_cli_rejects_legacy_args_with_hand_v1(tmp_path):
    with pytest.raises(SystemExit):
        loader.main(["--recordings-root", str(tmp_path), "--out", str(tmp_path / "o.npz"), "--features", "local_pos"])


def test_render_val_only_shows_version_ablations_and_not_scored():
    from dataset_v2.render_baselines_md import render
    e = {"selected": {"C": 1.0}, "selected_on_grid_edge": False, "n_iter_reached": 12,
         "val": {"accuracy": 0.5, "macro_f1": 0.25}}
    r = {"test_scored": False, "feature_version": "hand-v1", "n_channels": 198, "n_features": 10, "feat_len": 16,
         "n": {"train": 1, "val": 2, "test": 3}, "seed": 0, "models": {"logreg": e},
         "hand_presence_baseline": {"val": {"accuracy": 0.1, "macro_f1": 0.04}},
         "majority_class_chance": {"val_accuracy": 0.04, "uniform_chance": 0.042},
         "ablation_root_only": {"n_channels": 6, "n_features": 96, "models": {"logreg": e}},
         "ablation_rotations_only": {"n_channels": 192, "n_features": 3072, "models": {"logreg": e}}}
    md = render(r)
    assert "hand-v1" in md and "test_scored: false" in md and "NOT scored" in md
    assert "| root_only |" in md and "| rotations_only |" in md


def test_render_test_scored_table_from_json(tmp_path):
    from dataset_v2.classes import CLASSES
    from dataset_v2.render_baselines_md import load_test_scored, render
    d = {"model": "logreg", "feature_version": "hand-v1", "channels": {"n_channels": 198}, "n_folds": 5,
         "n_dates_pool": 8, "n_pool": 100, "selected": {"C": 0.01},
         "cv": [{"param": {"C": 0.01}, "mean_macro_f1": 0.8}],
         "test": {"accuracy": 0.7, "macro_f1": 0.6,
                  "per_class_recall": {str(i): (0.1 if i == 1 else 0.9) for i in range(len(CLASSES))}}}
    (tmp_path / "test_scored_logreg.json").write_text(json.dumps(d), encoding="utf-8")
    e = {"selected": {"C": 1.0}, "selected_on_grid_edge": False, "n_iter_reached": 12,
         "val": {"accuracy": 0.5, "macro_f1": 0.25}}
    r = {"test_scored": False, "feature_version": "hand-v1", "n_channels": 198, "n_features": 10, "feat_len": 16,
         "n": {"train": 1, "val": 2, "test": 3}, "seed": 0, "models": {"logreg": e}}
    md = render(r, load_test_scored(tmp_path))
    assert "## Test (scored once)" in md and "## Main result (validation)" in md
    assert f"| logreg | C=0.01 | 0.800 | 0.700 | 0.600 | {CLASSES[1]} (0.10) |" in md
    assert "## Test (scored once)" not in render(r)
