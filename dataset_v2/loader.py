"""Loader for VRGestures v2 recordings (numpy only) and exporter to the generic npz format.

Recording schema (inspected on real files; see docs/contracts/v2-schema-audit.md)::

    {"class_name": str, "class_ID": int,
     "frameData": {
        "right_hand": [frame, ...], "left_hand": [frame, ...],      # one frame per timestamp; the hand that was
        "hmd": {"pos": [xyz...], "rotation": [xyzw...]},             # not used is an EMPTY list (len 0)
        "right_hand_global": {"pos": [...], "rotation": [...]},     # one pose per frame (empty if hand unused)
        "left_hand_global":  {"pos": [...], "rotation": [...]},
        "timestamps": [float, ...]}}   # seconds; median ~69 Hz (p5 36, min 12), T = 37..721 frames (0.65..10 s)
    frame = {"pos": [24 x {x,y,z}], "rotation": [24 x {x,y,z,w}]}  # 24 joints, parent-relative

Audit finding: the per-joint ``pos`` are ONE constant bind-pose table (parent-relative bone offsets), identical in
every frame, so they carry no gesture information. The gesture is in the joint ``rotation`` (xyzw, Unity,
left-handed) and in the hand-root trajectory relative to the HMD. ``*_global`` is the hand root pose in
world/tracking space and ``hmd`` the headset pose. Tracking loss shows as an all-zero root or HMD position.
Single-hand gestures fill one hand; Teleportation and Zoom were recorded with both hands present. A hand that
did not start the gesture is an empty list and is zero-filled.

Feature versions (``--feature-version``; the npz records it as ``feature_version``)::

    hand-v1     DEFAULT. Per hand 24 joint quaternions (96) + HMD-relative root (3) = 99; left block then right
                block, 198 channels. Dropout fill, yaw-only HMD frame, causal quaternion sign continuity and
                post-resample renormalisation; recordings with > 50% invalid frames of a used hand are rejected.
                Contract: docs/contracts/hand-track-input.md and dataset_v2/hand_contract.py.
    v0-pos150   DEPRECATED, kept only to reproduce old results: local_pos + global_pos(hmd-relative), 150 channels
                (144 constant). Not comparable with hand-v1.

CLI (streams files with a multiprocessing pool; only a few files are in memory at a time)::

    python -m dataset_v2.loader --manifest dataset_v2/manifest.csv --recordings-root <root> --out <dir>/vrgestures_v2.npz
"""
import argparse
import csv
import json
import os
import warnings
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from .hand_contract import (
    CHANNELS_PER_HAND,
    FEATURE_VERSIONS,
    HAND_V1,
    HAND_V1_FEATURES,
    HEADING_MIN_HORIZONTAL,
    LEGACY_FEATURES,
    MAX_INVALID_FRACTION,
    N_CHANNELS,
    N_JOINTS,
    QUATERNION_RULE,
    REFERENCE_QUATS,
    ROOT_FRAME,
)

FEATURE_DIMS = {"local_pos": N_JOINTS * 3, "local_rot": N_JOINTS * 4, "global_pos": 3, "global_rot": 4}
DEFAULT_FEATURES = HAND_V1_FEATURES
_ROT = N_JOINTS * 4  # rotation channels per hand in hand-v1


class HandV1Rejected(ValueError):
    """A recording that cannot be turned into hand-v1 features (too many invalid frames, no usable hand)."""


def read_recording(path):
    """Parse one JSON. Returns dict with timestamps (T,), per hand arrays and hmd pose, all float64.

    keys: timestamps, left_pos (T,24,3)|None, left_rot (T,24,4)|None, left_gpos (T,3)|None, left_grot (T,4)|None,
    same for right_*, hmd_pos (T,3), hmd_rot (T,4)|None (None when the file has no HMD rotation), class_name,
    class_id."""
    with open(path, "r", encoding="utf-8") as f:
        d = json.load(f)
    fd = d["frameData"]
    ts = np.asarray(fd["timestamps"], dtype=np.float64)
    T = len(ts)

    def xyz(lst, keys):
        return np.asarray([[p[k] for k in keys] for p in lst], dtype=np.float64)

    out = {"timestamps": ts, "class_name": d.get("class_name"), "class_id": d.get("class_ID"),
           "hmd_pos": xyz(fd["hmd"]["pos"], "xyz") if fd["hmd"]["pos"] else np.zeros((T, 3)),
           "hmd_rot": xyz(fd["hmd"]["rotation"], "xyzw") if fd["hmd"].get("rotation") else None}
    for side in ("left", "right"):
        frames = fd[f"{side}_hand"]
        g = fd[f"{side}_hand_global"]
        if len(frames) == 0:
            for k in ("pos", "rot", "gpos", "grot"):
                out[f"{side}_{k}"] = None
            continue
        out[f"{side}_pos"] = np.asarray([[[j["x"], j["y"], j["z"]] for j in fr["pos"]] for fr in frames])
        out[f"{side}_rot"] = np.asarray([[[j["x"], j["y"], j["z"], j["w"]] for j in fr["rotation"]] for fr in frames])
        out[f"{side}_gpos"] = xyz(g["pos"], "xyz")
        out[f"{side}_grot"] = xyz(g["rotation"], "xyzw")
    return out


def recording_to_series(rec, features=LEGACY_FEATURES, hmd_relative=True):
    """LEGACY (v0-pos150) builder -> (T, C) float64, C = 2 * sum(FEATURE_DIMS[f]); left block first, absent hand 0.

    Deprecated: no dropout handling, no quaternion canonicalisation. Use ``recording_to_hand_v1``."""
    T = len(rec["timestamps"])
    blocks = []
    for side in ("left", "right"):
        for f in features:
            dim = FEATURE_DIMS[f]
            if rec[f"{side}_pos"] is None:
                blocks.append(np.zeros((T, dim)))
                continue
            if f == "local_pos":
                a = rec[f"{side}_pos"].reshape(T, -1)
            elif f == "local_rot":
                a = rec[f"{side}_rot"].reshape(T, -1)
            elif f == "global_pos":
                a = rec[f"{side}_gpos"] - (rec["hmd_pos"] if hmd_relative else 0.0)
            elif f == "global_rot":
                a = rec[f"{side}_grot"]
            else:
                raise ValueError(f"unknown feature {f!r}; choose from {sorted(FEATURE_DIMS)}")
            blocks.append(np.asarray(a, dtype=np.float64).reshape(T, dim))
    return np.concatenate(blocks, axis=1)


def feature_names(features=DEFAULT_FEATURES):
    names = []
    for side in ("left", "right"):
        for f in features:
            if f == "local_pos":
                names += [f"{side}_j{j}_{a}" for j in range(N_JOINTS) for a in "xyz"]
            elif f == "local_rot":
                names += [f"{side}_j{j}_q{a}" for j in range(N_JOINTS) for a in "xyzw"]
            elif f == "global_pos":
                names += [f"{side}_root_{a}" for a in "xyz"]
            else:
                names += [f"{side}_root_q{a}" for a in "xyzw"]
    return names


def canonicalise_quaternions(q):
    """Unit-normalise xyzw quaternions (..., 4) and fix the sign: w >= 0; if w == 0 the first non-zero of
    (x, y, z) is made positive. A zero-norm quaternion becomes the identity (0, 0, 0, 1)."""
    q = np.asarray(q, dtype=np.float64)
    n = np.linalg.norm(q, axis=-1, keepdims=True)
    ok = n > 1e-12
    q = np.where(ok, q / np.where(ok, n, 1.0), np.array([0.0, 0.0, 0.0, 1.0]))
    xyz = q[..., :3]
    first = np.argmax(xyz != 0, axis=-1)
    lead = np.take_along_axis(xyz, first[..., None], axis=-1)[..., 0]
    flip = (q[..., 3] < 0) | ((q[..., 3] == 0) & (lead < 0))
    return np.where(flip[..., None], -q, q)


def canonicalise_sequence(q, reference=None):
    """Causal continuity sign rule for a segment of xyzw quaternions (T, ..., 4), time on axis 0.

    Frame 0: unit-normalised; with ``reference`` (broadcastable to q[0], e.g. (24, 4)) the sign is chosen so the dot
    product with the reference is >= 0, a zero dot keeps the w >= 0 sign (tie-break as ``canonicalise_quaternions``);
    without a reference frame 0 is simply w >= 0. Every later frame is unit-normalised and flipped so its dot product
    with the previous *canonicalised* frame is >= 0 (a zero dot keeps the w >= 0 sign). Each frame depends only on the
    past, so a client can run it frame by frame."""
    out = canonicalise_quaternions(q)
    if reference is not None:
        dot = (out[0] * np.asarray(reference, dtype=np.float64)).sum(-1)
        out[0] = np.where((dot < 0)[..., None], -out[0], out[0])
    for t in range(1, len(out)):
        flip = (out[t] * out[t - 1]).sum(-1) < 0
        out[t] = np.where(flip[..., None], -out[t], out[t])
    return out


def renormalise_hand_v1(x):
    """Re-normalise the quaternion channels of a hand-v1 array (..., 198) after interpolation. An all-zero
    quaternion (absent hand, padding) stays zero."""
    x = np.array(x, dtype=np.float64, copy=True)
    for h in range(2):
        q = x[..., h * CHANNELS_PER_HAND:h * CHANNELS_PER_HAND + _ROT].reshape(*x.shape[:-1], N_JOINTS, 4)
        n = np.linalg.norm(q, axis=-1, keepdims=True)
        q = q / np.where(n > 1e-12, n, 1.0)
        x[..., h * CHANNELS_PER_HAND:h * CHANNELS_PER_HAND + _ROT] = q.reshape(*x.shape[:-1], _ROT)
    return x


def fill_invalid(arr, bad):
    """(T, C) with rows ``bad`` (bool (T,)) replaced by linear interpolation over the frame index from the nearest
    valid rows; before the first / after the last valid row the nearest valid row is held. Needs >= 1 valid row."""
    bad = np.asarray(bad, dtype=bool)
    if not bad.any():
        return arr
    good = np.flatnonzero(~bad)
    if good.size == 0:
        raise HandV1Rejected("no valid frame to fill from")
    out = np.array(arr, dtype=np.float64, copy=True)
    idx = np.flatnonzero(bad)
    for j in range(out.shape[1]):
        out[idx, j] = np.interp(idx, good, out[good, j])
    return out


def hmd_yaw(hmd_rot, hmd_invalid):
    """Per-frame HMD yaw (T,) about +y: atan2(fx, fz) of the rotated forward axis (0, 0, 1) (Unity, +z forward).
    The horizontal forward components are filled over ``hmd_invalid`` frames and frames looking straight up or
    down (horizontal forward norm below ``HEADING_MIN_HORIZONTAL``), then the angle is taken, so the yaw never
    jumps across a dropout. ``hmd_rot`` is required (a recording without HMD rotation is rejected by the caller)."""
    if hmd_rot is None:
        raise HandV1Rejected("no HMD rotation")
    q = canonicalise_quaternions(hmd_rot)
    x, y, z, w = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    f = np.stack([2 * (x * z + w * y), 1 - 2 * (x * x + y * y)], axis=1)
    bad = np.asarray(hmd_invalid, dtype=bool) | (np.linalg.norm(f, axis=1) < HEADING_MIN_HORIZONTAL)
    f = fill_invalid(f, bad)
    return np.arctan2(f[:, 0], f[:, 1])


def hand_root_in_hmd_frame(root, hmd_pos, yaw):
    """(root - hmd) rotated by the inverse HMD yaw about +y: x' = dx cos - dz sin, z' = dx sin + dz cos, y kept."""
    d = root - hmd_pos
    c, s = np.cos(yaw), np.sin(yaw)
    return np.stack([d[:, 0] * c - d[:, 2] * s, d[:, 1], d[:, 0] * s + d[:, 2] * c], axis=1)


def recording_to_hand_v1(rec):
    """hand-v1 builder -> (T, 198) float64 at the recording's own frame count (not yet resampled).

    Per used hand (unused: 99 zeros): a frame is invalid if its root or the HMD position is exactly (0, 0, 0) or the
    HMD rotation has zero norm; root and HMD positions are filled from valid frames, the root is expressed in the
    yaw-only HMD frame, quaternions get the causal continuity sign rule with the per-joint frame-0 reference
    (rotations are not dropout-filled). More than 50% invalid frames of a used hand, a recording without HMD
    rotation, or no used hand raises ``HandV1Rejected``."""
    T = len(rec["timestamps"])
    hmd = rec["hmd_pos"]
    if rec.get("hmd_rot") is None:
        raise HandV1Rejected("no HMD rotation")
    hmd_bad = ~np.any(hmd != 0, axis=1) | (np.linalg.norm(rec["hmd_rot"], axis=1) < 1e-12)
    used = [s for s in ("left", "right") if rec[f"{s}_pos"] is not None]
    if not used:
        raise HandV1Rejected("no hand present")
    hmd_ok = None
    blocks = []
    for side in ("left", "right"):
        if side not in used:
            blocks.append(np.zeros((T, CHANNELS_PER_HAND)))
            continue
        root = rec[f"{side}_gpos"]
        bad = ~np.any(root != 0, axis=1) | hmd_bad
        frac = float(bad.mean())
        if frac > MAX_INVALID_FRACTION:
            raise HandV1Rejected(f"{side} hand: {frac:.2f} of frames invalid (> {MAX_INVALID_FRACTION})")
        if hmd_ok is None:
            hmd_ok = (fill_invalid(hmd, hmd_bad), hmd_yaw(rec["hmd_rot"], hmd_bad))
        root = fill_invalid(root, ~np.any(root != 0, axis=1))
        rot = canonicalise_sequence(rec[f"{side}_rot"], REFERENCE_QUATS[side]).reshape(T, _ROT)
        blocks.append(np.concatenate([rot, hand_root_in_hmd_frame(root, hmd_ok[0], hmd_ok[1])], axis=1))
    out = np.concatenate(blocks, axis=1)
    if out.shape != (T, N_CHANNELS):
        raise HandV1Rejected(f"unexpected feature shape {out.shape}")
    return out


def resample_linear(arr, length):
    """(n, C) -> (length, C) by linear interpolation over normalised time; n == 1 is repeated."""
    n = arr.shape[0]
    if n == 0:
        raise ValueError("empty recording")
    if n == 1:
        return np.repeat(arr, length, axis=0)
    src = np.linspace(0.0, 1.0, n)
    dst = np.linspace(0.0, 1.0, length)
    return np.stack([np.interp(dst, src, arr[:, j]) for j in range(arr.shape[1])], axis=1)


def pad_crop(arr, length):
    """(n, C) -> (length, C): crop to the first ``length`` frames or zero-pad at the end."""
    out = np.zeros((length, arr.shape[1]), dtype=arr.dtype)
    m = min(arr.shape[0], length)
    out[:m] = arr[:m]
    return out


def check_feature_version(feature_version, features=None):
    """Validate the version; warn (DeprecationWarning) for the legacy builder. Returns the legacy feature tuple
    to use (``features`` or LEGACY_FEATURES) for v0-pos150, or HAND_V1_FEATURES for hand-v1."""
    if feature_version not in FEATURE_VERSIONS:
        raise ValueError(f"unknown feature_version {feature_version!r}; choose from {FEATURE_VERSIONS}")
    if feature_version == HAND_V1:
        if features is not None and tuple(features) != HAND_V1_FEATURES:
            raise ValueError(f"hand-v1 has fixed features {HAND_V1_FEATURES}; got {tuple(features)}")
        return HAND_V1_FEATURES
    warnings.warn("feature_version 'v0-pos150' is deprecated: 144 of its 150 channels are constant and it is not "
                  "comparable with hand-v1; use it only to reproduce old results", DeprecationWarning, stacklevel=3)
    return tuple(features) if features is not None else LEGACY_FEATURES


def load_fixed(path, length=64, pad=False, features=None, hmd_relative=True, feature_version=HAND_V1):
    """Read one file and return ((length, C) float32, n_frames, class_name_in_file)."""
    return load_fixed_meta(path, length, pad, features, hmd_relative, feature_version)[:3]


def load_fixed_meta(path, length=64, pad=False, features=None, hmd_relative=True, feature_version=HAND_V1):
    """Like ``load_fixed`` plus the file's own ``class_ID`` as 4th element (None if absent).

    ``features`` / ``hmd_relative`` only apply to the deprecated ``v0-pos150`` version. hand-v1 raises
    ``HandV1Rejected`` for a recording it cannot build."""
    feats = check_feature_version(feature_version, features)
    rec = read_recording(path)
    if feature_version == HAND_V1:
        s = recording_to_hand_v1(rec)
        fixed = pad_crop(s, length) if pad else renormalise_hand_v1(resample_linear(s, length))
    else:
        s = recording_to_series(rec, feats, hmd_relative)
        fixed = pad_crop(s, length) if pad else resample_linear(s, length)
    return fixed.astype(np.float32), s.shape[0], rec["class_name"], rec["class_id"]


def _work(args):
    path, kw = args
    try:
        return load_fixed_meta(path, **kw)
    except Exception as e:  # report, do not kill a long job
        return repr(e)


CLASS_ID_MISMATCH = "class_id_mismatch"
CLASS_NAME_MISMATCH = "class_name_mismatch"


def label_mismatch(row, file_name, file_class_id):
    """Message (starting with a reason prefix) if the file's own labels disagree with the manifest row, else "".

    ``class_ID`` in the files is not the global id of classes.py; it is compared with the manifest column
    ``file_class_id`` (recorded by build_manifest), and skipped if that column is absent or empty."""
    if file_name is not None and file_name != row["class_name_canonical"]:
        return f"{CLASS_NAME_MISMATCH}: class_name in file {file_name!r} != manifest {row['class_name_canonical']!r}"
    recorded = row.get("file_class_id", "")
    if file_class_id is None or str(recorded) == "":
        return ""
    try:
        same = int(file_class_id) == int(recorded)
    except (TypeError, ValueError):  # non-numeric id in the file or the manifest: treat as a disagreement
        same = False
    if not same:
        return f"{CLASS_ID_MISMATCH}: class_ID in file {file_class_id!r} != manifest file_class_id {recorded!r}"
    return ""


def build_arrays(rows, root, length=64, pad=False, features=None, hmd_relative=True, workers=4,
                 feature_version=HAND_V1):
    """Stream the recordings of manifest ``rows`` (included ones only) with a process pool.

    Returns X (N, T, C) float32, y (N,) int64, session (N,) int64, sessions (list of names, index = session id),
    paths (list), n_frames (N,) int32, problems (list of (path, message)); unreadable files, hand-v1 rejections
    (``HandV1Rejected``) and files whose own class_name / class_ID disagree with the manifest are dropped (message
    prefixes ``class_name_mismatch`` / ``class_id_mismatch``, counted by ``count_label_mismatches``)."""
    rows = [r for r in rows if str(r["included"]) == "True" and str(r.get("class_in_vocabulary", True)) == "True"]
    feats = check_feature_version(feature_version, features)
    kw = dict(length=length, pad=pad, features=feats, hmd_relative=hmd_relative, feature_version=feature_version)
    C = N_CHANNELS if feature_version == HAND_V1 else 2 * sum(FEATURE_DIMS[f] for f in feats)
    X = np.zeros((len(rows), length, C), np.float32)
    keep, nfr, problems = [], [], []
    jobs = ((os.path.join(root, r["relative_path"]), kw) for r in rows)
    if workers <= 1:
        results = map(_work, jobs)
        pool = None
    else:
        pool = Pool(workers)
        results = pool.imap(_work, jobs, chunksize=8)  # ordered; results are consumed as they arrive
    try:
        for i, res in enumerate(results):
            if isinstance(res, str):
                problems.append((rows[i]["relative_path"], res))
                continue
            arr, n, cname, cid = res
            bad = label_mismatch(rows[i], cname, cid)
            if bad:
                problems.append((rows[i]["relative_path"], bad))
                continue
            X[len(keep)] = arr
            keep.append(i)
            nfr.append(n)
    finally:
        if pool is not None:
            pool.close()
            pool.join()
    X = X[: len(keep)]
    sel = [rows[i] for i in keep]
    sessions = sorted({r["session_id"] for r in sel})
    sid = {s: k for k, s in enumerate(sessions)}
    y = np.asarray([int(r["class_id"]) for r in sel], dtype=np.int64)
    session = np.asarray([sid[r["session_id"]] for r in sel], dtype=np.int64)
    return X, y, session, sessions, [r["relative_path"] for r in sel], np.asarray(nfr, np.int32), problems


def count_label_mismatches(problems):
    return {k: sum(1 for _, msg in problems if msg.startswith(k)) for k in (CLASS_ID_MISMATCH, CLASS_NAME_MISMATCH)}


def save_npz(out, X, y, session, sessions, class_names, features, length, pad, hmd_relative, paths=None,
             feature_version=HAND_V1):
    """Write ``<out>.npz`` (X, y, session, feature_version) and ``<out>.meta.json`` (also ``feature_version``) in
    the layout of export_npz.py.

    ``session`` is NOT a subject id (participants are unknown); the npz therefore has no ``subject`` array and
    meta has_subject is false."""
    check_feature_version(feature_version, features)
    if feature_version == HAND_V1 and X.shape[2] != N_CHANNELS:
        raise ValueError(f"hand-v1 needs {N_CHANNELS} channels, got {X.shape[2]}")
    out = Path(out).with_suffix(".npz")
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, X=X, y=y, session=session, feature_version=np.asarray(feature_version))
    meta = {"source": "VRGestures v2 (vr-gesture-recognition/dataset_v2)", "feature_version": feature_version,
            "features": list(features),
            "channel_names": feature_names(features), "n_channels": int(X.shape[2]), "window_len": int(X.shape[1]),
            "n": int(len(X)), "length_mode": "pad_crop" if pad else "linear_resample", "handedness": None,
            "hmd_relative": hmd_relative, "class_ids": sorted(int(v) for v in np.unique(y)),
            "class_names": {str(i): n for i, n in enumerate(class_names)}, "has_subject": False,
            "has_session": True, "sessions": list(sessions)}
    if feature_version == HAND_V1:
        meta.update({"quaternion_rule": QUATERNION_RULE, "root_frame": ROOT_FRAME, "hmd_relative": True,
                     "max_invalid_fraction": MAX_INVALID_FRACTION})
    out.with_name(out.stem + ".meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    if paths is not None:
        out.with_name(out.stem + ".paths.txt").write_text("\n".join(paths) + "\n", encoding="utf-8")
    return out


def read_manifest(path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def main(argv=None):
    from .classes import CLASSES

    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--manifest", default=str(Path(__file__).parent / "manifest.csv"))
    p.add_argument("--recordings-root", default=os.environ.get("VRG_V2_RECORDINGS_ROOT"))
    p.add_argument("--out", required=True, help="output .npz path (keep it outside the repository)")
    p.add_argument("--length", type=int, default=64)
    p.add_argument("--pad", action="store_true", help="zero-pad / crop instead of linear resampling")
    p.add_argument("--feature-version", default=HAND_V1, choices=FEATURE_VERSIONS,
                   help="hand-v1 (default) or the DEPRECATED v0-pos150 (old 150-channel features, reproduction only)")
    p.add_argument("--features", nargs="+", default=None, choices=sorted(FEATURE_DIMS),
                   help="v0-pos150 only (default local_pos global_pos)")
    p.add_argument("--no-hmd-relative", action="store_true", help="v0-pos150 only: use absolute global_pos")
    p.add_argument("--workers", type=int, default=4)
    a = p.parse_args(argv)
    if not a.recordings_root:
        p.error("--recordings-root or VRG_V2_RECORDINGS_ROOT required")
    if a.feature_version == HAND_V1 and (a.features is not None or a.no_hmd_relative):
        p.error("--features and --no-hmd-relative only apply to --feature-version v0-pos150")
    from .splits import usable_rows  # same row filter as splits.csv: drops the (root) pseudo-session

    rows = usable_rows(read_manifest(a.manifest))
    hr = not a.no_hmd_relative
    feats = check_feature_version(a.feature_version, a.features)
    X, y, session, sessions, paths, nfr, problems = build_arrays(
        rows, a.recordings_root, a.length, a.pad, feats, hr, a.workers, a.feature_version)
    out = save_npz(a.out, X, y, session, sessions, CLASSES, feats, a.length, a.pad, hr, paths, a.feature_version)
    np.save(out.with_name(out.stem + ".n_frames.npy"), nfr)
    n_rej = sum(1 for _, msg in problems if msg.startswith("HandV1Rejected"))
    print(f"wrote {out}: X{X.shape} y{y.shape} feature_version={a.feature_version} sessions={len(sessions)} "
          f"problems={len(problems)} hand_v1_rejected={n_rej} excluded={count_label_mismatches(problems)}")
    for pth, msg in problems[:20]:
        print("  problem:", pth, msg)


if __name__ == "__main__":
    main()
