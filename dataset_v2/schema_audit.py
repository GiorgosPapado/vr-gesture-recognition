"""Read-only schema audit of every usable v2 recording (phase P1 of docs/plans/input-contracts-two-tracks.md).

Answers, from all files and without writing any data: which keys exist at every depth, whether any controller
pose key exists (the controller gate), array lengths, hand presence per class, dropout signatures, whether the
hand-local positions are root-relative or parent-relative (bone-length constancy), axis conventions and timestamp
monotonicity. The summary is JSON and contains counts only: no file names and no host paths.

Run: python -m dataset_v2.schema_audit --manifest dataset_v2/manifest.csv --recordings-root "$VRG_V2_RECORDINGS_ROOT"
--out <summary.json>. The root is passed as an argument (the environment is not read in this module).

Inside a list, dict elements are checked one level deep in every element, but only a sample (first 3, last 2,
and the middle) is walked fully, so a key that appears only deep inside a few frames can be missed.
"""
import argparse
import json
import os
import re
import warnings
from collections import Counter, defaultdict
from multiprocessing import Pool

import numpy as np

from .classes import CLASSES
from .loader import N_JOINTS, read_manifest
from .splits import usable_rows

CONTROLLER_RX = re.compile(r"controller|ctrl|grip|aim|trigger|button", re.IGNORECASE)
GATE_RATE = 0.95
SIDES = ("left", "right")
LENGTH_FIELDS = ("left_hand", "right_hand", "left_gpos", "right_gpos", "left_grot", "right_grot", "hmd_pos",
                 "hmd_rot", "timestamps")
STREAMS = ("left_pos", "right_pos", "left_gpos", "right_gpos", "hmd_pos")
EXPECTED_PATHS = frozenset(
    ["class_name", "class_ID", "frameData", "frameData.timestamps", "frameData.hmd", "frameData.hmd.pos",
     "frameData.hmd.pos[].x", "frameData.hmd.pos[].y", "frameData.hmd.pos[].z", "frameData.hmd.rotation"]
    + [f"frameData.hmd.rotation[].{a}" for a in "xyzw"]
    + [p for s in SIDES for p in (
        f"frameData.{s}_hand", f"frameData.{s}_hand[].pos", f"frameData.{s}_hand[].rotation",
        f"frameData.{s}_hand_global", f"frameData.{s}_hand_global.pos", f"frameData.{s}_hand_global.rotation")]
    + [f"frameData.{s}_hand[].pos[].{a}" for s in SIDES for a in "xyz"]
    + [f"frameData.{s}_hand[].rotation[].{a}" for s in SIDES for a in "xyzw"]
    + [f"frameData.{s}_hand_global.pos[].{a}" for s in SIDES for a in "xyz"]
    + [f"frameData.{s}_hand_global.rotation[].{a}" for s in SIDES for a in "xyzw"])


def _nonempty(v):
    return bool(v) if isinstance(v, (list, dict, str)) else v is not None


def _sample(items):
    n = len(items)
    return items if n <= 8 else [items[0], items[1], items[2], items[n // 2], items[-2], items[-1]]


def _note(k, v, path, seen, ctrl):
    p = f"{path}.{k}" if path else k
    seen.add(p)
    if CONTROLLER_RX.search(k):
        ctrl[p] = ctrl.get(p, False) or _nonempty(v)
    return p


def _walk(node, path, seen, ctrl):
    """Collect key paths (list elements are written ``name[]``) and controller-like keys with non-emptiness."""
    if isinstance(node, dict):
        for k, v in node.items():
            _walk(v, _note(k, v, path, seen, ctrl), seen, ctrl)
    elif isinstance(node, list):
        for e in node:  # one level, every element
            if isinstance(e, dict):
                for k, v in e.items():
                    _note(k, v, path + "[]", seen, ctrl)
        for e in _sample(node):
            if isinstance(e, (dict, list)):
                _walk(e, path + "[]", seen, ctrl)


def _arr(lst, keys):
    """List of dicts -> (len, len(keys)) float array, NaN where a key is missing."""
    return np.asarray([[p.get(k, np.nan) if isinstance(p, dict) else np.nan for k in keys] for p in lst],
                      dtype=float).reshape(len(lst), len(keys))


def _hand_pos(frames):
    return np.asarray([[[j.get(k, np.nan) for k in "xyz"] for j in fr["pos"]] for fr in frames], dtype=float)


def parse_streams(d):
    """Raw dict -> numpy streams (empty arrays when absent) plus the joint-count signature counter."""
    fd = d["frameData"]
    hmd, s = fd.get("hmd") or {}, {}
    s["timestamps"] = np.asarray(fd.get("timestamps") or [], dtype=float)
    s["hmd_pos"] = _arr(hmd.get("pos") or [], "xyz")
    s["hmd_rot"] = _arr(hmd.get("rotation") or [], "xyzw")
    joints = Counter()
    for side in SIDES:
        frames, g = fd.get(f"{side}_hand") or [], fd.get(f"{side}_hand_global") or {}
        for fr in frames:
            joints[(len(fr.get("pos") or []), len(fr.get("rotation") or []))] += 1
        ok = all(len(fr.get("pos") or []) == N_JOINTS for fr in frames)
        s[f"{side}_hand"] = frames
        s[f"{side}_pos"] = _hand_pos(frames) if frames and ok else np.zeros((0, N_JOINTS, 3))
        s[f"{side}_gpos"] = _arr(g.get("pos") or [], "xyz")
        s[f"{side}_grot"] = _arr(g.get("rotation") or [], "xyzw")
    return s, joints


def _lengths(s):
    T = len(s["timestamps"])
    out = {}
    for f in LENGTH_FIELDS:
        n = len(s[f])
        out[f] = {"n": n, "rel": "0" if n == 0 else "==T" if n == T else "other"}
    return out


def _dropouts(s):
    out = {}
    for name in STREAMS:
        a = s[name]
        if len(a) == 0:
            continue
        flat = a.reshape(len(a), -1)
        rep = int(np.all(flat[1:] == flat[:-1], axis=1).sum()) if len(a) > 1 else 0
        out[name] = {"frames": len(a), "nonfinite": int((~np.isfinite(flat)).any(axis=1).sum()),
                     "all_zero": int((flat == 0).all(axis=1).sum()), "repeated": rep}
    return out


def _bones(s):
    out = {}
    for side in SIDES:
        p = s[f"{side}_pos"]
        if len(p) < 2 or not np.isfinite(p).all():
            continue
        norm = np.linalg.norm(p, axis=2)
        m = norm.mean(axis=0)
        out[side] = {"mean": m, "cv": np.where(m > 0, norm.std(axis=0) / np.where(m > 0, m, 1), np.nan),
                     "j0_max": float(norm[:, 0].max())}
    return out


def _to_local(q, v):
    """Rotate world vectors v (T,3) into the frame of quaternions q (T,4 xyzw): conj(q) * v."""
    q = q / np.linalg.norm(q, axis=1, keepdims=True)
    u, w = -q[:, :3], q[:, 3:4]
    t = 2 * np.cross(u, v)
    return v + w * t + np.cross(u, t)


def _axes(s):
    out = {}
    h, hr = s["hmd_pos"], s["hmd_rot"]
    if len(h) and np.isfinite(h).all():
        out["hmd_mean"] = h.mean(axis=0)
    for side in SIDES:
        g = s[f"{side}_gpos"]
        if len(g) == len(h) > 0 and len(hr) == len(h) and np.isfinite(g).all() and np.isfinite(hr).all() \
                and (np.linalg.norm(hr, axis=1) > 0).all():
            off = g - h
            out[f"{side}_off_world"] = off.mean(axis=0)
            out[f"{side}_off_local"] = _to_local(hr, off).mean(axis=0)
    return out


def _timing(ts):
    if len(ts) == 0:
        return {"T": 0}
    dt = np.diff(ts)
    return {"T": len(ts), "nonmonotonic": bool((dt < 0).any()), "zero_dt": int((dt == 0).sum()),
            "median_dt": float(np.median(dt)) if len(dt) else None, "duration": float(ts[-1] - ts[0])}


def audit_recording(d):
    """One parsed JSON dict -> small picklable facts dict."""
    seen, ctrl = set(), {}
    _walk(d, "", seen, ctrl)
    s, joints = parse_streams(d)
    present = tuple(len(s[f"{side}_hand"]) > 0 for side in SIDES)
    return {"paths": seen, "controller": ctrl, "lengths": _lengths(s), "joints": joints, "present": present,
            "dropouts": _dropouts(s), "bones": _bones(s), "axes": _axes(s), "timing": _timing(s["timestamps"])}


def _audit_path(job):
    cls, path = job
    try:
        with open(path, "r", encoding="utf-8") as f:
            return cls, audit_recording(json.load(f))
    except Exception as e:  # count, never abort a long job; only the exception type is kept (no paths)
        return cls, type(e).__name__


def _pcts(values):
    if not values:
        return None
    return {f"p{q}": float(np.percentile(values, q)) for q in (0, 5, 50, 95, 100)}


def _presence_label(p):
    return {(True, True): "both", (True, False): "left_only", (False, True): "right_only"}.get(p, "none")


def _med(arrs):
    if not arrs:
        return None
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # joint 0 has norm 0 -> its cv is all-NaN by design
        return np.nanmedian(np.stack(arrs), axis=0).round(5).tolist()


def _bone_summary(facts):
    out = {}
    for side in SIDES:
        b = [f["bones"][side] for f in facts if side in f["bones"]]
        out[side] = {"n_files": len(b), "median_norm_per_joint": _med([x["mean"] for x in b]),
                     "median_cv_per_joint": _med([x["cv"] for x in b]),
                     "j0_max_norm_over_files": max((x["j0_max"] for x in b), default=None)}
    return out


def _axes_summary(facts):
    out = {}
    for key in ("hmd_mean", "left_off_world", "right_off_world", "left_off_local", "right_off_local"):
        a = [f["axes"][key] for f in facts if key in f["axes"]]
        out[key] = {"n_files": len(a), "mean_xyz": np.mean(a, axis=0).round(4).tolist() if a else None,
                    "std_xyz_over_files": np.std(a, axis=0).round(4).tolist() if a else None}
    return out


def _dropout_summary(facts):
    out = {}
    for name in STREAMS:
        rows = [f["dropouts"][name] for f in facts if name in f["dropouts"]]
        out[name] = {"files": len(rows), "frames": sum(r["frames"] for r in rows)}
        for k in ("nonfinite", "all_zero", "repeated"):
            out[name][f"{k}_frames"] = sum(r[k] for r in rows)
            out[name][f"files_with_{k}"] = sum(1 for r in rows if r[k] > 0)
    return out


def _length_summary(facts):
    out = {}
    for f in LENGTH_FIELDS:
        out[f] = {"relation_to_T": dict(Counter(x["lengths"][f]["rel"] for x in facts)),
                  "n_percentiles": _pcts([x["lengths"][f]["n"] for x in facts])}
    return out


def _timing_summary(facts):
    t = [f["timing"] for f in facts]
    dts = [x["median_dt"] for x in t if x.get("median_dt")]
    return {"files_nonmonotonic": sum(1 for x in t if x.get("nonmonotonic")),
            "files_with_zero_dt": sum(1 for x in t if x.get("zero_dt")),
            "files_with_fewer_than_2_frames": sum(1 for x in t if x["T"] < 2),
            "frames_T_percentiles": _pcts([x["T"] for x in t]),
            "duration_s_percentiles": _pcts([x["duration"] for x in t if "duration" in x]),
            "rate_hz_percentiles": _pcts([1.0 / x for x in dts])}


def controller_gate(per_class):
    """Gate outcome from per-class controller-key stats.

    NO-CONTROLLER-DATA: no controller-like key in any file. CONTROLLER-DATA: a controller-like key is non-empty
    in >= GATE_RATE of the files of at least one class. INCONCLUSIVE: anything else."""
    best, any_key = 0.0, False
    for c in per_class.values():
        any_key = any_key or bool(c["controller_key_files"])
        for n in c["controller_nonempty_files"].values():
            best = max(best, n / c["n_files"])
    if not any_key:
        return "NO-CONTROLLER-DATA"
    return "CONTROLLER-DATA" if best >= GATE_RATE else "INCONCLUSIVE"


def _class_summary(by_class):
    out = {}
    for cls, facts in by_class.items():
        ck, cn = Counter(), Counter()
        for f in facts:
            for p, ne in f["controller"].items():
                ck[p] += 1
                cn[p] += int(ne)
        out[cls] = {"n_files": len(facts), "presence": dict(Counter(_presence_label(f["present"]) for f in facts)),
                    "controller_key_files": dict(ck), "controller_nonempty_files": dict(cn)}
    return out


def summarize(results, n_rows):
    """[(class, facts-or-error-name)] -> JSON-able summary."""
    by_class, errors = defaultdict(list), Counter()
    for cls, r in results:
        if isinstance(r, str):
            errors[r] += 1
        else:
            by_class[cls].append(r)
    facts = [f for fs in by_class.values() for f in fs]
    per_class = _class_summary(by_class)
    paths = Counter(p for f in facts for p in f["paths"])
    joints = sum((f["joints"] for f in facts), Counter())
    return {
        "n_manifest_rows": n_rows, "n_audited": len(facts), "read_errors": dict(errors),
        "gate": controller_gate(per_class), "gate_rate_threshold": GATE_RATE,
        "controller_like_key_paths": sorted({p for f in facts for p in f["controller"]}),
        "key_paths_files": dict(sorted(paths.items())),
        "unexpected_key_paths": sorted(p for p in paths if p not in EXPECTED_PATHS),
        "joint_count_signature_frames": {f"pos{a}_rot{b}": n for (a, b), n in joints.items()},
        "lengths": _length_summary(facts), "per_class": dict(sorted(per_class.items())),
        "dropouts": _dropout_summary(facts), "bones": _bone_summary(facts), "axes": _axes_summary(facts),
        "timing": _timing_summary(facts), "classes_without_files": [c for c in CLASSES if c not in per_class]}


def run_audit(rows, root, workers=4):
    jobs = [(r["class_name_canonical"], os.path.join(root, r["relative_path"])) for r in rows]
    if workers <= 1:
        results = list(map(_audit_path, jobs))
    else:
        with Pool(workers) as pool:
            results = list(pool.imap(_audit_path, jobs, chunksize=8))
    return summarize(results, len(rows))


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--manifest", default=os.path.join(os.path.dirname(__file__), "manifest.csv"))
    p.add_argument("--recordings-root", required=True)
    p.add_argument("--out", help="write the JSON summary here (default: stdout)")
    p.add_argument("--workers", type=int, default=4)
    a = p.parse_args(argv)
    summary = run_audit(usable_rows(read_manifest(a.manifest)), a.recordings_root, a.workers)
    text = json.dumps(summary, indent=1, default=float) + "\n"
    if a.out:
        with open(a.out, "w", encoding="utf-8") as f:
            f.write(text)
        print(f"audited {summary['n_audited']}/{summary['n_manifest_rows']} files; gate={summary['gate']}")
    else:
        print(text)


if __name__ == "__main__":
    main()
