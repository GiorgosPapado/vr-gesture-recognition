"""Derive the hand-v1 per-joint reference quaternions that anchor the sign of frame 0 (TRAIN split only).

For every side and joint: the top eigenvector of the mean of q q^T over the unit joint quaternions of all frames of
the train-split recordings that use that side (each recording weighted equally). That is the standard sign-invariant
quaternion average. Its own sign is fixed once: the largest-magnitude component is made positive. The result is
the constant ``REFERENCE_QUATS`` in ``hand_contract.py``; this script is how it was produced.

    python -m dataset_v2.derive_sign_reference --recordings-root <root> --out <dir>/reference_quats.json
"""
import argparse
import csv
import json
import os
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from .hand_contract import N_JOINTS
from .loader import canonicalise_quaternions, read_recording


def _sums(path):
    rec = read_recording(path)
    out = {}
    for side in ("left", "right"):
        if rec[f"{side}_rot"] is not None:
            q = canonicalise_quaternions(rec[f"{side}_rot"])  # (T, 24, 4) unit
            out[side] = np.einsum("tji,tjk->jik", q, q) / len(q)
    return out


def derive(paths, workers=4):
    """-> ({side: (24, 4) reference}, {side: n_recordings}) from the given recording paths."""
    tot = {s: np.zeros((N_JOINTS, 4, 4)) for s in ("left", "right")}
    cnt = {"left": 0, "right": 0}
    with Pool(workers) as pool:
        for res in pool.imap(_sums, paths, chunksize=16):
            for s, m in res.items():
                tot[s] += m
                cnt[s] += 1
    ref = {}
    for s in tot:
        w, v = np.linalg.eigh(tot[s] / max(cnt[s], 1))  # (24, 4), (24, 4, 4); ascending eigenvalues
        q = v[:, :, -1]  # (24, 4) top eigenvectors
        big = np.abs(q).argmax(axis=1)
        sign = np.sign(q[np.arange(N_JOINTS), big])
        ref[s] = q * sign[:, None]
    return ref, cnt


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--recordings-root", required=True)
    p.add_argument("--splits", default=str(Path(__file__).parent / "splits.csv"))
    p.add_argument("--out", required=True)
    p.add_argument("--workers", type=int, default=4)
    a = p.parse_args(argv)
    with open(a.splits, newline="", encoding="utf-8") as f:
        paths = [os.path.join(a.recordings_root, r["relative_path"]) for r in csv.DictReader(f) if r["split"] == "train"]
    ref, cnt = derive(paths, a.workers)
    Path(a.out).write_text(json.dumps({"n_recordings": cnt, "reference": {s: np.round(v, 6).tolist() for s, v in ref.items()}},
                                      indent=1) + "\n", encoding="utf-8")
    print(f"train recordings: {cnt}; wrote {a.out}")


if __name__ == "__main__":
    main()
