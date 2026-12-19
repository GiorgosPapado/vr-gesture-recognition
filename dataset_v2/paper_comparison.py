"""EXPERIMENT (not part of hand-v1, the shipped model or any default pipeline): comparison with the VRGestures paper's
hand benchmark (Table 8: 5-gesture right-hand subset, 5-way classification).

Paper-style features ("feature set B"), built from the v2 JSON of the used (right) hand only:
  hand root position   ``right_hand_global.pos``  (3 channels, world/tracking space, NOT HMD-relative)
  24 joint positions   ``right_hand[t].pos``      (72 channels; the audit found these are a constant bind-pose table)
  frame 0 subtracted from every channel (translation invariance), then linear interpolation over normalised time to 180
  steps. Orientations (joint rotations, root rotation) and the HMD are NOT used. No dropout handling (the paper does
  not describe any); a recording whose frame-0 root is exactly (0,0,0) is counted and kept.
Feature set A is the frozen hand-v1 npz restricted to the same recordings.

Protocols, always on the train+val pool of splits.csv (the test split is spent and never read here):
  grouped  - outer 5-fold CV with whole recording dates per fold (``grouped_cv.grouped_folds``); the hyper-parameter
             is chosen inside each outer training part by inner date-grouped CV (nested; logreg only).
  random   - paper-like random stratified sample-level 70/30 split, several seeds; the hyper-parameter is chosen by
             5-fold CV inside the 70 only; accuracy is reported on the 30. NOT comparable with the repo's headline
             numbers: same-session recordings land on both sides (leakage).
The GRU is trained with fixed, a-priori hyper-parameters (no selection, last-epoch weights), so it cannot leak.

    python -m dataset_v2.paper_comparison --npz <dir>/vrgestures_v2.npz --recordings-root <root> --cache <f>.npz \\
        --out-dir <dir> --models logreg gru
    python -m dataset_v2.paper_comparison --cache <f>.npz --out-dir <dir> --models sktime   # needs sktime (not pinned)
"""
import argparse
import json
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.preprocessing import StandardScaler

from .baselines import (
    GRIDS,
    flatten_features,
    load_date_vector,
    load_split_vector,
    make_model,
    redact_command,
)
from .classes import CLASS_ID
from .grouped_cv import grouped_folds
from .loader import read_recording, resample_linear
from .npz_layout import load_layout

PAPER_CLASS_NAMES = ("RightInfinity", "RightScroll", "RightBack", "RightGrab", "RightPoint")
PAPER_CLASS_IDS = tuple(CLASS_ID[n] for n in PAPER_CLASS_NAMES)
PAPER_LENGTH = 180
N_JOINTS = 24
N_PAPER_CHANNELS = 3 + N_JOINTS * 3  # root xyz + 24 joint xyz = 75
FEAT_LEN = 16  # time steps kept for the flattened logreg features (same as the repo baselines)
GRU_EPOCHS = 40  # fixed a priori (not tuned); GRU_WD is the weight decay the repo's 24-class selection chose
GRU_WD = 1e-5
TEST_FRACTION = 0.3


def paper_channel_names():
    return [f"right_root_{a}" for a in "xyz"] + [f"right_j{j}_{a}" for j in range(N_JOINTS) for a in "xyz"]


def frame0_subtract(series):
    """(T, C) -> (T, C) with the first frame subtracted from every frame (translation invariance)."""
    series = np.asarray(series, dtype=np.float64)
    return series - series[:1]


def paper_series(rec, side="right"):
    """One parsed recording (``loader.read_recording``) -> (T, 75) float64: root xyz + 24 joint xyz of ``side``,
    frame 0 subtracted. Raises ValueError if that hand is absent from the recording."""
    pos, root = rec[f"{side}_pos"], rec[f"{side}_gpos"]
    if pos is None:
        raise ValueError(f"no {side} hand in this recording")
    T = pos.shape[0]
    return frame0_subtract(np.concatenate([root, pos.reshape(T, N_JOINTS * 3)], axis=1))


def paper_features(rec, length=PAPER_LENGTH, side="right"):
    """-> (length, 75) float32: ``paper_series`` linearly interpolated to ``length`` steps."""
    return resample_linear(paper_series(rec, side), length).astype(np.float32)


def select_subset(y, split=None, class_ids=PAPER_CLASS_IDS):
    """Indices of the rows whose class is in ``class_ids`` and, if ``split`` is given, whose split is train or val
    (never test)."""
    m = np.isin(y, class_ids)
    if split is not None:
        m &= np.isin(split, ("train", "val"))
    return np.flatnonzero(m)


def random_split(y, seed, test_fraction=TEST_FRACTION):
    """Stratified random sample-level split -> (train_idx, test_idx), reproducible from ``seed``."""
    idx = np.arange(len(y))
    tr, te = train_test_split(idx, test_size=test_fraction, stratify=y, random_state=seed)
    return np.sort(tr), np.sort(te)


def _paper_work(args):
    path, length = args
    rec = read_recording(path)
    s = paper_series(rec)
    raw_pos = rec["right_pos"]
    return (resample_linear(s, length).astype(np.float32), bool(not np.any(rec["right_gpos"][0])),
            float(np.abs(raw_pos - raw_pos[:1]).max()), raw_pos[0])


def build_paper_arrays(paths, root, length=PAPER_LENGTH, workers=4):
    """Read the recordings ``root/path`` -> (X (N, length, 75) float32, stats dict). ``stats`` measures how many
    recordings have an all-zero frame-0 root and whether the raw joint ``pos`` ever change (within a recording or
    between recordings)."""
    jobs = [(str(Path(root) / p), length) for p in paths]
    if workers <= 1:
        res = list(map(_paper_work, jobs))
    else:
        with Pool(workers) as pool:
            res = pool.map(_paper_work, jobs, chunksize=8)
    X = np.stack([r[0] for r in res])
    tables = np.stack([r[3] for r in res])
    stats = {"n_recordings": len(res), "n_frame0_root_exactly_zero": int(sum(r[1] for r in res)),
             "max_abs_joint_pos_change_within_recording": float(max(r[2] for r in res)),
             "max_abs_joint_pos_frame0_difference_between_recordings": float(np.abs(tables - tables[:1]).max())}
    return X, stats


def channel_report(X, names, tol=1e-9):
    """How many channels of X (N, T, C) are exactly zero / constant (max abs <= ``tol``) over all rows, per group."""
    mx = np.abs(X).max(axis=(0, 1))
    const = mx <= tol
    root = np.asarray([n.startswith("right_root") or n.startswith("left_root") for n in names])
    return {"tolerance": tol, "n_channels": int(len(names)), "n_zero_or_constant": int(const.sum()),
            "root_channels": {"n": int(root.sum()), "n_zero_or_constant": int(const[root].sum())},
            "joint_channels": {"n": int((~root).sum()), "n_zero_or_constant": int(const[~root].sum())},
            "max_abs_over_root_channels": float(mx[root].max()) if root.any() else None,
            "max_abs_over_joint_channels": float(mx[~root].max()) if (~root).any() else None}


def _scores(y_true, y_pred, labels):
    return {"accuracy": float(accuracy_score(y_true, y_pred)),
            "macro_f1": float(f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0))}


def _fit_logreg(F, y, tr, param, seed):
    sc = StandardScaler().fit(F[tr])
    return sc, make_model("logreg", param, seed).fit(sc.transform(F[tr]), y[tr])


def select_logreg(F, y, tr, inner_folds, labels, seed):
    """Pick C by mean macro-F1 over ``inner_folds`` (list of (a, b) index arrays INTO ``tr``). -> (param, table)."""
    table = []
    for param in GRIDS["logreg"]:
        f1 = []
        for a, b in inner_folds:
            sc, m = _fit_logreg(F, y, tr[a], param, seed)
            f1.append(f1_score(y[tr[b]], m.predict(sc.transform(F[tr[b]])), labels=labels, average="macro",
                               zero_division=0))
        table.append({"C": param[1], "mean_macro_f1": float(np.mean(f1))})
    best = max(range(len(table)), key=lambda i: table[i]["mean_macro_f1"])
    return GRIDS["logreg"][best], table


def logreg_run(F, y, tr, te, inner_folds, labels, seed):
    """Select C inside ``tr`` only, refit on ``tr``, score ``te``."""
    param, table = select_logreg(F, y, tr, inner_folds, labels, seed)
    sc, m = _fit_logreg(F, y, tr, param, seed)
    return {**_scores(y[te], m.predict(sc.transform(F[te])), labels), "selected_C": param[1],
            "n_train": int(len(tr)), "n_test": int(len(te)), "inner_search": table}


def gru_run(X, y, tr, te, labels, seed, epochs=GRU_EPOCHS, weight_decay=GRU_WD):
    """Fixed-hyper-parameter GRU (``deep_baseline.train_one``, no validation set, last-epoch weights)."""
    from .deep_baseline import _predict, standardise, train_one
    lab = np.asarray(labels)
    yi = np.searchsorted(lab, y).astype(np.int64)
    Z = standardise(X.astype(np.float32), tr)
    m, _ = train_one("gru", Z[tr], yi[tr], None, None, len(lab), seed, epochs, weight_decay=weight_decay)
    return {**_scores(y[te], lab[_predict(m, Z[te])], labels), "seed": seed, "n_train": int(len(tr)),
            "n_test": int(len(te))}


def grouped_splits(groups, n_folds=5, seed=0):
    """Outer date-grouped folds -> list of (train_idx, test_idx)."""
    return grouped_folds(groups, n_folds, seed)


def inner_grouped(groups_tr, seed=0, max_folds=3):
    return grouped_folds(groups_tr, min(max_folds, len(np.unique(groups_tr))), seed)


def inner_random(y_tr, seed=0, n_folds=5):
    return list(StratifiedKFold(n_folds, shuffle=True, random_state=seed).split(np.zeros(len(y_tr)), y_tr))


def summarise(runs):
    """mean / std (population, ddof 0) of accuracy and macro-F1 over ``runs`` (list of dicts)."""
    a = np.asarray([r["accuracy"] for r in runs])
    f = np.asarray([r["macro_f1"] for r in runs])
    return {"n_runs": len(runs), "accuracy_mean": float(a.mean()), "accuracy_std": float(a.std()),
            "macro_f1_mean": float(f.mean()), "macro_f1_std": float(f.std())}


def run_model(model, feats, y, groups, labels, n_random, gru_seeds, seed=0):
    """``feats``: {name: X (N, T, C)}; model 'logreg' or 'gru'. -> {feature_set: {protocol: {runs, summary}}}."""
    out = {}
    outer = grouped_splits(groups, 5, seed)
    for name, X in feats.items():
        res = {"grouped_cv": {"runs": []}, "random_70_30": {"runs": []}}
        F = flatten_features(X, FEAT_LEN) if model == "logreg" else None
        for k, (tr, te) in enumerate(outer):
            if model == "logreg":
                r = logreg_run(F, y, tr, te, inner_grouped(groups[tr], seed), labels, seed)
            else:
                per = [gru_run(X, y, tr, te, labels, s) for s in gru_seeds]
                r = {**summarise(per), "accuracy": float(np.mean([p["accuracy"] for p in per])),
                     "macro_f1": float(np.mean([p["macro_f1"] for p in per])), "per_seed": per,
                     "n_train": int(len(tr)), "n_test": int(len(te))}
            r["fold"] = k
            r["test_dates"] = sorted(set(groups[te].tolist()))
            res["grouped_cv"]["runs"].append(r)
            print(f"{model} {name} grouped fold {k}: acc {r['accuracy']:.4f}", file=sys.stderr, flush=True)
        for s in range(n_random):
            tr, te = random_split(y, s)
            if model == "logreg":
                r = logreg_run(F, y, tr, te, inner_random(y[tr], s), labels, s)
            else:
                per = [gru_run(X, y, tr, te, labels, g) for g in gru_seeds]
                r = {"accuracy": float(np.mean([p["accuracy"] for p in per])),
                     "macro_f1": float(np.mean([p["macro_f1"] for p in per])), "per_seed": per,
                     "n_train": int(len(tr)), "n_test": int(len(te))}
            r["split_seed"] = s
            res["random_70_30"]["runs"].append(r)
            print(f"{model} {name} random split {s}: acc {r['accuracy']:.4f}", file=sys.stderr, flush=True)
        for proto in res.values():
            proto["summary"] = summarise(proto["runs"])
        out[name] = res
    return out


def run_sktime(XB, y, n_random, kernels=10000, drop_constant=True):
    """Paper-like check on feature set B: random stratified 70/30 splits, sktime Rocket and Catch22 (default
    hyper-parameters of the sktime classifiers; Rocket's ridge alpha is chosen by its internal CV). Imported lazily.
    Constant channels (all zero after frame 0 subtraction) are dropped (no information; Catch22 NaN risk)."""
    from sktime.classification.feature_based import Catch22Classifier
    from sktime.classification.kernel_based import RocketClassifier
    keep = np.abs(XB).max(axis=(0, 1)) > 1e-9 if drop_constant else np.ones(XB.shape[2], bool)
    Xs = np.ascontiguousarray(XB[:, :, keep].transpose(0, 2, 1)).astype(np.float64)  # (N, channels, T)
    labels = sorted(int(v) for v in np.unique(y))
    out = {"n_channels_used": int(keep.sum()), "classifiers": {}}
    for cname, make in (("Rocket", lambda s: RocketClassifier(num_kernels=kernels, random_state=s)),
                        ("Catch22", lambda s: Catch22Classifier(random_state=s))):
        runs = []
        for s in range(n_random):
            tr, te = random_split(y, s)
            clf = make(s).fit(Xs[tr], y[tr])
            r = {**_scores(y[te], clf.predict(Xs[te]), labels), "split_seed": s}
            runs.append(r)
            print(f"sktime {cname} split {s}: acc {r['accuracy']:.4f}", file=sys.stderr, flush=True)
        out["classifiers"][cname] = {"runs": runs, "summary": summarise(runs)}
    return out


def _load_cache(cache):
    d = np.load(cache, allow_pickle=False)
    return d["XB"], d["XA"], d["y"], d["groups"], d["paths"]


def build_cache(npz, recordings_root, cache, splits, workers):
    layout = load_layout(npz)
    d = np.load(npz)
    pf = Path(npz).with_name(Path(npz).stem + ".paths.txt")
    split, dates = load_split_vector(pf, splits), load_date_vector(pf, splits)
    paths = np.asarray(pf.read_text(encoding="utf-8").splitlines())
    sel = select_subset(d["y"], split)
    XB, stats = build_paper_arrays(paths[sel].tolist(), recordings_root, PAPER_LENGTH, workers)
    np.savez_compressed(cache, XB=XB, XA=d["X"][sel], y=d["y"][sel], groups=dates[sel], paths=paths[sel])
    names = paper_channel_names()
    rep = {"feature_set_B_channels": channel_report(XB, names), "recording_stats": stats,
           "feature_set_A_version": layout["feature_version"],
           "n_pool_rows_5_classes": int(len(sel)), "channel_names_B": names}
    return rep


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--npz", help="hand-v1 npz (needed only to build the cache)")
    p.add_argument("--recordings-root", help="needed only to build the cache")
    p.add_argument("--splits", default=str(Path(__file__).parent / "splits.csv"))
    p.add_argument("--cache", required=True, help="feature cache .npz (keep it outside the repository)")
    p.add_argument("--out-dir", required=True)
    p.add_argument("--models", nargs="+", choices=("logreg", "gru", "sktime"), default=[])
    p.add_argument("--random-splits", type=int, default=10)
    p.add_argument("--gru-random-splits", type=int, default=5)
    p.add_argument("--gru-seeds", type=int, nargs="+", default=[0, 1, 2])
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--feature-sets", nargs="+", choices=("A_hand_v1", "B_paper_positions"),
                   default=["A_hand_v1", "B_paper_positions"], help="run only these (parallel processes)")
    a = p.parse_args(argv)
    out_dir = Path(a.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cmd = redact_command(argv if argv is not None else sys.argv[1:], "python -m dataset_v2.paper_comparison")
    if a.npz and a.recordings_root:
        rep = build_cache(a.npz, a.recordings_root, a.cache, a.splits, a.workers)
        rep["command"] = cmd
        (out_dir / "constant_channels.json").write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(rep["feature_set_B_channels"]))
    XB, XA, y, groups, _ = _load_cache(a.cache)
    labels = sorted(PAPER_CLASS_IDS)
    base = {"classes": list(PAPER_CLASS_NAMES), "class_ids": labels, "n_pool_rows": int(len(y)),
            "n_dates": int(len(np.unique(groups))), "pool": "train+val of splits.csv; test split never read",
            "gru_fixed": {"epochs": GRU_EPOCHS, "weight_decay": GRU_WD}, "command": cmd}
    feats = {k: v for k, v in (("A_hand_v1", XA), ("B_paper_positions", XB)) if k in a.feature_sets}
    tag = "" if len(feats) == 2 else "_" + "_".join(feats)
    for model in a.models:
        if model == "sktime":
            res = {**base, "features": "B_paper_positions", "protocol": "random_70_30 (NOT date-grouped)",
                   **run_sktime(XB, y, a.random_splits)}
        else:
            n_rand = a.random_splits if model == "logreg" else a.gru_random_splits
            res = {**base, "model": model, "gru_seeds": a.gru_seeds if model == "gru" else None,
                   "n_random_splits": n_rand,
                   "results": run_model(model, feats, y, groups, labels, n_rand, a.gru_seeds)}
        (out_dir / f"paper_comparison_{model}{tag}.json").write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
