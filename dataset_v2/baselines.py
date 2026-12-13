"""Simple baselines on the session-grouped split of VRGestures v2 (numpy + scikit-learn only).

Features: the stored (T, C) series is subsampled to ``--feat-len`` steps (linear index grid), flattened and
standardised (statistics from train only). Models: multinomial logistic regression and shrinkage LDA. For each
model the hyper-parameter is chosen on val by macro-F1 only, then (only with ``--score-test``) the chosen model
is scored on test ONCE; without it the result has ``test_scored: false`` and no test metrics (select models with ``grouped_cv``).
Reported: accuracy, macro-F1, per-class recall, majority-class chance, test metrics with and without the loose
``(root)`` pseudo-session, a date-cluster bootstrap CI on test, within-hand accuracy AND macro-F1 (ORACLE: prediction
restricted to the classes of the true hand group, an upper bound that uses the label: left 11-way, right 11-way, both 2-way; see
``within_hand_metrics``), a hand-presence-only baseline and a local-joint-position-only ablation.

    python -m dataset_v2.baselines --npz <dir>/vrgestures_v2.npz --out <dir>/baselines.json [--score-test]
"""
import argparse
import csv
import hashlib
import json
import re
import sys
import time
from pathlib import Path

import numpy as np
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, recall_score
from sklearn.preprocessing import StandardScaler

from .npz_layout import add_layout_args, channel_mask, load_layout, side_masks

GRIDS = {
    "logreg": [("C", c) for c in (0.001, 0.01, 0.1, 1.0, 10.0, 100.0)],
    "lda": [("shrinkage", v) for v in (0.001, 0.01, 0.1, 0.5, 0.9)],
}
MAX_ITER = 5000
ROOT_SESSION = "(root)"
N_BOOT = 1000


def flatten_features(X, feat_len):
    T = X.shape[1]
    idx = np.unique(np.round(np.linspace(0, T - 1, min(feat_len, T))).astype(int))
    return X[:, idx, :].reshape(len(X), -1).astype(np.float64)


def make_model(name, param, seed):
    _, v = param
    if name == "logreg":
        return LogisticRegression(C=v, max_iter=MAX_ITER, random_state=seed)
    return LinearDiscriminantAnalysis(solver="lsqr", shrinkage=v)


def metrics(y_true, y_pred, labels):
    # NOTE: macro-F1 averages over ALL ``labels``; a class absent from both y_true and y_pred scores F1 = 0
    # (zero_division=0). Kept as is: published numbers depend on it (see tests/test_cluster_bootstrap.py).
    return {"accuracy": float(accuracy_score(y_true, y_pred)),
            "macro_f1": float(f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)),
            "per_class_recall": {int(lab): float(r) for lab, r in zip(
                labels, recall_score(y_true, y_pred, labels=labels, average=None, zero_division=0))}}


def hand_group(class_ids):
    """0 = left (ids 0-10), 1 = right (ids 11-21), 2 = both (22, 23)."""
    c = np.asarray(class_ids)
    return np.where(c <= 10, 0, np.where(c <= 21, 1, 2))


def hand_presence(X, channel_names=None):
    """Which hand is present, from the data only. The absent hand is zero-filled. With ``channel_names`` (from the
    npz meta) the left / right channels are chosen by their ``left_`` / ``right_`` prefix; without, the channels are
    assumed to be two equal halves [left | right] (the layout of every loader version)."""
    if channel_names is not None:
        lm, rm = side_masks(channel_names)
        if not (lm.any() and rm.any()) or len(lm) != X.shape[2]:
            raise ValueError("channel_names must name left_ and right_ channels, one per channel of X")
        return (np.abs(X[:, :, lm]).max(axis=(1, 2)) > 0), (np.abs(X[:, :, rm]).max(axis=(1, 2)) > 0)
    h = X.shape[2] // 2
    return (np.abs(X[:, :, :h]).max(axis=(1, 2)) > 0), (np.abs(X[:, :, h:]).max(axis=(1, 2)) > 0)


def local_pos_channels(n_channels):
    """LEGACY (v0-pos150, no channel names): boolean mask of the local joint-position channels, assuming
    [72 local + 3 root] per hand. With channel names use ``npz_layout.channel_mask(names, "local_pos")``."""
    h = n_channels // 2
    m = np.zeros(n_channels, dtype=bool)
    m[:h - 3] = True
    m[h:n_channels - 3] = True
    return m


def cluster_bootstrap(y, preds, groups, labels, n_boot=N_BOOT, seed=0, diff_pairs=()):
    """Resample test groups (dates; sessions in old results) with replacement (same resamples per model -> paired).

    ``preds[m]`` is one prediction vector, or a list / (S, N) array with one vector per seed. Per resample the
    metric of every seed is computed and AVERAGED over seeds; the CI is that seed-mean metric's percentile
    interval (``aggregation``: "mean over seeds within each resample"; ``n_seeds`` per model in the output).
    It covers test-set (date) sampling variance, not training-seed variance.

    ``diff_pairs``: optional (a, b) model-name pairs; adds ``paired["a_minus_b"]`` CIs of the metric differences."""
    preds = {m: np.atleast_2d(np.asarray(p)) for m, p in preds.items()}
    sess = np.unique(groups)
    idx = {s: np.flatnonzero(groups == s) for s in sess}
    rng = np.random.RandomState(seed)
    acc = {m: [] for m in preds}
    f1 = {m: [] for m in preds}
    for _ in range(n_boot):
        pick = np.concatenate([idx[s] for s in rng.choice(sess, size=len(sess), replace=True)])
        for m, p in preds.items():
            acc[m].append(np.mean([accuracy_score(y[pick], q[pick]) for q in p]))
            f1[m].append(np.mean([f1_score(y[pick], q[pick], labels=labels, average="macro", zero_division=0)
                                  for q in p]))

    def ci(v):
        return [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]

    # "n_sessions" is the legacy key name; the clusters are the groups passed in (recording dates for splits.csv)
    out = {"n_boot": n_boot, "n_sessions": int(len(sess)), "n_groups": int(len(sess)), "seed": seed,
           "aggregation": "mean over seeds within each bootstrap resample (resampling over test groups only)",
           "n_seeds": {m: int(len(preds[m])) for m in preds},
           "models": {m: {"accuracy_ci95": ci(acc[m]), "macro_f1_ci95": ci(f1[m])} for m in preds}}
    if diff_pairs:
        out["paired"] = {}
        for a, b in diff_pairs:
            da = np.asarray(acc[a]) - np.asarray(acc[b])
            df = np.asarray(f1[a]) - np.asarray(f1[b])
            out["paired"][f"{a}_minus_{b}"] = {
                "accuracy_ci95": ci(da), "macro_f1_ci95": ci(df),
                "accuracy_differs": bool(ci(da)[0] > 0 or ci(da)[1] < 0),
                "macro_f1_differs": bool(ci(df)[0] > 0 or ci(df)[1] < 0)}
    if "logreg" in preds and "lda" in preds:
        da = np.asarray(acc["logreg"]) - np.asarray(acc["lda"])
        df = np.asarray(f1["logreg"]) - np.asarray(f1["lda"])
        out["logreg_minus_lda"] = {"accuracy_ci95": ci(da), "macro_f1_ci95": ci(df),
                                   "accuracy_differs": bool(ci(da)[0] > 0 or ci(da)[1] < 0),
                                   "macro_f1_differs": bool(ci(df)[0] > 0 or ci(df)[1] < 0)}
    return out


WITHIN_HAND_DEFINITION = ("oracle (uses the true hand group): prediction restricted to the classes of the true hand "
                          "group; macro-F1 over all labels; predicted_group = group from the model's own argmax")


def within_hand_predict(scores, cls, y, oracle=True):
    """Prediction restricted to the classes of ONE hand group (``hand_group``: 11-way for left/right, 2-way for
    Teleportation/Zoom). ``scores`` (N, K) are probabilities or logits, column k = class ``cls[k]``.
    ``oracle=True``: the group is the TRUE one (uses the label; removes the left-vs-right decision, which hand
    presence alone already determines). ``oracle=False``: the group is that of the model's own 24-way argmax."""
    cls = np.asarray(cls)
    grp_of_class = hand_group(cls)
    g = hand_group(y) if oracle else hand_group(cls[np.argmax(scores, axis=1)])
    pred = np.empty(len(y), dtype=int)
    for i in range(len(y)):
        cols = np.flatnonzero(grp_of_class == g[i])
        pred[i] = cls[cols[np.argmax(scores[i, cols])]]
    return pred


def within_hand_metrics(scores, cls, y, labels):
    """Within-hand accuracy and macro-F1, ORACLE variant (``definition``): predictions are restricted to the TRUE
    hand group, so it uses the label and is an upper bound, not a deployable accuracy. Hand presence is observable
    at serving time, so ``predicted_group`` gives the deployable variant (group taken from the model's own 24-way
    argmax, restricted likewise). Accuracy is over all rows, macro-F1 averages over all ``labels`` like the 24-way
    ``metrics``. Always report next to the 24-way numbers."""
    def one(pred):
        return {"accuracy": float((pred == y).mean()),
                "macro_f1": float(f1_score(y, pred, labels=labels, average="macro", zero_division=0))}
    return {**one(within_hand_predict(scores, cls, y)), "definition": WITHIN_HAND_DEFINITION,
            "predicted_group": one(within_hand_predict(scores, cls, y, oracle=False))}


def within_hand_accuracy(model, Fte, y, labels=None):
    """Within-hand metrics of a fitted sklearn model (see ``within_hand_metrics``); ``overall`` is the accuracy."""
    proba = model.predict_proba(Fte)
    cls = np.asarray(model.classes_)
    labels = sorted(int(v) for v in cls) if labels is None else labels
    g = hand_group(y)
    pred = within_hand_predict(proba, cls, y)
    out = {"overall": float((pred == y).mean()), **within_hand_metrics(proba, cls, y, labels)}
    for name, k in (("left", 0), ("right", 1), ("both", 2)):
        out[name] = {"n": int((g == k).sum()), "accuracy": float((pred[g == k] == y[g == k]).mean())}
    full = cls[np.argmax(proba, axis=1)]
    out["hand_group_accuracy_of_unrestricted_prediction"] = float((hand_group(full) == g).mean())
    return out


_ABS_ARG = re.compile(r"^(?:[A-Za-z]:[\\/]|/|\\\\)")


def redact_command(args, prog):
    """Command line for provenance without host details: absolute-path arguments (also ``--flag=/abs/path``)
    become ``<abs>/<basename>``."""
    def base(v):
        return "<abs>/" + re.split(r"[\\/]", v)[-1]

    def one(a):
        flag, eq, val = a.partition("=") if a.startswith("--") else (a, "", "")
        if eq and _ABS_ARG.match(val):
            return flag + "=" + base(val)
        return base(a) if _ABS_ARG.match(a) else a
    return " ".join([prog] + [one(str(a)) for a in args])


def _run_models(F, y, tr, va, te, groups, labels, seed, models, score_test=False):
    sc = StandardScaler().fit(F[tr])
    Ftr, Fva, Fte = sc.transform(F[tr]), sc.transform(F[va]), sc.transform(F[te])
    out, test_pred = {}, {}
    nonroot = (groups[te] != ROOT_SESSION) if groups is not None else None
    for name in models:
        tried, best = [], None
        for param in GRIDS[name]:
            t0 = time.time()
            m = make_model(name, param, seed).fit(Ftr, y[tr])
            print(f"fit {name} {param} {time.time() - t0:.0f}s", file=sys.stderr, flush=True)
            f1 = f1_score(y[va], m.predict(Fva), labels=labels, average="macro", zero_division=0)
            tried.append({"param": {param[0]: param[1]}, "val_macro_f1": float(f1)})
            if best is None or f1 > best[0]:
                best = (f1, param, m)
        _, param, m = best
        grid_vals = [p[1] for p in GRIDS[name]]
        entry = {"selected": {param[0]: param[1]}, "val_search": tried,
                 "selected_on_grid_edge": bool(param[1] in (min(grid_vals), max(grid_vals))),
                 "max_iter": MAX_ITER if name == "logreg" else None,
                 "n_iter_reached": int(np.max(m.n_iter_)) if name == "logreg" else None,
                 "val": metrics(y[va], m.predict(Fva), labels)}
        if score_test:
            pred = m.predict(Fte)  # test touched once per model; all test-side numbers below reuse this model
            test_pred[name] = pred
            entry["test"] = metrics(y[te], pred, labels)
            entry["within_hand"] = within_hand_accuracy(m, Fte, y[te], labels)
        else:  # val-side within-hand only; test is not predicted
            entry["within_hand_val"] = within_hand_accuracy(m, Fva, y[va], labels)
        if score_test and nonroot is not None and (~nonroot).any() and nonroot.any():
            entry["test_excl_root"] = metrics(y[te][nonroot], pred[nonroot], labels)
            entry["test_root_only"] = {"accuracy": float(accuracy_score(y[te][~nonroot], pred[~nonroot])),
                                       "n": int((~nonroot).sum())}
        out[name] = entry
    return out, test_pred


def run_baselines(X, y, split, feat_len=16, seed=0, models=("logreg", "lda"), groups=None, n_boot=N_BOOT,
                  ablation=True, score_test=False, channel_names=None, feature_version=None, ablations=()):
    """``groups`` = per-recording group id (dates; enables the cluster bootstrap). Test metrics are computed only
    with ``score_test=True`` (``test_scored`` in the result); otherwise only train/val are used.

    ``channel_names`` (npz meta) drive the hand presence and the channel subsets; ``feature_version`` is recorded.
    ``ablation`` = the local-joint-position-only ablation (only when the layout has local_pos channels; hand-v1
    has none). ``ablations`` = extra channel subsets from ``("root", "rotations")``, stored as
    ``ablation_root_only`` / ``ablation_rotations_only`` (each trains the same models on that subset)."""
    tr, va, te = (split == "train"), (split == "val"), (split == "test")
    if not (tr.any() and va.any() and te.any()):
        raise ValueError("train/val/test must all be non-empty")
    groups = None if groups is None else np.asarray(groups)
    F = flatten_features(X, feat_len)
    labels = sorted(int(v) for v in np.unique(y))
    maj = np.bincount(y[tr]).argmax()
    out = {"n": {"train": int(tr.sum()), "val": int(va.sum()), "test": int(te.sum())}, "n_features": int(F.shape[1]),
           "feat_len": feat_len, "labels": labels, "seed": seed,
           "grids": {k: [p[1] for p in v] for k, v in GRIDS.items()},
           "majority_class_chance": {"class_id": int(maj),
                                     "val_accuracy": float((y[va] == maj).mean()),
                                     "uniform_chance": 1.0 / len(labels)}}
    out["test_scored"] = bool(score_test)
    out["feature_version"] = feature_version
    out["n_channels"] = int(X.shape[2])
    if score_test:
        print("SCORE-TEST: scoring the test split", file=sys.stderr, flush=True)
        out["majority_class_chance"]["test_accuracy"] = float((y[te] == maj).mean())
    out["models"], test_pred = _run_models(F, y, tr, va, te, groups, labels, seed, models, score_test)
    # hand-presence-only baseline: cell = (left present, right present); predict the train-majority class of the cell
    lp, rp = hand_presence(X, channel_names)
    key = lp.astype(int) * 2 + rp.astype(int)
    out["hand_presence_baseline"] = {
        "description": "features = (left hand present, right hand present); predict the train-majority class of that cell",
        "presence_agrees_with_class_hand": float((hand_group(y) == np.where(lp & rp, 2, np.where(lp, 0, 1))).mean())}
    for tag, sel in (("val", va), ("test", te)):
        if tag == "test" and not score_test:
            continue
        pred = np.empty(int(sel.sum()), dtype=int)
        for i, k in enumerate(key[sel]):
            pool = y[tr][key[tr] == k]
            pred[i] = np.bincount(pool).argmax() if len(pool) else maj
        out["hand_presence_baseline"][tag] = metrics(y[sel], pred, labels)
    if groups is not None and score_test:
        sess = groups[te]
        out["bootstrap"] = cluster_bootstrap(y[te], test_pred, sess, labels, n_boot, seed)
        if (sess == ROOT_SESSION).any():
            nr = sess != ROOT_SESSION
            out["bootstrap_excl_root"] = cluster_bootstrap(
                y[te][nr], {k: v[nr] for k, v in test_pred.items()}, sess[nr], labels, n_boot, seed)
    if ablations and score_test:
        raise ValueError("channel ablations are validation-only: do not combine them with score_test")
    # ablations (these and the legacy local-pos one) are NEVER test-scored, even when score_test is set
    for kind in ablations:
        if kind not in ("root", "rotations"):
            raise ValueError(f"unknown ablation {kind!r}; choose root or rotations")
        if channel_names is None:
            raise ValueError("channel ablations need channel_names (the npz meta.json)")
        ch = channel_mask(channel_names, kind)
        if not ch.any():
            raise ValueError(f"no {kind!r} channels in this layout")
        Fa = flatten_features(X[:, :, ch], feat_len)
        abl, _ = _run_models(Fa, y, tr, va, te, groups, labels, seed, models, False)
        out[f"ablation_{kind}_only"] = {"n_channels": int(ch.sum()), "n_features": int(Fa.shape[1]), "models": abl}
    has_local = True if channel_names is None else bool(channel_mask(channel_names, "local_pos").any())
    if ablation and has_local:
        ch = local_pos_channels(X.shape[2]) if channel_names is None else channel_mask(channel_names, "local_pos")
        mx = np.abs(X[:, :, ch]).max(axis=(0, 1))
        out["local_pos_stats"] = {"n_channels": int(ch.sum()), "n_channels_max_abs_above_1e-6": int((mx > 1e-6).sum()),
                                  "median_channel_max_abs": float(np.median(mx)), "max_abs": float(mx.max())}
        Fl = flatten_features(X[:, :, ch], feat_len)
        abl, _ = _run_models(Fl, y, tr, va, te, groups, labels, seed, models, False)
        out["ablation_local_pos_only"] = {"n_features": int(Fl.shape[1]), "models": abl}
    return out


def load_split_vector(npz_paths_file, splits_csv):
    sp = {}
    with open(splits_csv, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            sp[r["relative_path"]] = r["split"]
    paths = Path(npz_paths_file).read_text(encoding="utf-8").splitlines()
    return np.asarray([sp[p] for p in paths])


def load_session_vector(npz_paths_file, splits_csv):
    sp = {}
    with open(splits_csv, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            sp[r["relative_path"]] = r["session_id"]
    paths = Path(npz_paths_file).read_text(encoding="utf-8").splitlines()
    return np.asarray([sp[p] for p in paths])


def load_date_vector(npz_paths_file, splits_csv):
    """Recording date of every npz row (``date`` column of splits.csv); the cluster-bootstrap groups."""
    sp = {}
    with open(splits_csv, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            sp[r["relative_path"]] = r["date"]
    paths = Path(npz_paths_file).read_text(encoding="utf-8").splitlines()
    return np.asarray([sp[p] for p in paths])


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--npz", required=True)
    p.add_argument("--splits", default=str(Path(__file__).parent / "splits.csv"))
    p.add_argument("--feat-len", type=int, default=16)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default=None, help="results json (default: next to the npz)")
    p.add_argument("--score-test", action="store_true",
                   help="also score the test split (off by default: select via dataset_v2.grouped_cv, score test "
                        "once at the end)")
    p.add_argument("--ablations", nargs="+", choices=("root", "rotations"), default=[],
                   help="also train on root-only and/or rotations-only channels (chosen from the npz meta)")
    add_layout_args(p)
    a = p.parse_args(argv)
    if a.ablations and a.score_test:
        p.error("--ablations are validation-only: do not combine with --score-test")
    npz = Path(a.npz)
    layout = load_layout(npz, a.allow_legacy)
    d = np.load(npz)
    pf = npz.with_name(npz.stem + ".paths.txt")
    res = run_baselines(d["X"], d["y"], load_split_vector(pf, a.splits), a.feat_len, a.seed,
                        groups=load_date_vector(pf, a.splits), score_test=a.score_test,
                        channel_names=layout["channel_names"], feature_version=layout["feature_version"],
                        ablations=tuple(a.ablations))
    here = Path(__file__).parent
    with open(a.splits, newline="", encoding="utf-8") as f:
        in_npz = set(pf.read_text(encoding="utf-8").splitlines())
        res["splits_rows_not_in_npz"] = sorted(r["relative_path"] for r in csv.DictReader(f)
                                               if r["relative_path"] not in in_npz)
    res["inputs_sha256"] = {n: hashlib.sha256((here / n).read_bytes()).hexdigest()
                            for n in ("manifest.csv", "splits.csv")}
    res["inputs_sha256"]["npz"] = hashlib.sha256(npz.read_bytes()).hexdigest()  # deep_baseline refuses another npz
    out = Path(a.out) if a.out else npz.with_name(npz.stem + ".baselines.json")
    out.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"n": res["n"], "majority": res["majority_class_chance"],
                      **{m: {"selected": v["selected"], "val_macro_f1": v["val"]["macro_f1"],
                             **({"test_acc": v["test"]["accuracy"], "test_macro_f1": v["test"]["macro_f1"]}
                                if "test" in v else {})}
                         for m, v in res["models"].items()}}, indent=1))


if __name__ == "__main__":
    main()
