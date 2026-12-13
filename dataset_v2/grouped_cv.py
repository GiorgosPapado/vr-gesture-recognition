"""Date-grouped cross-validation over train+val for model selection (shared by logreg and GRU).

Model selection uses ONLY the train+val rows; whole recording dates go to one fold (never split across folds). The
test split is scored once, after selection, and only when ``--score-test`` is passed; that is logged to stderr and
recorded in the result json (``test_scored``). Never claims participant independence: dates are the grouping unit.

    python -m dataset_v2.grouped_cv --npz <dir>/vrgestures_v2.npz --model logreg --out <dir>/cv_logreg.json
    python -m dataset_v2.grouped_cv --npz <dir>/vrgestures_v2.npz --model gru --out <dir>/cv_gru.json --score-test
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import f1_score
from sklearn.preprocessing import StandardScaler

from .baselines import (
    GRIDS,
    MAX_ITER,
    flatten_features,
    load_date_vector,
    load_split_vector,
    make_model,
    metrics,
    redact_command,
    within_hand_metrics,
)
from .npz_layout import add_layout_args, load_layout, select_channels

GRU_GRID = [("weight_decay", v) for v in (0.0, 1e-6, 1e-5, 1e-4)]
DEFAULT_GRU_EPOCHS = 120


def grouped_folds(groups, n_folds=5, seed=0):
    """-> list of (train_idx, val_idx) over positions of ``groups``. Whole groups go to one fold: groups are
    shuffled by ``seed``, sorted by size (largest first) and greedily put into the currently smallest fold."""
    groups = np.asarray(groups)
    uniq = np.unique(groups)
    if len(uniq) < n_folds:
        raise ValueError(f"{len(uniq)} groups < {n_folds} folds")
    order = np.random.RandomState(seed).permutation(len(uniq))
    sizes = {g: int((groups == g).sum()) for g in uniq}
    order = sorted(order, key=lambda i: -sizes[uniq[i]])  # stable: ties keep the seeded shuffle
    fold_of, load = {}, [0] * n_folds
    for i in order:
        k = int(np.argmin(load))
        fold_of[uniq[i]] = k
        load[k] += sizes[uniq[i]]
    f = np.asarray([fold_of[g] for g in groups])
    return [(np.flatnonzero(f != k), np.flatnonzero(f == k)) for k in range(n_folds)]


def cv_scores(fit_predict, y, groups, candidates, labels, n_folds=5, seed=0):
    """``fit_predict(param, tr_idx, va_idx) -> predictions for va_idx`` (indices into the pool arrays).
    -> per candidate {param, fold_macro_f1, mean_macro_f1}; the caller picks the best (highest mean)."""
    folds = grouped_folds(groups, n_folds, seed)
    out = []
    for param in candidates:
        f1s = [float(f1_score(y[va], fit_predict(param, tr, va), labels=labels, average="macro", zero_division=0))
               for tr, va in folds]
        out.append({"param": {param[0]: param[1]}, "fold_macro_f1": f1s, "mean_macro_f1": float(np.mean(f1s))})
        print(f"cv {param} mean macro-F1 {np.mean(f1s):.4f}", file=sys.stderr, flush=True)
    return out


def _logreg_fns(X, y, seed, feat_len, chosen=None):
    """``chosen``: dict; each CV fit appends its n_iter_ to ``chosen[param]`` (convergence report)."""
    F = flatten_features(X, feat_len)

    def fit_predict(param, tr, va):
        sc = StandardScaler().fit(F[tr])
        m = make_model("logreg", param, seed).fit(sc.transform(F[tr]), y[tr])
        if chosen is not None:
            chosen.setdefault(param, []).append(int(np.max(m.n_iter_)))
        return m.predict(sc.transform(F[va]))

    def final(param, tr, te):  # -> (pred, scores, classes)
        sc = StandardScaler().fit(F[tr])
        m = make_model("logreg", param, seed).fit(sc.transform(F[tr]), y[tr])
        proba = m.predict_proba(sc.transform(F[te]))
        return m.classes_[proba.argmax(1)], proba, m.classes_
    return GRIDS["logreg"], fit_predict, final


def _gru_fns(X, y, labels, seed, epochs, chosen=None):
    """``chosen``: dict; each CV fit appends its best epoch to ``chosen[param]``."""
    from .deep_baseline import _logits, _predict, standardise, train_one
    lab = np.asarray(labels)
    yi = np.searchsorted(lab, y).astype(np.int64)

    def fit_predict(param, tr, va):
        Z = standardise(X.astype(np.float32), tr)
        m, info = train_one("gru", Z[tr], yi[tr], Z[va], yi[va], len(lab), seed, epochs, weight_decay=param[1])
        if chosen is not None:
            chosen.setdefault(param, []).append(info["selected_epoch"])
        return lab[_predict(m, Z[va])]

    def final(param, tr, te, n_epochs=epochs):
        Z = standardise(X.astype(np.float32), tr)
        m, _ = train_one("gru", Z[tr], yi[tr], None, None, len(lab), seed, n_epochs, weight_decay=param[1])
        lt = _logits(m, Z[te])
        return lab[lt.argmax(1)], lt, lab
    return GRU_GRID, fit_predict, final


def run_cv(X, y, split, groups, model="logreg", n_folds=5, seed=0, feat_len=16, epochs=DEFAULT_GRU_EPOCHS,
           score_test=False):
    """Select a hyper-parameter by date-grouped CV on train+val; refit on train+val; test only if ``score_test``.
    GRU: epoch selection inside a fold uses that fold's held-out rows, so its CV score is optimistic (equally for
    every candidate). The refit on train+val trains for the MEDIAN over folds of the CV-chosen best epoch of the
    winning weight_decay (``refit_epochs``) and keeps the last epoch."""
    pool = np.flatnonzero((split == "train") | (split == "val"))
    te = np.flatnonzero(split == "test")
    labels = sorted(int(v) for v in np.unique(y))
    chosen = {}
    Xp, yp, gp = X[pool], y[pool], np.asarray(groups)[pool]
    if model == "logreg":
        grid, fit_predict, _ = _logreg_fns(Xp, yp, seed, feat_len, chosen)
    else:
        grid, fit_predict, _ = _gru_fns(Xp, yp, labels, seed, epochs, chosen)
    res = cv_scores(fit_predict, yp, gp, grid, labels, n_folds, seed)
    best = max(range(len(grid)), key=lambda i: res[i]["mean_macro_f1"])
    out = {"model": model, "grouping": "recording date (date-grouped; no participant id exists)",
           "n_folds": n_folds, "seed": seed, "n_pool": int(len(pool)), "n_dates_pool": int(len(np.unique(gp))),
           "cv": res, "selected": {grid[best][0]: grid[best][1]}, "test_scored": bool(score_test)}
    vals = [g[1] for g in grid]
    out["selected_on_grid_edge"] = bool(grid[best][1] in (min(vals), max(vals)))  # reported, never hidden
    if model == "logreg":
        out["logreg"] = {"max_iter": MAX_ITER, "n_iter_per_fold": chosen[grid[best]],
                         "n_iter_reached_max_iter": bool(max(chosen[grid[best]]) >= MAX_ITER)}
    refit_epochs = None
    if model == "gru":
        per_fold = chosen[grid[best]]
        refit_epochs = int(np.median(per_fold))
        out["gru"] = {"cv_selected_epochs_per_fold": per_fold, "refit_epochs": refit_epochs, "max_epochs": epochs,
                      "hit_epoch_cap_any_fold": bool(max(per_fold) >= epochs),
                      "caveat": "CV scores pick the best epoch on the held-out fold, so they are optimistic (equally "
                                "for all candidates); the refit uses the median chosen epoch, last-epoch weights"}
    if score_test:
        print("SCORE-TEST: scoring the test split once with the CV-selected model", file=sys.stderr, flush=True)
        Xa, ya = X, y
        if model == "logreg":
            _, _, final = _logreg_fns(Xa, ya, seed, feat_len)
        else:
            _, _, final = _gru_fns(Xa, ya, labels, seed, epochs)
        pred, scores, cls = final(grid[best], pool, te, *([refit_epochs] if model == "gru" else []))
        out["test"] = metrics(y[te], pred, labels)
        out["within_hand"] = within_hand_metrics(scores, cls, y[te], labels)
    return out


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--npz", required=True)
    p.add_argument("--splits", default=str(Path(__file__).parent / "splits.csv"))
    p.add_argument("--model", choices=("logreg", "gru"), required=True)
    p.add_argument("--folds", type=int, default=5)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--feat-len", type=int, default=16)
    p.add_argument("--epochs", type=int, default=DEFAULT_GRU_EPOCHS, help="GRU maximum epochs (cap)")
    p.add_argument("--score-test", action="store_true",
                   help="also score the test split ONCE with the selected model (off by default; logged)")
    p.add_argument("--out", required=True)
    add_layout_args(p, channels=True)
    a = p.parse_args(argv)
    npz = Path(a.npz)
    layout = load_layout(npz, a.allow_legacy)
    if a.channels != "all" and a.score_test:
        p.error("--channels ablations are validation-only: do not combine with --score-test")
    d = np.load(npz)
    X, names = select_channels(d["X"], layout, a.channels)
    pf = npz.with_name(npz.stem + ".paths.txt")
    res = run_cv(X, d["y"], load_split_vector(pf, a.splits), load_date_vector(pf, a.splits), a.model, a.folds,
                 a.seed, a.feat_len, a.epochs, a.score_test)
    res["feature_version"] = layout["feature_version"]
    res["channels"] = {"subset": a.channels, "n_channels": int(X.shape[2])}
    res["command"] = redact_command(argv if argv is not None else sys.argv[1:], "python -m dataset_v2.grouped_cv")
    Path(a.out).write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"selected": res["selected"], "test_scored": res["test_scored"]}))


if __name__ == "__main__":
    main()
