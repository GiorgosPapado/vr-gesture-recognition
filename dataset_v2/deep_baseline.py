"""Small neural baselines (1D-CNN, GRU) on the stored (N, T, C) series of VRGestures v2. Needs torch (optional).

Same npz and ``splits.csv`` as ``baselines.py``. Channels are standardised with train statistics only; for each
model the epoch is chosen on val macro-F1 only (best epoch's weights are kept), then the chosen model is scored on
test ONCE and only with ``--score-test`` (otherwise ``test_scored: false``, val metrics only). Reported: accuracy,
macro-F1, within-hand accuracy / macro-F1 (ORACLE: uses the true hand group, see
``baselines.within_hand_metrics``), date-cluster bootstrap 95% CIs over all seeds
(``baselines.cluster_bootstrap``) and the paired difference against the logistic regression of the
``--baselines-json`` file (refit with its selected C and feat_len, same bootstrap resamples).
Both ``--baselines-json`` and ``--out`` are required; a mismatching npz hash or logreg refit is fatal.

    python -m dataset_v2.deep_baseline --npz <dir>/vrgestures_v2.npz --baselines-json <dir>/vrgestures_v2.baselines.json \\
        --out <dir>/deep_baseline_results.json [--score-test]
"""
import argparse
import hashlib
import json
import platform
import random
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
from sklearn.preprocessing import StandardScaler

from .baselines import (
    N_BOOT,
    WITHIN_HAND_DEFINITION,
    cluster_bootstrap,
    flatten_features,
    load_date_vector,
    load_split_vector,
    make_model,
    metrics,
    redact_command,
    within_hand_metrics,
)
from .npz_layout import add_layout_args, load_layout, select_channels

MODELS = ("cnn", "gru")


def _torch():
    try:
        import torch
    except ImportError as e:  # pragma: no cover
        raise SystemExit("deep_baseline needs torch: pip install torch --index-url https://download.pytorch.org/whl/cpu") from e
    return torch


def build_model(name, n_channels, n_classes, hidden=64, dropout=0.3):
    torch = _torch()
    nn = torch.nn

    class CNN(nn.Module):
        def __init__(self):
            super().__init__()
            self.net = nn.Sequential(
                nn.Conv1d(n_channels, hidden, 5, padding=2), nn.BatchNorm1d(hidden), nn.ReLU(),
                nn.Conv1d(hidden, hidden, 5, padding=2), nn.BatchNorm1d(hidden), nn.ReLU(),
                nn.AdaptiveAvgPool1d(1), nn.Flatten(), nn.Dropout(dropout), nn.Linear(hidden, n_classes))

        def forward(self, x):  # x: (B, T, C)
            return self.net(x.transpose(1, 2))

    class GRU(nn.Module):
        def __init__(self):
            super().__init__()
            self.rnn = nn.GRU(n_channels, hidden, batch_first=True)
            self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(hidden, n_classes))

        def forward(self, x):
            _, h = self.rnn(x)
            return self.head(h[-1])

    return CNN() if name == "cnn" else GRU()


def standardise(X, tr):
    """Per-channel mean/std over train samples and time; applied to all."""
    mu = X[tr].mean(axis=(0, 1), keepdims=True)
    sd = X[tr].std(axis=(0, 1), keepdims=True)
    return ((X - mu) / np.where(sd < 1e-6, 1.0, sd)).astype(np.float32)


def _logits(model, X, bs=512):
    torch = _torch()
    model.eval()
    with torch.no_grad():
        return np.concatenate([model(torch.from_numpy(X[i:i + bs])).numpy() for i in range(0, len(X), bs)])


def _predict(model, X, bs=512):
    return _logits(model, X, bs).argmax(1)


def train_one(name, Xtr, ytr, Xva, yva, n_classes, seed, epochs=30, lr=2e-3, bs=64, weight_decay=1e-4):
    """Train with Adam; keep the weights of the epoch with the best val macro-F1 (val only). -> model, log.

    ``Xva is None``: no epoch selection, the weights after the last epoch are kept (final refit on train+val)."""
    import copy

    from sklearn.metrics import f1_score
    torch = _torch()
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True, warn_only=True)
    torch.set_num_threads(max(1, min(4, torch.get_num_threads())))
    model = build_model(name, Xtr.shape[2], n_classes)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    gen = torch.Generator().manual_seed(seed)
    xt, yt = torch.from_numpy(Xtr), torch.from_numpy(ytr)
    labels = list(range(n_classes))
    best, log = (-1.0, None, -1), []
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(len(xt), generator=gen)
        tot = 0.0
        for i in range(0, len(xt), bs):
            b = perm[i:i + bs]
            if len(b) < 2:  # BatchNorm needs >1 sample
                continue
            opt.zero_grad()
            loss = torch.nn.functional.cross_entropy(model(xt[b]), yt[b])
            loss.backward()
            opt.step()
            tot += float(loss.detach()) * len(b)
        if Xva is None:
            log.append({"epoch": ep + 1, "train_loss": tot / len(xt)})
            best = (0.0, copy.deepcopy(model.state_dict()), ep + 1)
            continue
        f1 = float(f1_score(yva, _predict(model, Xva), labels=labels, average="macro", zero_division=0))
        log.append({"epoch": ep + 1, "train_loss": tot / len(xt), "val_macro_f1": f1})
        if f1 > best[0]:
            best = (f1, copy.deepcopy(model.state_dict()), ep + 1)
    model.load_state_dict(best[1])
    return model, {"selected_epoch": best[2], "best_val_macro_f1": best[0], "epochs": log,
                   "hit_epoch_cap": best[2] == epochs}


def run_deep(X, y, split, groups=None, seeds=(0,), models=MODELS, epochs=30, n_boot=N_BOOT, logreg=None, feat_len=16,
             score_test=False, weight_decay=1e-4):
    """``weight_decay`` (Adam, every model) is recorded in the result; pass the grouped_cv-selected value.
    ``logreg`` = {"C": float[, "stored_test_accuracy": float]} adds a refit logistic regression for the paired
    difference. Each model is trained once per seed; ``out["models"][m]`` holds the FIRST seed's run,
    ``per_seed`` / ``mean_std`` summarise all seeds, and the bootstrap CIs use the test predictions of ALL seeds
    (seed-mean metric per resample, see ``cluster_bootstrap``). Within-hand accuracy / macro-F1 (see
    ``baselines.within_hand_metrics``) are reported next to the 24-way numbers. A logreg refit that does not
    reproduce ``stored_test_accuracy`` raises RuntimeError. Test is predicted and scored only with
    ``score_test=True`` (``test_scored`` in the result); otherwise only val metrics are produced (no logreg
    refit, no bootstrap)."""
    seeds = [int(s) for s in ([seeds] if np.isscalar(seeds) else seeds)]
    seed = seeds[0]
    tr, va, te = (split == "train"), (split == "val"), (split == "test")
    if not (tr.any() and va.any() and te.any()):
        raise ValueError("train/val/test must all be non-empty")
    labels = sorted(int(v) for v in np.unique(y))
    idx = {c: i for i, c in enumerate(labels)}
    yi = np.asarray([idx[int(v)] for v in y], dtype=np.int64)
    Xs = standardise(X.astype(np.float32), tr)
    out = {"n": {"train": int(tr.sum()), "val": int(va.sum()), "test": int(te.sum())}, "labels": labels,
           "seed": seed, "seeds": seeds, "epochs": epochs, "weight_decay": float(weight_decay), "models_trained": list(models),
           "test_scored": bool(score_test),
           "ci_note": "the test split holds only a few recording dates, so percentile CIs over dates are very wide",
           "within_hand_definition": WITHIN_HAND_DEFINITION,
           "ci_scope": f"bootstrap over test dates; metric = mean over all {len(seeds)} seeds {seeds} in each "
                       "resample (models[*] holds the first seed's run; mean/std over seeds in models[*].mean_std)",
           "input_shape": list(X.shape[1:]), "models": {}}
    test_pred = {}
    for name in models:
        runs = []
        for sd in seeds:
            t0 = time.time()
            m, info = train_one(name, Xs[tr], yi[tr], Xs[va], yi[va], len(labels), sd, epochs,
                                weight_decay=weight_decay)
            print(f"trained {name} seed {sd} {time.time() - t0:.0f}s best epoch {info['selected_epoch']}",
                  file=sys.stderr, flush=True)
            lab = np.asarray(labels)
            run = {**info, "seed": sd, "n_params": int(sum(p.numel() for p in m.parameters())),
                   "train_seconds": time.time() - t0, "val": metrics(y[va], lab[_predict(m, Xs[va])], labels)}
            if score_test:
                lt = _logits(m, Xs[te])  # test predicted once per trained model
                pred = lab[lt.argmax(1)]
                run["test"] = metrics(y[te], pred, labels)
                run["within_hand"] = within_hand_metrics(lt, labels, y[te], labels)
                test_pred.setdefault(name, []).append(pred)
            runs.append(run)
        ms = {}
        if score_test:
            for key, vals in (("test_accuracy", [r["test"]["accuracy"] for r in runs]),
                              ("test_macro_f1", [r["test"]["macro_f1"] for r in runs]),
                              ("within_hand_accuracy", [r["within_hand"]["accuracy"] for r in runs]),
                              ("within_hand_macro_f1", [r["within_hand"]["macro_f1"] for r in runs])):
                ms[key + "_mean"] = float(np.mean(vals))
                if key.startswith("test"):
                    ms[key + "_std"] = float(np.std(vals, ddof=0))
        vf = [r["val"]["macro_f1"] for r in runs]
        ms.update({"val_macro_f1_mean": float(np.mean(vf)), "val_macro_f1_std": float(np.std(vf, ddof=0))})
        out["models"][name] = {
            **runs[0],
            "per_seed": [{"seed": r["seed"], "val_macro_f1": r["val"]["macro_f1"],
                          "selected_epoch": r["selected_epoch"], "hit_epoch_cap": r["hit_epoch_cap"],
                          **({"test_accuracy": r["test"]["accuracy"], "test_macro_f1": r["test"]["macro_f1"],
                              "within_hand_accuracy": r["within_hand"]["accuracy"],
                              "within_hand_macro_f1": r["within_hand"]["macro_f1"]} if score_test else {})}
                         for r in runs],
            "mean_std": ms, "hit_epoch_cap_any": any(r["hit_epoch_cap"] for r in runs)}
    if score_test:
        print("SCORE-TEST: scoring the test split", file=sys.stderr, flush=True)
    if score_test and logreg is not None:
        F = flatten_features(X, feat_len)
        sc = StandardScaler().fit(F[tr])
        lr = make_model("logreg", ("C", logreg["C"]), seed).fit(sc.transform(F[tr]), y[tr])
        test_pred["logreg"] = lr.predict(sc.transform(F[te]))
        out["logreg_refit"] = {"C": logreg["C"], "feat_len": feat_len, "test": metrics(y[te], test_pred["logreg"], labels)}
        stored = logreg.get("stored_test_accuracy")
        if stored is not None:
            check_refit_matches(out["logreg_refit"]["test"]["accuracy"], stored)
            out["logreg_refit_matches_stored"] = True
    if groups is not None and score_test:
        sess = np.asarray(groups)[te]
        pairs = [(m, "logreg") for m in models] if logreg is not None else []
        out["bootstrap"] = cluster_bootstrap(y[te], test_pred, sess, labels, n_boot, seed, diff_pairs=pairs)
    return out


def check_refit_matches(refit_accuracy, stored, tol=1e-6):
    """Hard failure (not a warning): paired differences against a different logreg than the published one are void."""
    if abs(refit_accuracy - stored) > tol:
        raise RuntimeError(f"logreg refit test accuracy {refit_accuracy!r} != stored {stored!r}: the npz, split or "
                           "baselines json differ from the run that produced the baselines json")


def check_npz_hash(npz_sha256, expected):
    """Hard failure when the npz is not the one the baselines json was produced from; a baselines json without
    a recorded npz hash (``expected`` None) is also refused."""
    if expected is None:
        raise RuntimeError("baselines json has no inputs_sha256.npz: re-run dataset_v2.baselines to record it")
    if npz_sha256 != expected:
        raise RuntimeError(f"npz sha256 {npz_sha256} != {expected} recorded in the baselines json: "
                           "re-run baselines on this npz, or pass the matching npz")


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _git_commit():
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True,
                              cwd=Path(__file__).parent, timeout=10).stdout.strip()
    except Exception:  # not a git checkout / git missing
        return None


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--npz", required=True)
    p.add_argument("--splits", default=str(Path(__file__).parent / "splits.csv"))
    p.add_argument("--baselines-json", required=True,
                   help="results json written by dataset_v2.baselines for this npz and split (input; never overwritten)")
    p.add_argument("--epochs", type=int, default=30, help="epoch cap (use the grouped_cv refit_epochs / cap)")
    p.add_argument("--weight-decay", type=float, default=1e-4, help="Adam weight decay (use the grouped_cv-selected one)")
    p.add_argument("--models", nargs="+", choices=MODELS, default=list(MODELS),
                   help="models to train (e.g. only gru when the settings were selected for the GRU)")
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4],
                   help="train every model once per seed; bootstrap CIs use all seeds")
    p.add_argument("--out", required=True, help="results json to write; no default, so committed results are never "
                                                "overwritten by accident")
    p.add_argument("--score-test", action="store_true",
                   help="also score the test split (off by default; do it once, at the end)")
    add_layout_args(p, channels=True)
    a = p.parse_args(argv)
    torch = _torch()
    npz = Path(a.npz)
    npz_sha = hashlib.sha256(npz.read_bytes()).hexdigest()
    base = json.loads(Path(a.baselines_json).read_text(encoding="utf-8"))
    check_npz_hash(npz_sha, base.get("inputs_sha256", {}).get("npz"))
    layout = load_layout(npz, a.allow_legacy)
    if base.get("feature_version") != layout["feature_version"]:
        raise RuntimeError(f"baselines json feature_version {base.get('feature_version')!r} != npz "
                           f"{layout['feature_version']!r}: re-run dataset_v2.baselines on this npz")
    if a.channels != "all" and a.score_test:
        p.error("--channels ablations are validation-only: do not combine with --score-test")
    d = np.load(npz)
    X, _ = select_channels(d["X"], layout, a.channels)
    pf = npz.with_name(npz.stem + ".paths.txt")
    res = run_deep(X, d["y"], load_split_vector(pf, a.splits), load_date_vector(pf, a.splits), a.seeds,
                   models=tuple(a.models), epochs=a.epochs, weight_decay=a.weight_decay,
                   feat_len=base["feat_len"], score_test=a.score_test,
                   logreg={"C": base["models"]["logreg"]["selected"]["C"],
                           "stored_test_accuracy": base["models"]["logreg"].get("test", {}).get("accuracy")})
    res["feature_version"] = layout["feature_version"]
    res["channels"] = {"subset": a.channels, "n_channels": int(X.shape[2])}
    res["reference_logreg_in_baselines_json"] = base["models"]["logreg"].get("test")
    res["provenance"] = {"command": redact_command(argv if argv is not None else sys.argv[1:],
                                                    "python -m dataset_v2.deep_baseline"),
                         "seeds": a.seeds, "npz_sha256": npz_sha,
                         "splits_sha256": _sha(a.splits), "baselines_results_sha256": _sha(a.baselines_json),
                         "git_commit": _git_commit(), "torch_num_threads": torch.get_num_threads(),
                         "deterministic_algorithms": "warn_only",
                         "torch_version": torch.__version__, "python": platform.python_version(),
                         "device": "cpu"}
    Path(a.out).write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"n": res["n"], "test_scored": res["test_scored"],
                      **{m: {"epoch": v["selected_epoch"], "val_macro_f1": v["val"]["macro_f1"],
                             **({"test_acc": v["test"]["accuracy"], "test_macro_f1": v["test"]["macro_f1"]}
                                if "test" in v else {})} for m, v in res["models"].items()}}, indent=1))


if __name__ == "__main__":
    main()
