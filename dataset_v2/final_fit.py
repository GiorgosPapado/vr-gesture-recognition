"""Final fit of the hand-v1 GRU on train+val (test dates excluded) and its artifact: weights + metadata sidecar.

The recipe (weight decay, refit epochs, last-epoch weights) is read from the committed, test-scored
``results_hand_v1/test_scored_gru.json`` and checked, never hard-coded. One seed (default 0), CPU, no validation,
no early stopping. The test split is never part of the fit. ``--identity-check`` predicts the test split ONCE to
compare with the stored test metrics (pass/fail only; it changes nothing and nothing is tuned or refit).

    python -m dataset_v2.final_fit --npz <dir>/vrgestures_v2.npz --out <artifact dir> [--identity-check]

``--out`` has no default and must be outside the repository: weights are never committed (see MODELS.md).
Files written: ``<model-id>.pt`` (tensors only: state_dict + scaler mean/std, load with ``weights_only=True``) and
``<model-id>.json`` (sidecar, validated by ``model_card``)."""
import argparse
import hashlib
import inspect
import json
import platform
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

from .baselines import load_date_vector, load_split_vector, metrics, redact_command
from .classes import CLASSES
from .deep_baseline import _git_commit, _logits, _sha, _torch, build_model, train_one
from .hand_contract import HAND_V1, N_CHANNELS, N_STEPS
from .model_card import CAVEATS, validate_sidecar
from .npz_layout import load_layout

DEFAULT_RECIPE = Path(__file__).parent / "results_hand_v1" / "test_scored_gru.json"
DEFAULT_MODEL_ID = "hand-v1-gru-r1"
SPLIT_SEED_USED = 19  # splits_report.json seed_used; the splits.csv in the repo is the committed result of it
IDENTITY_TOL = 1e-6


def load_recipe(path=DEFAULT_RECIPE):
    """Recipe from the committed scored result; ValueError if it is not the frozen hand-v1 GRU recipe."""
    r = json.loads(Path(path).read_text(encoding="utf-8"))
    problems = []
    if r.get("model") != "gru":
        problems.append("model != gru")
    if r.get("feature_version") != HAND_V1:
        problems.append(f"feature_version != {HAND_V1}")
    if r.get("test_scored") is not True:
        problems.append("test_scored is not true")
    if r.get("selected_on_grid_edge") is not False:
        problems.append("selected_on_grid_edge differs from the recorded False")
    if r.get("gru", {}).get("hit_epoch_cap_any_fold") is not False:
        problems.append("hit_epoch_cap_any_fold differs from the recorded False")
    if problems:
        raise ValueError(f"recipe file is not the frozen hand-v1 GRU recipe: {problems}")
    wd = float(r["selected"]["weight_decay"])
    chosen = [c for c in r["cv"] if float(c["param"]["weight_decay"]) == wd]
    if len(chosen) != 1:
        raise ValueError(f"recipe file: expected exactly one cv entry with the selected weight_decay, got {len(chosen)}")
    return {"weight_decay": wd, "epochs": int(r["gru"]["refit_epochs"]),
            "n_pool": int(r["n_pool"]), "n_dates_pool": int(r["n_dates_pool"]), "cv_seed": int(r["seed"]),
            "cv_macro_f1_selected": float(chosen[0]["mean_macro_f1"]),
            "test_accuracy": float(r["test"]["accuracy"]), "test_macro_f1": float(r["test"]["macro_f1"])}


def training_defaults():
    """lr, batch size, hidden size and dropout as ``train_one`` / ``build_model`` apply them (read from their signatures,
    so the sidecar cannot drift from what the fit used; the scored run used these defaults)."""
    t, b = inspect.signature(train_one).parameters, inspect.signature(build_model).parameters
    return {"lr": t["lr"].default, "batch_size": t["bs"].default, "hidden": b["hidden"].default,
            "dropout": b["dropout"].default}


def pool_mask(split):
    """train+val rows. The fit sees only these; test rows are never selected."""
    split = np.asarray(split)
    unknown = set(np.unique(split)) - {"train", "val", "test"}
    if unknown:
        raise ValueError(f"unknown split names {sorted(unknown)}")
    pool = (split == "train") | (split == "val")
    if not pool.any():
        raise ValueError("train+val pool is empty")
    return pool


def class_index(y, n_classes=len(CLASSES)):
    """Map class ids to 0..n-1. All ids must be present, so index i == CLASS_ID[CLASSES[i]] (the model output order)."""
    labels = sorted(int(v) for v in np.unique(y))
    if labels != list(range(n_classes)):
        raise ValueError(f"expected every class id 0..{n_classes - 1} in the pool, got {labels}")
    return np.searchsorted(np.asarray(labels), y).astype(np.int64)


def fit_final(X_pool, yi_pool, n_classes, seed, epochs, weight_decay):
    """Fit on the given (pool-only) rows with standardisation stats from those rows; last-epoch weights.
    -> model, {"mean": (C,), "std": (C,)}, last train loss. The std uses the same rule as ``standardise``
    (sd < 1e-6 -> 1); the training inputs are built from the returned stats, so training and the baked-in scaler agree."""
    X = X_pool.astype(np.float32)
    mu = X.mean(axis=(0, 1))
    sd = X.std(axis=(0, 1))
    sd = np.where(sd < 1e-6, 1.0, sd).astype(np.float32)
    Z = ((X - mu) / sd).astype(np.float32)  # the exact expression the exported graph applies, from the returned stats
    model, info = train_one("gru", Z, yi_pool, None, None, n_classes, seed, epochs, weight_decay=weight_decay)
    return model, {"mean": mu.astype(np.float32), "std": sd}, info["epochs"][-1]["train_loss"]


def identity_check(model, scaler, X_test, y_test_idx, recipe, n_classes=len(CLASSES)):
    """Predict the test rows ONCE and compare with the stored scored metrics. Pass/fail only; returns the numbers."""
    Z = ((X_test.astype(np.float32) - scaler["mean"]) / scaler["std"]).astype(np.float32)
    pred = _logits(model, Z).argmax(1)
    m = metrics(y_test_idx, pred, list(range(n_classes)))
    d_acc = abs(m["accuracy"] - recipe["test_accuracy"])
    d_f1 = abs(m["macro_f1"] - recipe["test_macro_f1"])
    return {"performed": True, "passed": bool(d_acc <= IDENTITY_TOL and d_f1 <= IDENTITY_TOL),
            "tolerance": IDENTITY_TOL, "refit_test_accuracy": m["accuracy"], "refit_test_macro_f1": m["macro_f1"],
            "stored_test_accuracy": recipe["test_accuracy"], "stored_test_macro_f1": recipe["test_macro_f1"],
            "abs_diff_accuracy": d_acc, "abs_diff_macro_f1": d_f1,
            "note": "pass/fail only; a failure changes nothing (same recipe, weights not bit-identical to the scored run)"}


def _dirty():
    """True if tracked files have uncommitted changes. If git cannot answer, that counts as dirty (never silently clean)."""
    try:
        out = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"], capture_output=True, text=True,
                             check=True, cwd=Path(__file__).parent, timeout=10).stdout
        return bool(out.strip())
    except Exception:
        return True


def _names_sha(names):
    return hashlib.sha256("\n".join(names).encode("utf-8")).hexdigest()


def build_sidecar(*, model_id, seed, recipe, scaler, names, data, identity, pt_sha256, train_loss, allow_dirty, command,
                  recipe_source, git_commit, dirty):
    torch = _torch()
    td = training_defaults()
    card = {
        "model_id": model_id, "feature_version": HAND_V1, "classes": list(CLASSES),
        "input": {"name": "hand_v1", "shape": ["B", N_STEPS, N_CHANNELS], "dtype": "float32",
                  "channel_names_sha256": _names_sha(names), "channel_names": list(names)},
        "scaler": {"mean": [float(v) for v in scaler["mean"]], "std": [float(v) for v in scaler["std"]],
                   "fit_on": "train+val"},
        "recipe": {"model": f"gru({N_CHANNELS}->{td['hidden']}, 1 layer, batch_first) + dropout {td['dropout']} + "
                            f"linear({td['hidden']}->{len(CLASSES)})", "optimizer": "adam",
                   "lr": td["lr"], "batch_size": td["batch_size"], "hidden": td["hidden"], "dropout": td["dropout"],
                   "weight_decay": recipe["weight_decay"], "epochs": recipe["epochs"],
                   "weights": "last epoch, no validation, no early stopping",
                   "refit_epochs_source": f"{recipe_source} (median of the CV-chosen fold epochs)"},
        "seed": seed, "final_train_loss": float(train_loss),
        "fit_split": "train+val (test dates excluded; owner decision)",
        "data": data,
        "code": {"git_commit": git_commit, "dirty": dirty, "allow_dirty": bool(allow_dirty), "command": command},
        "env": {"torch": torch.__version__, "numpy": np.__version__, "python": platform.python_version(),
                "threads": int(torch.get_num_threads()), "device": "cpu",
                "deterministic": "requested: use_deterministic_algorithms(True, warn_only=True); "
                                 "a setting, not a verified result"},
        "metrics_reference": {"source": recipe_source, "test_accuracy": recipe["test_accuracy"],
                              "test_macro_f1": recipe["test_macro_f1"],
                              "cv_macro_f1_selected": recipe["cv_macro_f1_selected"], "identity_check": identity},
        "caveats": list(CAVEATS), "pt_sha256": pt_sha256,
    }
    return validate_sidecar(card)


def class_index_with(y, mask):
    """Test-row labels as 0..23 indices (ids are the indices once all 24 exist in the whole npz)."""
    class_index(y)  # asserts all 24 ids exist in the npz
    return np.asarray(y[mask]).astype(np.int64)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--npz", required=True)
    p.add_argument("--splits", default=str(Path(__file__).parent / "splits.csv"))
    p.add_argument("--recipe", default=str(DEFAULT_RECIPE), help="committed test-scored GRU result json")
    p.add_argument("--out", required=True, help="artifact directory, outside the repository; no default")
    p.add_argument("--model-id", default=DEFAULT_MODEL_ID)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--identity-check", action="store_true",
                   help="predict the test split once and compare with the stored scored metrics (pass/fail only)")
    p.add_argument("--allow-dirty", action="store_true",
                   help="allow a tracked-file-dirty git tree, or one whose state git cannot report (recorded)")
    p.add_argument("--allow-custom-recipe", action="store_true",
                   help="allow --recipe to differ from the committed recipe file (recorded; not for a shipped model)")
    a = p.parse_args(argv)
    out = Path(a.out).resolve()
    repo = Path(__file__).resolve().parents[1]
    if out == repo or repo in out.parents:
        p.error("--out must be outside the repository (weights are never committed)")
    dirty = _dirty()
    if dirty and not a.allow_dirty:
        p.error("git tree has uncommitted changes to tracked files (or git cannot report its state): "
                "commit them or pass --allow-dirty (recorded)")
    custom = Path(a.recipe).resolve() != DEFAULT_RECIPE.resolve()
    if custom and not a.allow_custom_recipe:
        p.error("--recipe is not the committed recipe file: pass --allow-custom-recipe to use it anyway (recorded)")
    recipe = load_recipe(a.recipe)
    npz = Path(a.npz)
    layout = load_layout(npz)  # refuses a non-hand-v1 / unversioned npz
    if layout["feature_version"] != HAND_V1:
        raise ValueError(f"npz feature_version {layout['feature_version']!r} != {HAND_V1!r}")
    d = np.load(npz)
    X, y = d["X"], d["y"]
    if X.shape[1:] != (N_STEPS, N_CHANNELS):
        raise ValueError(f"X shape {X.shape[1:]} != {(N_STEPS, N_CHANNELS)}")
    pf = npz.with_name(npz.stem + ".paths.txt")
    split = load_split_vector(pf, a.splits)
    dates = load_date_vector(pf, a.splits)
    pool = pool_mask(split)
    n_dates = len(np.unique(dates[pool]))
    if (int(pool.sum()), n_dates) != (recipe["n_pool"], recipe["n_dates_pool"]):
        raise RuntimeError(f"pool ({int(pool.sum())} rows, {n_dates} dates) != recipe ({recipe['n_pool']}, "
                           f"{recipe['n_dates_pool']}): wrong npz or splits")
    yi = class_index(y[pool])
    t0 = time.time()
    model, scaler, last_loss = fit_final(X[pool], yi, len(CLASSES), a.seed, recipe["epochs"], recipe["weight_decay"])
    print(f"fitted seed {a.seed} {recipe['epochs']} epochs in {time.time() - t0:.0f}s, last train loss {last_loss:.4f}",
          file=sys.stderr, flush=True)
    identity = {"performed": False, "reason": "not requested (--identity-check not given)"}
    if a.identity_check:
        te = np.asarray(split) == "test"
        print("IDENTITY-CHECK: reading the test split once (pass/fail only)", file=sys.stderr, flush=True)
        identity = identity_check(model, scaler, X[te], class_index_with(y, te), recipe)
        print(json.dumps(identity, indent=1))
    torch = _torch()
    out.mkdir(parents=True, exist_ok=True)
    pt = out / f"{a.model_id}.pt"
    torch.save({"state_dict": model.state_dict(), "scaler_mean": torch.from_numpy(scaler["mean"]),
                "scaler_std": torch.from_numpy(scaler["std"])}, pt)
    data = {"npz_sha256": _sha(npz), "splits_sha256": _sha(a.splits), "paths_sha256": _sha(pf),
            "split_seed_used": SPLIT_SEED_USED, "grouping_key": "date", "n_pool": int(pool.sum()),
            "n_dates_pool": n_dates, "n_test_in_fit": 0, "recipe_sha256": _sha(a.recipe),
            "recipe_custom": custom}
    card = build_sidecar(model_id=a.model_id, seed=a.seed, recipe=recipe, scaler=scaler, names=layout["channel_names"],
                         data=data, identity=identity, pt_sha256=_sha(pt), train_loss=last_loss,
                         allow_dirty=a.allow_dirty, git_commit=_git_commit(), dirty=dirty,
                         recipe_source=("custom recipe file (--allow-custom-recipe)" if custom
                                        else "dataset_v2/results_hand_v1/test_scored_gru.json"),
                         command=redact_command(argv if argv is not None else sys.argv[1:],
                                                "python -m dataset_v2.final_fit"))
    (out / f"{a.model_id}.json").write_text(json.dumps(card, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {pt.name} and {a.model_id}.json (pt sha256 {card['pt_sha256']})")


if __name__ == "__main__":
    main()
