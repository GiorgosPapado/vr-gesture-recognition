"""Pre-training fixes B1: hash checks, within-hand metric, all-seed bootstrap, grouped CV, provenance scrub."""
import json

import numpy as np
import pytest

from dataset_v2.baselines import cluster_bootstrap, redact_command, within_hand_metrics, within_hand_predict
from dataset_v2.grouped_cv import grouped_folds, run_cv


def test_hash_and_refit_mismatch_fail():
    pytest.importorskip("torch")
    from dataset_v2.deep_baseline import check_npz_hash, check_refit_matches
    check_npz_hash("abc", "abc")
    with pytest.raises(RuntimeError):
        check_npz_hash("abc", None)  # missing recorded hash is refused
    with pytest.raises(RuntimeError):
        check_npz_hash("abc", "def")
    check_refit_matches(0.5, 0.5)
    with pytest.raises(RuntimeError):
        check_refit_matches(0.5, 0.6)


def test_deep_cli_requires_explicit_paths():
    pytest.importorskip("torch")
    from dataset_v2.deep_baseline import main
    with pytest.raises(SystemExit):
        main(["--npz", "x.npz"])  # --baselines-json and --out are required


def test_within_hand_metric_synthetic():
    # ids: 0 = Left (<=10), 11 = Right, 22 = both. Scores favour the WRONG hand for row 0 and the right class
    # for rows 1, 2; row 3 picks the wrong class inside the right group.
    cls = np.array([0, 1, 11, 12, 22, 23])
    y = np.array([0, 11, 22, 12])
    scores = np.array([[0.1, 0.2, 0.9, 0.0, 0.0, 0.0],   # best overall = 11 (wrong hand); within left -> 1 (wrong)
                       [0.0, 0.0, 0.8, 0.1, 0.0, 0.0],   # -> 11 correct
                       [0.0, 0.0, 0.0, 0.0, 0.7, 0.1],   # -> 22 correct
                       [0.0, 0.0, 0.9, 0.2, 0.0, 0.0]])  # within right -> 11 (wrong, true 12)
    pred = within_hand_predict(scores, cls, y)
    assert pred.tolist() == [1, 11, 22, 11]
    r = within_hand_metrics(scores, cls, y, [0, 1, 11, 12, 22, 23])
    assert r["accuracy"] == 0.5
    # per-class F1: 0 -> 0, 1 -> 0 (pred only), 11 -> 2/3, 12 -> 0, 22 -> 1, 23 -> 0; mean over 6 labels
    assert r["macro_f1"] == pytest.approx((2 / 3 + 1) / 6)


def test_bootstrap_uses_all_seeds():
    y = np.array([0, 1] * 20)
    g = np.repeat(np.arange(10), 4)
    good, bad = y.copy(), 1 - y
    one = cluster_bootstrap(y, {"m": good}, g, [0, 1], n_boot=30, seed=1)
    two = cluster_bootstrap(y, {"m": [good, bad]}, g, [0, 1], n_boot=30, seed=1)
    assert one["n_seeds"] == {"m": 1} and two["n_seeds"] == {"m": 2}
    assert one["models"]["m"]["accuracy_ci95"] == [1.0, 1.0]
    assert two["models"]["m"]["accuracy_ci95"] == [0.5, 0.5]  # mean of a perfect and an always-wrong seed
    assert "aggregation" in two


def test_grouped_folds_never_split_a_date():
    dates = np.repeat([f"2023-01-{d:02d}" for d in range(1, 13)], [5, 9, 3, 7, 4, 6, 8, 2, 5, 6, 7, 4])
    folds = grouped_folds(dates, 4, seed=3)
    seen = []
    for tr, va in folds:
        assert not set(dates[tr]) & set(dates[va])
        seen.append(set(dates[va]))
    assert sum(len(s) for s in seen) == 12 and len(set.union(*seen)) == 12  # each date validated exactly once
    assert sorted(np.concatenate([va for _, va in folds]).tolist()) == list(range(len(dates)))
    with pytest.raises(ValueError):
        grouped_folds(dates, 20)


def test_run_cv_test_only_when_flagged():
    rng = np.random.RandomState(0)
    n = 120
    y = np.arange(n) % 3
    X = rng.randn(n, 6, 4).astype(np.float32) * 0.3
    X[:, :, 0] += y[:, None]
    dates = np.array([f"d{i % 12}" for i in range(n)])
    split = np.array(["train" if int(d[1:]) < 8 else "val" if int(d[1:]) < 10 else "test" for d in dates])
    r = run_cv(X, y, split, dates, "logreg", n_folds=3, feat_len=3)
    assert r["test_scored"] is False and "test" not in r and r["n_dates_pool"] == 10
    assert isinstance(r["selected_on_grid_edge"], bool) and r["logreg"]["max_iter"] == 5000
    assert r["logreg"]["n_iter_reached_max_iter"] is False and len(r["cv"]) == 6  # grid extends to C=100
    r = run_cv(X, y, split, dates, "logreg", n_folds=3, feat_len=3, score_test=True)
    assert r["test_scored"] is True and 0 <= r["test"]["accuracy"] <= 1 and "within_hand" in r


def test_redact_command_removes_paths():
    cmd = redact_command(["--npz", r"C:\Users\someone\data\v.npz", "--out=/home/x/y.json", "--seeds", "0", "1",
                          "rel/path.json"], "python -m dataset_v2.deep_baseline")
    assert "someone" not in cmd and "home" not in cmd and "C:" not in cmd
    assert "--npz <abs>/v.npz" in cmd and "--out=<abs>/y.json" in cmd and "rel/path.json" in cmd


def test_deep_main_fails_on_npz_hash_mismatch(tmp_path):
    pytest.importorskip("torch")
    from dataset_v2.deep_baseline import main
    npz = tmp_path / "v.npz"
    npz.write_bytes(b"not really an npz")
    base = tmp_path / "b.json"
    base.write_text(json.dumps({"inputs_sha256": {"npz": "0" * 64}}), encoding="utf-8")
    with pytest.raises(RuntimeError, match="sha256"):
        main(["--npz", str(npz), "--baselines-json", str(base), "--out", str(tmp_path / "o.json")])
    base.write_text(json.dumps({"inputs_sha256": {}}), encoding="utf-8")
    with pytest.raises(RuntimeError, match="no inputs_sha256"):
        main(["--npz", str(npz), "--baselines-json", str(base), "--out", str(tmp_path / "o.json")])
    assert not (tmp_path / "o.json").exists()


def test_within_hand_predicted_group_variant():
    cls = np.array([0, 1, 11, 12])
    y = np.array([0, 12])
    scores = np.array([[0.1, 0.2, 0.9, 0.0], [0.0, 0.0, 0.1, 0.9]])
    r = within_hand_metrics(scores, cls, y, [0, 1, 11, 12])
    assert "oracle" in r["definition"]
    assert r["accuracy"] == 0.5 and r["predicted_group"]["accuracy"] == 0.5  # row 0: model's own group is right
    assert within_hand_predict(scores, cls, y, oracle=False).tolist() == [11, 12]


def test_baselines_test_only_with_flag():
    from dataset_v2.baselines import run_baselines
    rng = np.random.RandomState(0)
    y = np.arange(60) % 3
    X = rng.randn(60, 6, 8).astype(np.float32)
    X[:, :, 0] += y[:, None]
    split = np.array((["train"] * 6 + ["val"] * 2 + ["test"] * 2) * 6)
    r = run_baselines(X, y, split, feat_len=3, models=("logreg",), ablation=False)
    assert r["test_scored"] is False and "test" not in r["models"]["logreg"]
    assert "test_accuracy" not in r["majority_class_chance"] and "test" not in r["hand_presence_baseline"]
    r = run_baselines(X, y, split, feat_len=3, models=("logreg",), ablation=False, score_test=True)
    assert r["test_scored"] is True and "test" in r["models"]["logreg"]


def _tiny_seq():
    rng = np.random.RandomState(0)
    n = 90
    y = np.arange(n) % 3
    X = rng.randn(n, 6, 4).astype(np.float32) * 0.3
    X[:, :, 0] += y[:, None]
    return X, y


def test_run_cv_gru_records_median_epoch():
    pytest.importorskip("torch")
    X, y = _tiny_seq()
    dates = np.array([f"d{i % 9}" for i in range(len(y))])
    split = np.array(["train" if int(d[1:]) < 6 else "val" if int(d[1:]) < 7 else "test" for d in dates])
    r = run_cv(X, y, split, dates, "gru", n_folds=3, epochs=3, score_test=True)
    g = r["gru"]
    assert len(g["cv_selected_epochs_per_fold"]) == 3 and 1 <= g["refit_epochs"] <= 3
    assert g["refit_epochs"] == int(np.median(g["cv_selected_epochs_per_fold"])) and "caveat" in g
    assert g["hit_epoch_cap_any_fold"] == (max(g["cv_selected_epochs_per_fold"]) >= 3)
    assert r["test_scored"] and 0 <= r["test"]["accuracy"] <= 1
    assert isinstance(r["selected_on_grid_edge"], bool)


def test_gru_grid_extends_below_1e5_and_default_epochs():
    from dataset_v2.grouped_cv import DEFAULT_GRU_EPOCHS, GRU_GRID
    assert [v for _, v in GRU_GRID] == [0.0, 1e-6, 1e-5, 1e-4] and DEFAULT_GRU_EPOCHS == 120


def test_deep_run_records_weight_decay():
    pytest.importorskip("torch")
    from dataset_v2.deep_baseline import run_deep
    X, y = _tiny_seq()
    split = np.array((["train"] * 6 + ["val"] * 2 + ["test"] * 2) * 9)
    r = run_deep(X, y, split, None, seeds=(0,), models=("gru",), epochs=2, weight_decay=1e-6)
    assert r["weight_decay"] == 1e-6 and r["epochs"] == 2 and r["models_trained"] == ["gru"]


def test_deep_run_without_score_test_has_no_test_metrics():
    pytest.importorskip("torch")
    from dataset_v2.deep_baseline import run_deep
    X, y = _tiny_seq()
    split = np.array((["train"] * 6 + ["val"] * 2 + ["test"] * 2) * 9)
    groups = np.array([f"{s}{i % 2}" for i, s in enumerate(split)])
    r = run_deep(X, y, split, groups, seeds=(0,), models=("gru",), epochs=2, n_boot=5, logreg={"C": 1.0})
    assert r["test_scored"] is False and "test" not in r["models"]["gru"] and "bootstrap" not in r


def test_train_one_without_val_keeps_last_epoch():
    pytest.importorskip("torch")
    from dataset_v2.deep_baseline import train_one
    X, y = _tiny_seq()
    m, info = train_one("gru", X, y, None, None, 3, 0, epochs=2)
    assert info["selected_epoch"] == 2 and len(info["epochs"]) == 2 and m is not None
