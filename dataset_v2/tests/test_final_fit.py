import csv
import json
import subprocess

import numpy as np
import pytest

pytest.importorskip("torch")

from dataset_v2 import final_fit  # noqa: E402
from dataset_v2.classes import CLASSES  # noqa: E402
from dataset_v2.deep_baseline import _sha, _torch  # noqa: E402
from dataset_v2.hand_contract import HAND_V1, N_CHANNELS, N_STEPS  # noqa: E402
from dataset_v2.model_card import REQUIRED_KEYS, validate_sidecar  # noqa: E402


@pytest.fixture(autouse=True)
def _restore_torch_global_state():
    """train_one switches on deterministic algorithms and caps the threads; undo it so other tests are unaffected."""
    torch = _torch()
    det, warn_only, threads = (torch.are_deterministic_algorithms_enabled(),
                               torch.is_deterministic_algorithms_warn_only_enabled(), torch.get_num_threads())
    yield
    torch.use_deterministic_algorithms(det, warn_only=warn_only)
    torch.set_num_threads(threads)


def _data(n=60, T=8, C=6, k=3, seed=0):
    rng = np.random.RandomState(seed)
    y = np.arange(n) % k
    X = (rng.randn(n, T, C) * 0.3).astype(np.float32)
    X[:, :, 0] += y[:, None]
    split = np.array((["train"] * 6 + ["val"] * 2 + ["test"] * 2) * (n // 10))
    return X, y, split


def _state(model):
    return {k: v.clone() for k, v in model.state_dict().items()}


def test_recipe_read_from_committed_json():
    r = final_fit.load_recipe()
    assert (r["weight_decay"], r["epochs"], r["n_pool"], r["n_dates_pool"]) == (1e-5, 94, 6209, 8)


@pytest.mark.parametrize("key,val", [("test_scored", False), ("feature_version", "v0-pos150"),
                                     ("selected_on_grid_edge", True), ("model", "logreg")])
def test_recipe_rejects_changed_flags(tmp_path, key, val):
    r = json.loads(final_fit.DEFAULT_RECIPE.read_text(encoding="utf-8"))
    r[key] = val
    f = tmp_path / "r.json"
    f.write_text(json.dumps(r), encoding="utf-8")
    with pytest.raises(ValueError, match="frozen hand-v1 GRU recipe"):
        final_fit.load_recipe(f)


def test_recipe_rejects_epoch_cap_hit(tmp_path):
    r = json.loads(final_fit.DEFAULT_RECIPE.read_text(encoding="utf-8"))
    r["gru"]["hit_epoch_cap_any_fold"] = True
    f = tmp_path / "r.json"
    f.write_text(json.dumps(r), encoding="utf-8")
    with pytest.raises(ValueError):
        final_fit.load_recipe(f)


def test_pool_excludes_test_and_rejects_unknown_split():
    _, _, split = _data()
    pool = final_fit.pool_mask(split)
    assert not (pool & (split == "test")).any() and pool.sum() == (split != "test").sum()
    with pytest.raises(ValueError):
        final_fit.pool_mask(np.array(["train", "dev"]))


def test_class_index_requires_all_24_in_class_order():
    y = np.array([23, 0, 5, *range(24)])
    yi = final_fit.class_index(y)
    assert [CLASSES[i] for i in yi[3:]] == list(CLASSES)  # index i is CLASSES[i]
    with pytest.raises(ValueError):
        final_fit.class_index(np.arange(23))


def test_fit_is_deterministic_and_never_sees_test_rows():
    X, y, split = _data()
    pool = final_fit.pool_mask(split)
    runs = [final_fit.fit_final(X[pool], y[pool], 3, 0, 2, 1e-5) for _ in range(2)]
    for k, v in _state(runs[0][0]).items():
        assert np.array_equal(v.numpy(), _state(runs[1][0])[k].numpy())
    Xp = X.copy()
    Xp[split == "test"] += 1000.0  # test rows perturbed: the fit must not change
    m3, sc3, _ = final_fit.fit_final(Xp[pool], y[pool], 3, 0, 2, 1e-5)
    for k, v in _state(runs[0][0]).items():
        assert np.array_equal(v.numpy(), m3.state_dict()[k].numpy())
    np.testing.assert_array_equal(sc3["mean"], runs[0][1]["mean"])
    assert not np.array_equal(runs[0][0].state_dict()["rnn.weight_ih_l0"].numpy(),
                              final_fit.fit_final(X[pool], y[pool], 3, 1, 2, 1e-5)[0].state_dict()["rnn.weight_ih_l0"].numpy())


def test_scaler_is_pool_statistics():
    X, y, split = _data()
    pool = final_fit.pool_mask(split)
    _, sc, _ = final_fit.fit_final(X[pool], y[pool], 3, 0, 1, 1e-5)
    np.testing.assert_allclose(sc["mean"], X[pool].mean(axis=(0, 1)), rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(sc["std"], X[pool].std(axis=(0, 1)), rtol=1e-4)


def _card(**over):
    recipe = {"weight_decay": 1e-5, "epochs": 94, "cv_macro_f1_selected": 0.925, "test_accuracy": 0.92,
              "test_macro_f1": 0.91}
    kw = dict(model_id="hand-v1-gru-r1", seed=0, recipe=recipe,
              scaler={"mean": np.zeros(2, np.float32), "std": np.ones(2, np.float32)}, names=["a", "b"],
              data={"npz_sha256": "x", "splits_sha256": "y", "paths_sha256": "z", "split_seed_used": 19,
                    "grouping_key": "date", "n_pool": 10, "n_dates_pool": 8, "n_test_in_fit": 0,
                    "recipe_sha256": "r", "recipe_custom": False},
              identity={"performed": False}, pt_sha256="p", train_loss=0.1, allow_dirty=False, command="c",
              recipe_source="s", git_commit="abc", dirty=False)
    kw.update(over)
    return final_fit.build_sidecar(**kw)


def test_sidecar_has_all_fields():
    card = _card()
    assert all(k in card for k in REQUIRED_KEYS)
    assert card["feature_version"] == "hand-v1" and card["classes"] == list(CLASSES)
    assert card["data"]["split_seed_used"] == 19 and card["data"]["grouping_key"] == "date"
    assert len(card["input"]["channel_names_sha256"]) == 64 and card["metrics_reference"]["test_accuracy"] == 0.92
    json.dumps(card)


def test_sidecar_validation_rejects_missing_and_test_leak():
    card = _card()
    bad = {k: v for k, v in card.items() if k != "classes"}
    with pytest.raises(ValueError, match="classes"):
        validate_sidecar(bad)
    leak = json.loads(json.dumps(card))
    leak["data"]["n_test_in_fit"] = 3
    with pytest.raises(ValueError):
        validate_sidecar(leak)
    del leak["data"]["npz_sha256"]
    with pytest.raises(ValueError, match="data.npz_sha256"):
        validate_sidecar(leak)


def test_identity_check_reports_pass_and_fail():
    X, y, split = _data()
    pool = final_fit.pool_mask(split)
    model, sc, _ = final_fit.fit_final(X[pool], y[pool], 3, 0, 2, 1e-5)
    te = split == "test"
    r = {"test_accuracy": 0.0, "test_macro_f1": 0.0}
    res = final_fit.identity_check(model, sc, X[te], y[te], r, n_classes=3)
    assert res["performed"] and res["passed"] is False
    r = {"test_accuracy": res["refit_test_accuracy"], "test_macro_f1": res["refit_test_macro_f1"]}
    assert final_fit.identity_check(model, sc, X[te], y[te], r, n_classes=3)["passed"] is True


def test_main_refuses_non_hand_v1_npz_and_repo_out(tmp_path):
    X, y, _ = _data()
    npz = tmp_path / "a.npz"
    np.savez(npz, X=X, y=y)  # no feature_version
    with pytest.raises(ValueError, match="feature_version"):
        final_fit.main(["--npz", str(npz), "--out", str(tmp_path / "o"), "--allow-dirty"])
    with pytest.raises(SystemExit):
        final_fit.main(["--npz", str(npz), "--out", str(final_fit.Path(final_fit.__file__).parent / "m")])
    assert not (tmp_path / "o").exists()


def test_recipe_cv_score_is_the_selected_entry_not_the_max(tmp_path):
    r = json.loads(final_fit.DEFAULT_RECIPE.read_text(encoding="utf-8"))
    wd = r["selected"]["weight_decay"]
    for c in r["cv"]:
        c["mean_macro_f1"] = 0.5
        if c["param"]["weight_decay"] == wd:
            c["mean_macro_f1"] = 0.4  # the selected entry is NOT the highest here
    f = tmp_path / "r.json"
    f.write_text(json.dumps(r), encoding="utf-8")
    assert final_fit.load_recipe(f)["cv_macro_f1_selected"] == 0.4
    r["cv"] = [c for c in r["cv"] if c["param"]["weight_decay"] != wd]
    f.write_text(json.dumps(r), encoding="utf-8")
    with pytest.raises(ValueError, match="selected weight_decay"):
        final_fit.load_recipe(f)


def test_training_defaults_match_the_scored_recipe_and_are_in_the_sidecar():
    td = final_fit.training_defaults()
    assert td == {"lr": 2e-3, "batch_size": 64, "hidden": 64, "dropout": 0.3}
    rec = _card()["recipe"]
    assert (rec["lr"], rec["batch_size"], rec["hidden"], rec["dropout"]) == (2e-3, 64, 64, 0.3)


def test_unknown_git_state_counts_as_dirty(monkeypatch):
    def boom(*a, **k):
        raise FileNotFoundError("git")

    monkeypatch.setattr(subprocess, "run", boom)
    assert final_fit._dirty() is True


def _write_hand_v1_dataset(root, perturb_test=False, n=240):
    """Tiny but real-shaped hand-v1 npz + paths + meta + splits.csv (every class in train+val, 8 dates)."""
    rng = np.random.RandomState(0)
    y = np.arange(n) % len(CLASSES)
    X = (rng.randn(n, N_STEPS, N_CHANNELS) * 0.3).astype(np.float32)
    X[:, :, : len(CLASSES)] += 2.0 * np.eye(len(CLASSES), dtype=np.float32)[y][:, None, :]
    split = np.array((["train"] * 6 + ["val"] * 2 + ["test"] * 2) * (n // 10))
    if perturb_test:
        X[split == "test"] += 1000.0
    root.mkdir(parents=True, exist_ok=True)
    npz = root / "vrgestures_v2.npz"
    np.savez(npz, X=X, y=y)
    rels = [f"r{i}.json" for i in range(n)]
    (root / "vrgestures_v2.paths.txt").write_text("\n".join(rels), encoding="utf-8")
    (root / "vrgestures_v2.meta.json").write_text(
        json.dumps({"feature_version": HAND_V1, "channel_names": [f"c{i}" for i in range(N_CHANNELS)]}), encoding="utf-8")
    with open(root / "splits.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["relative_path", "date", "split"])
        w.writerows([r, f"d{i % 8}", split[i]] for i, r in enumerate(rels))
    recipe = json.loads(final_fit.DEFAULT_RECIPE.read_text(encoding="utf-8"))
    recipe.update(n_pool=int((split != "test").sum()), n_dates_pool=8)
    recipe["gru"]["refit_epochs"] = 1
    (root / "recipe.json").write_text(json.dumps(recipe), encoding="utf-8")
    return npz


def _run_main(root, out, *extra):
    final_fit.main(["--npz", str(root / "vrgestures_v2.npz"), "--splits", str(root / "splits.csv"),
                    "--recipe", str(root / "recipe.json"), "--out", str(out), "--allow-dirty",
                    "--allow-custom-recipe", *extra])
    return json.loads((out / "hand-v1-gru-r1.json").read_text(encoding="utf-8"))


def test_main_end_to_end_ignores_test_rows_and_gates_the_identity_check(tmp_path):
    _write_hand_v1_dataset(tmp_path / "a")
    _write_hand_v1_dataset(tmp_path / "b", perturb_test=True)  # same pool rows, test rows changed
    card_a = _run_main(tmp_path / "a", tmp_path / "out_a")
    card_b = _run_main(tmp_path / "b", tmp_path / "out_b")
    assert _sha(tmp_path / "out_a" / "hand-v1-gru-r1.pt") == _sha(tmp_path / "out_b" / "hand-v1-gru-r1.pt")
    assert card_a["scaler"] == card_b["scaler"] and card_a["pt_sha256"] == card_b["pt_sha256"]
    assert card_a["metrics_reference"]["identity_check"]["performed"] is False  # not requested: test rows never read
    assert card_a["data"]["n_test_in_fit"] == 0 and card_a["data"]["recipe_custom"] is True
    assert card_a["data"]["recipe_sha256"] == _sha(tmp_path / "a" / "recipe.json")
    assert card_a["code"]["allow_dirty"] is True and card_a["classes"] == list(CLASSES)
    card_c = _run_main(tmp_path / "a", tmp_path / "out_c", "--identity-check")
    assert card_c["metrics_reference"]["identity_check"]["performed"] is True


def test_main_refuses_a_recipe_other_than_the_committed_one(tmp_path):
    _write_hand_v1_dataset(tmp_path / "a")
    with pytest.raises(SystemExit):
        final_fit.main(["--npz", str(tmp_path / "a" / "vrgestures_v2.npz"), "--recipe", str(tmp_path / "a" / "recipe.json"),
                        "--out", str(tmp_path / "o"), "--allow-dirty"])
    assert not (tmp_path / "o").exists()
