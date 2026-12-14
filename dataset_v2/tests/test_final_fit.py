import json

import numpy as np
import pytest

pytest.importorskip("torch")

from dataset_v2 import final_fit  # noqa: E402
from dataset_v2.classes import CLASSES  # noqa: E402
from dataset_v2.model_card import REQUIRED_KEYS, validate_sidecar  # noqa: E402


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
                    "grouping_key": "date", "n_pool": 10, "n_dates_pool": 8, "n_test_in_fit": 0},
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
