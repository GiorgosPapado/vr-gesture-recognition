"""ONNX export checks on a tiny synthetic model (24 classes, 4 steps, 24 channels); no real weights or data."""
import copy
import hashlib
import json
import subprocess
import sys
import warnings
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("torch")
pytest.importorskip("onnx")
pytest.importorskip("onnxruntime")

from dataset_v2 import export_onnx, final_fit  # noqa: E402
from dataset_v2.classes import CLASSES  # noqa: E402
from dataset_v2.deep_baseline import _logits, _sha, _torch  # noqa: E402
from dataset_v2.model_card import validate_exported_sidecar  # noqa: E402

T, C, K, MODEL_ID = 4, 24, len(CLASSES), "tiny-hand-v1"


def _data(n=240, seed=0):
    rng = np.random.RandomState(seed)
    y = np.arange(n) % K
    X = (rng.randn(n, T, C) * 0.3 + 3.0 * np.eye(K, C)[y][:, None, :]).astype(np.float32)
    split = np.array((["train"] * 6 + ["val"] * 2 + ["test"] * 2) * (n // 10))
    return X, y, split


def _write_artifact(out: Path):
    """A final_fit-shaped artifact (.pt + sidecar json) from a 1-epoch fit on synthetic train+val rows."""
    X, y, split = _data()
    pool = final_fit.pool_mask(split)
    model, scaler, loss = final_fit.fit_final(X[pool], y[pool], K, 0, 1, 1e-5)
    torch = _torch()
    out.mkdir(parents=True, exist_ok=True)
    pt = out / f"{MODEL_ID}.pt"
    torch.save({"state_dict": model.state_dict(), "scaler_mean": torch.from_numpy(scaler["mean"]),
                "scaler_std": torch.from_numpy(scaler["std"])}, pt)
    recipe = {"weight_decay": 1e-5, "epochs": 1, "cv_macro_f1_selected": 0.9, "test_accuracy": 0.9, "test_macro_f1": 0.9}
    data = {"npz_sha256": "n", "splits_sha256": "s", "paths_sha256": "p", "split_seed_used": 19, "grouping_key": "date",
            "n_pool": int(pool.sum()), "n_dates_pool": 8, "n_test_in_fit": 0, "recipe_sha256": "r",
            "recipe_custom": False}
    card = final_fit.build_sidecar(model_id=MODEL_ID, seed=0, recipe=recipe, scaler=scaler,
                                   names=[f"c{i}" for i in range(C)], data=data, identity={"performed": False},
                                   pt_sha256=_sha(pt), train_loss=loss, allow_dirty=False, command="c", recipe_source="s",
                                   git_commit="abc123", dirty=False)
    card["input"]["shape"] = ["B", T, C]
    (out / f"{MODEL_ID}.json").write_text(json.dumps(card), encoding="utf-8")
    return model, scaler, X[pool], y[pool]


def _export(out, X_pool, y_pool, exporter="auto"):
    return export_onnx.export_artifact(out, MODEL_ID, X_pool, y_pool, exporter, strict_hand_v1=False)


@pytest.fixture(autouse=True)
def _no_recall_floor(monkeypatch):
    # a 1-epoch model cannot reach the real per-class recall floor; recall_check itself is tested directly below
    monkeypatch.setattr(export_onnx, "RECALL_MIN", -1.0)


@pytest.fixture(scope="module")
def exported(tmp_path_factory):
    out = tmp_path_factory.mktemp("art")
    model, scaler, X_pool, y_pool = _write_artifact(out)
    mp = pytest.MonkeyPatch()
    mp.setattr(export_onnx, "RECALL_MIN", -1.0)
    try:
        card = _export(out, X_pool, y_pool)
    finally:
        mp.undo()
    return {"dir": out, "card": card, "model": model, "scaler": scaler, "X": X_pool, "y": y_pool}


def test_export_writes_valid_model_with_contract_io(exported):
    import onnx
    card, onnx_path = exported["card"], exported["dir"] / f"{MODEL_ID}.onnx"
    validate_exported_sidecar(card)
    m = onnx.load(str(onnx_path))
    onnx.checker.check_model(m)
    assert [i.name for i in m.graph.input] == ["hand_v1"] and [o.name for o in m.graph.output] == ["logits", "probabilities"]
    assert {o.domain: o.version for o in m.opset_import}[""] == 18
    dims = [d.dim_param or d.dim_value for d in m.graph.input[0].type.tensor_type.shape.dim]
    assert isinstance(dims[0], str) and dims[1:] == [T, C]
    assert card["onnx"]["exporter"] in ("dynamo", "legacy") and card["onnx"]["opset"] == 18
    assert card["onnx"]["sha256"] == hashlib.sha256(onnx_path.read_bytes()).hexdigest()
    assert card["onnx"]["size_bytes"] == onnx_path.stat().st_size
    assert [o["name"] for o in card["outputs"]] == ["logits", "probabilities"]
    assert "uncalibrated" in card["outputs"][1]["meaning"] and card["env"]["onnxruntime"]


def test_ort_matches_torch_with_standardisation_baked_in(exported):
    """Raw features in, same logits as the fit-time path (standardise then GRU), at several batch sizes."""
    X, sc, model = exported["X"], exported["scaler"], exported["model"]
    ref = _logits(model, ((X - sc["mean"]) / sc["std"]).astype(np.float32))
    sess = export_onnx.new_session(exported["dir"] / f"{MODEL_ID}.onnx")
    for bs in (1, 3, 37, len(X)):
        lg, pr = export_onnx.ort_outputs(sess, X, bs)
        assert np.abs(lg - ref).max() < export_onnx.LOGIT_TOL
        np.testing.assert_allclose(pr.sum(1), 1.0, atol=1e-5)
        assert lg.shape == (len(X), K)


def test_probabilities_are_softmax_of_logits(exported):
    sess = export_onnx.new_session(exported["dir"] / f"{MODEL_ID}.onnx")
    lg, pr = export_onnx.ort_outputs(sess, exported["X"][:50], 50)
    e = np.exp(lg - lg.max(1, keepdims=True))
    np.testing.assert_allclose(pr, e / e.sum(1, keepdims=True), atol=1e-5)


def test_sidecar_records_all_numeric_checks_within_tolerance(exported):
    by_bs = exported["card"]["onnx"]["checks"]["numerics_vs_torch"]["by_batch_size"]
    assert set(by_bs) == {"1", "3", "64", "whole_pool"}
    for r in by_bs.values():
        assert r["max_abs_logit_diff"] <= export_onnx.LOGIT_TOL and r["max_abs_prob_diff"] <= export_onnx.PROB_TOL
        assert r["argmax_disagreements_with_margin_ge_tol"] == 0 and r["n_rows"] == len(exported["X"])
    rt = exported["card"]["onnx"]["checks"]["runtime"]
    assert rt["providers"] == ["CPUExecutionProvider"] and set(rt["rejected_inputs"]) == {
        "wrong_steps", "wrong_channels", "wrong_rank", "float64"}


def test_wrong_shaped_or_typed_input_is_rejected(exported):
    sess = export_onnx.new_session(exported["dir"] / f"{MODEL_ID}.onnx")
    for x in (np.zeros((1, T - 1, C), np.float32), np.zeros((1, T, C + 1), np.float32), np.zeros((1, T, C), np.float64)):
        with pytest.raises(Exception, match="(?i)invalid|expected|mismatch"):
            sess.run(None, {"hand_v1": x})


def test_metadata_props_equal_sidecar(exported):
    import onnx
    card = exported["card"]
    meta = {p.key: p.value for p in onnx.load(str(exported["dir"] / f"{MODEL_ID}.onnx")).metadata_props}
    assert meta["model_id"] == card["model_id"] and meta["feature_version"] == card["feature_version"]
    assert json.loads(meta["classes"]) == card["classes"] == list(CLASSES)
    assert meta["channel_names_sha256"] == card["input"]["channel_names_sha256"]
    assert meta["opset"] == "18" and meta["git_commit"] == "abc123" and meta["pt_sha256"] == card["pt_sha256"]
    assert meta["exporter"] == card["onnx"]["exporter"]
    assert meta["export_commit"] == str(card["onnx"]["code"]["git_commit"])
    saved = json.loads((exported["dir"] / f"{MODEL_ID}.json").read_text(encoding="utf-8"))
    assert saved["onnx"]["sha256"] == card["onnx"]["sha256"]


def test_class_order_is_checked_against_classes_py(exported):
    onnx_path = exported["dir"] / f"{MODEL_ID}.onnx"
    assert export_onnx.check_class_order(list(CLASSES), onnx_path)["classes_equal_CLASSES"] is True
    with pytest.raises(ValueError, match="class order"):
        export_onnx.check_class_order(list(reversed(CLASSES)), onnx_path)


def test_legacy_exporter_also_passes_all_checks(tmp_path):
    _, _, X_pool, y_pool = _write_artifact(tmp_path)
    card = _export(tmp_path, X_pool, y_pool, "legacy")
    assert card["onnx"]["exporter"] == "legacy" and card["onnx"]["opset"] == 18
    assert all(r["max_abs_logit_diff"] <= export_onnx.LOGIT_TOL
               for r in card["onnx"]["checks"]["numerics_vs_torch"]["by_batch_size"].values())


def test_pool_arrays_never_contain_test_rows():
    X, y, split = _data()
    Xp, yi = export_onnx.pool_arrays(X, y, split)
    assert len(Xp) == (split != "test").sum() == len(yi)
    X2 = X.copy()
    X2[split == "test"] += 1000.0  # perturbing test rows must not change what the checks see
    np.testing.assert_array_equal(export_onnx.pool_arrays(X2, y, split)[0], Xp)
    with pytest.raises(ValueError):
        export_onnx.pool_arrays(X, y, np.array(["train"] * (len(y) - 1) + ["dev"]))


def test_export_refuses_a_sidecar_with_test_rows_or_wrong_pt(tmp_path):
    _, _, X_pool, y_pool = _write_artifact(tmp_path)
    j = tmp_path / f"{MODEL_ID}.json"
    good = json.loads(j.read_text(encoding="utf-8"))
    bad = copy.deepcopy(good)
    bad["data"]["n_test_in_fit"] = 5
    j.write_text(json.dumps(bad), encoding="utf-8")
    with pytest.raises(ValueError, match="do not match the sidecar"):
        _export(tmp_path, X_pool, y_pool)
    bad = copy.deepcopy(good)
    bad["pt_sha256"] = "0" * 64
    j.write_text(json.dumps(bad), encoding="utf-8")
    with pytest.raises(ValueError, match="pt_sha256"):
        _export(tmp_path, X_pool, y_pool)
    assert not (tmp_path / f"{MODEL_ID}.onnx").exists()  # refused before anything was exported


def test_numeric_check_fails_on_a_wrong_reference(exported):
    sess = export_onnx.new_session(exported["dir"] / f"{MODEL_ID}.onnx")
    X = exported["X"][:20]
    lg, pr = export_onnx.ort_outputs(sess, X, 20)
    export_onnx.numeric_checks(sess, lg, pr, X, batch_sizes=(1,))
    with pytest.raises(ValueError, match="numeric check failed"):
        export_onnx.numeric_checks(sess, lg + 1e-2, pr, X, batch_sizes=(1,))


def test_recall_check_flags_a_class_permutation(monkeypatch):
    monkeypatch.setattr(export_onnx, "RECALL_MIN", 0.8)  # the real floor
    y = np.arange(48) % K
    assert export_onnx.recall_check(y, y, list(CLASSES))["min_recall"] == 1.0
    swapped = y.copy()
    swapped[y == 0], swapped[y == 1] = 1, 0  # two output slots exchanged: class-order skew
    with pytest.raises(ValueError, match="class order skew"):
        export_onnx.recall_check(swapped, y, list(CLASSES))


def test_exported_sidecar_validation_rejects_missing_keys(exported):
    card = exported["card"]
    for drop in ("outputs", "onnx"):
        bad = {k: v for k, v in card.items() if k != drop}
        with pytest.raises(ValueError, match=drop):
            validate_exported_sidecar(bad)
    bad = copy.deepcopy(card)
    del bad["onnx"]["sha256"], bad["env"]["onnxruntime"]
    with pytest.raises(ValueError, match="onnx.sha256"):
        validate_exported_sidecar(bad)


def test_import_loads_no_heavy_runtime():
    code = ("import sys; import dataset_v2.export_onnx; "
            "print([m for m in ('torch', 'onnx', 'onnxruntime') if m in sys.modules])")
    root = Path(__file__).resolve().parents[2]
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, cwd=root, check=True).stdout
    assert out.strip() == "[]"


def test_sidecar_records_export_code_and_environment(exported):
    code = exported["card"]["onnx"]["code"]
    assert set(code) == {"git_commit", "dirty", "allow_dirty", "command"}
    assert {"protobuf", "onnx_ir", "ml_dtypes", "onnx", "onnxruntime", "onnxscript"} <= set(exported["card"]["env"])


def test_scrub_text_removes_paths_and_user_name(monkeypatch):
    monkeypatch.setattr(export_onnx.getpass, "getuser", lambda: "jdoe")
    raw = (r"failed to open C:\Users\jdoe\AppData\Local\x\model.onnx and /home/jdoe/work/a.py; "
           r"see https://pytorch.org/docs/stable/onnx.html (user JDoe)")
    out = export_onnx.scrub_text(raw)
    assert "jdoe" not in out.lower() and "C:" not in out and "/home/" not in out and "AppData" not in out
    assert "<abs>/model.onnx" in out and "https://pytorch.org/docs/stable/onnx.html" in out


def test_export_failure_reason_and_warnings_are_scrubbed(monkeypatch, tmp_path):
    monkeypatch.setattr(export_onnx.getpass, "getuser", lambda: "jdoe")

    def boom(*a, **k):
        warnings.warn(r"cannot write C:\Users\jdoe\out\m.onnx", UserWarning)
        raise RuntimeError(r"bad file C:\Users\jdoe\out\m.onnx")

    monkeypatch.setattr(export_onnx, "_export_dynamo", boom)
    wrapper = export_onnx.build_wrapper(export_onnx.build_model("gru", C, K).eval(), _torch().zeros(C), _torch().ones(C))
    info = export_onnx.export_model(wrapper, tmp_path / "m.onnx", T, C, "auto")
    assert info["exporter"] == "legacy"
    blob = json.dumps(info)
    assert "jdoe" not in blob and "C:" not in blob and "<abs>/m.onnx" in info["fallback_reason"]


def test_main_refuses_a_model_dir_inside_the_repository():
    repo_dir = Path(export_onnx.__file__).parent / "models"
    with pytest.raises(SystemExit):
        export_onnx.main(["--model-dir", str(repo_dir), "--npz", "x.npz"])
