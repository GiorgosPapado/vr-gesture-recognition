"""hand-v1 end-to-end model parity: recording JSON -> JS extractor -> ONNX (onnxruntime) against
recording JSON -> Python loader -> PyTorch wrapper.

Per recording: the JS features (hand_v1_runner.mjs, i.e. webxr/hand_features.js) go through the exported ONNX in a CPU
onnxruntime session; the Python loader features go through the torch wrapper rebuilt from the .pt. Pinned: identical
argmax (unless the torch top-2 logit margin is below MARGIN_TOL), |prob difference| <= PROB_TOL, and a recording rejected
by one side is rejected by the other. onnxruntime runs in Python; no onnxruntime-node (no npm dependency added).

- Synthetic fixture cases (parity/fixtures/hand_v1.json) run against a tiny random-weight model that the test exports
  itself, so no real artifact is needed. With --onnx-model <file.onnx> (its .pt and sidecar .json next to it, same stem)
  the same cases also run against that model.
- Real recordings: --recordings-root <dir> and --onnx-model <file.onnx>, sample size --parity-n. Only recordings whose
  split in dataset_v2/splits.csv is NOT "test" are eligible (train and val dates); test-date recordings are never
  read, and recordings absent from splits.csv are skipped. Files are only read; messages carry no file names.
Skips without node, onnx/onnxruntime/torch, or the needed option; --require-js turns a missing node into a failure.
Run: python -m pytest parity -q -s --recordings-root <dir> --onnx-model <file.onnx> --parity-n 200
"""
import csv
import hashlib
import json
import random
import sys
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from dataset_v2 import loader  # noqa: E402
from dataset_v2.classes import CLASSES  # noqa: E402
from dataset_v2.hand_contract import HAND_V1, HAND_V1_FEATURES, N_CHANNELS, N_STEPS  # noqa: E402

import test_hand_v1_parity as hp  # noqa: E402

pytest.importorskip("torch")
pytest.importorskip("onnx")
pytest.importorskip("onnxruntime")

from dataset_v2 import export_onnx  # noqa: E402

SPLITS = HERE.parent / "dataset_v2" / "splits.csv"
PROB_TOL = 1e-4  # max abs probability difference, JS-features-through-ORT vs Python-features-through-torch
MARGIN_TOL = 1e-4  # an argmax difference is tolerated only when the torch top-2 logit margin is below this


@pytest.fixture(scope="module")
def node(request):
    found = hp._find_node()
    if found is None:
        (pytest.fail if request.config.getoption("--require-js") else pytest.skip)("node not found (set VRG_NODE)")
    return found


@pytest.fixture(scope="module")
def synthetic_model(tmp_path_factory):
    """(torch wrapper, ORT session) of a tiny random-weight hand-v1 GRU exported in this test; weights scaled up so the
    top-2 margins are not all below the tolerance."""
    torch = export_onnx._torch()
    torch.manual_seed(0)
    model = export_onnx.build_model("gru", N_CHANNELS, len(CLASSES)).eval()
    with torch.no_grad():
        model.head[1].weight.mul_(15.0)
    wrapper = export_onnx.build_wrapper(model, torch.zeros(N_CHANNELS), torch.full((N_CHANNELS,), 0.5))
    path = tmp_path_factory.mktemp("e2e_model") / "synthetic.onnx"
    export_onnx.export_model(wrapper, path, N_STEPS, N_CHANNELS, "auto")
    return wrapper, export_onnx.new_session(path)


def _real_model(request):
    opt = request.config.getoption("--onnx-model")
    if not opt:
        return None
    onnx_path = Path(opt)
    card = json.loads(onnx_path.with_suffix(".json").read_text(encoding="utf-8"))
    assert hashlib.sha256(onnx_path.read_bytes()).hexdigest() == card["onnx"]["sha256"], "onnx file != sidecar sha256"
    # the model's channel order is the loader's (hand-v1), which hand_features.js reproduces (pinned by the feature parity)
    assert card["input"]["channel_names"] == loader.feature_names(HAND_V1_FEATURES), "sidecar channel order != hand-v1"
    assert card["feature_version"] == HAND_V1 and len(card["input"]["channel_names"]) == N_CHANNELS
    wrapper = export_onnx.load_wrapper(onnx_path.with_suffix(".pt"), card)
    return wrapper, export_onnx.new_session(onnx_path)


@pytest.fixture(scope="module")
def real_model(request):
    model = _real_model(request)
    if model is None:
        pytest.skip("pass --onnx-model <file.onnx> (with .pt and .json next to it) for the real-model checks")
    return model


def _predict(model, js_x, py_x):
    """(ORT probs on JS features, torch logits and probs on Python features) for stacked [n, 64, 198] float32."""
    wrapper, sess = model
    _, ort_probs = export_onnx.ort_outputs(sess, js_x, 8)
    t_logits, t_probs = export_onnx.torch_outputs(wrapper, py_x)
    return ort_probs, t_logits, t_probs


def _compare(model, js_x, py_x, label):
    """Assert argmax agreement (outside the margin rule) and probability closeness. -> (max prob diff, n tied, n)."""
    ort_probs, t_logits, t_probs = _predict(model, np.stack(js_x), np.stack(py_x))
    top2 = np.sort(t_logits, axis=1)[:, -2:]
    tied = (top2[:, 1] - top2[:, 0]) < MARGIN_TOL
    wrong = (ort_probs.argmax(1) != t_probs.argmax(1)) & ~tied
    assert not wrong.any(), f"{label}: {int(wrong.sum())} of {len(wrong)} argmax disagreements (margin >= {MARGIN_TOL})"
    diff = float(np.abs(ort_probs - t_probs).max())
    assert diff <= PROB_TOL, f"{label}: max probability difference {diff:.3g} > {PROB_TOL}"
    return diff, int(tied.sum()), len(wrong)


def _features_or_none(got):
    return None if "rejected" in got else np.asarray(got["features"], dtype=np.float32).reshape(N_STEPS, N_CHANNELS)


def _fixture_pairs(cases, js_by_name):
    """JS and Python features of every fixture case; rejection must match on both sides."""
    js_x, py_x = [], []
    for case in cases:
        got = js_by_name[case["name"]]
        try:
            _, py = hp._py_features(hp._py_rec(case))
        except loader.HandV1Rejected:
            assert "rejected" in got, f"{case['name']}: Python rejects, JS accepts"
            continue
        assert "rejected" not in got, f"{case['name']}: Python accepts, JS rejects"
        js_x.append(_features_or_none(got))
        py_x.append(py)
    return js_x, py_x


def _fixture_check(model, node):
    cases = json.loads(hp.FIXTURE.read_text(encoding="utf-8"))["cases"]
    js_by_name = {r["name"]: r for r in hp._run_js(node, "fixture", hp.FIXTURE)}
    js_x, py_x = _fixture_pairs(cases, js_by_name)
    assert len(js_x) >= 10, "too few accepted fixture cases"
    return _compare(model, js_x, py_x, "fixture cases"), len(js_x), len(cases) - len(js_x)


def test_fixture_cases_synthetic_model(node, synthetic_model):
    (diff, tied, _), n_ok, n_rej = _fixture_check(synthetic_model, node)
    assert n_rej >= 1 and tied < n_ok, "the fixture must contain rejected cases and the model must not be all ties"
    print(f"\nfixture e2e (synthetic model): {n_ok} accepted, {n_rej} rejected by both, max prob diff {diff:.3e}")


def test_fixture_cases_real_model(node, real_model):
    (diff, tied, _), n_ok, n_rej = _fixture_check(real_model, node)
    print(f"\nfixture e2e (real model): {n_ok} accepted, {n_rej} rejected by both, max prob diff {diff:.3e}, "
          f"{tied} margin ties")


def test_comparison_detects_a_disagreeing_model(node, synthetic_model):
    """Guard: the comparison fails when the JS features are replaced by different ones (it is not vacuous)."""
    cases = json.loads(hp.FIXTURE.read_text(encoding="utf-8"))["cases"]
    js_by_name = {r["name"]: r for r in hp._run_js(node, "fixture", hp.FIXTURE)}
    js_x, py_x = _fixture_pairs(cases, js_by_name)
    shifted = [x + np.float32(0.5) for x in js_x]
    with pytest.raises(AssertionError, match="argmax disagreements|probability difference"):
        _compare(synthetic_model, shifted, py_x, "shifted")


def _eligible_recordings(root, n):
    """Seeded sample of recordings whose split in splits.csv is train or val; test-split files are never selected."""
    with open(SPLITS, newline="", encoding="utf-8") as f:
        split = {r["relative_path"]: r["split"] for r in csv.DictReader(f)}
    root = Path(root)
    files = []
    for p in sorted(root.rglob("*.json")):
        if split.get(p.relative_to(root).as_posix(), "test") in ("train", "val"):
            files.append(p)
    random.Random(0).shuffle(files)
    return files[:n]


def test_real_recordings_train_val_only(request, node, real_model, tmp_path):
    """Real recordings from TRAIN and VAL dates only (never test dates), JS -> ONNX vs loader -> torch."""
    root = request.config.getoption("--recordings-root")
    if not root:
        pytest.skip("pass --recordings-root <dir> (and --onnx-model) to run the real-recording e2e check")
    n = request.config.getoption("--parity-n")
    files = _eligible_recordings(root, n)
    if not files:
        pytest.fail("no train/val recordings found under --recordings-root")
    js_x, py_x, n_rej = [], [], 0
    for start in range(0, len(files), hp.CHUNK):
        chunk = files[start:start + hp.CHUNK]
        listing = tmp_path / f"list_{start}.txt"
        listing.write_text("\n".join(str(p) for p in chunk), encoding="utf-8")
        for k, got in enumerate(hp._run_js(node, "recordings", listing)):
            label = f"recording #{start + k} of the sample"  # no file names in messages
            try:
                _, py = hp._py_features(loader.read_recording(chunk[k]))
            except loader.HandV1Rejected:
                n_rej += 1
                assert "rejected" in got, f"{label}: Python rejects, JS accepts"
                continue
            assert "rejected" not in got, f"{label}: Python accepts, JS rejects ({got.get('rejected')})"
            js_x.append(_features_or_none(got))
            py_x.append(py)
    assert js_x, "every sampled recording was rejected"
    diff, tied, total = _compare(real_model, js_x, py_x, "real recordings")
    print(f"\nreal-recording e2e (train/val only): {len(files)} sampled, {n_rej} rejected by both, {total} compared, "
          f"argmax agreement {total}/{total} ({tied} margin ties), max prob diff {diff:.3e}")
