"""Layout-aware baselines / grouped_cv / deep_baseline on a synthetic hand-v1 npz (P4 prep, no real data)."""
import csv
import json
import warnings

import numpy as np
import pytest

from dataset_v2 import baselines, grouped_cv, loader
from dataset_v2.hand_contract import HAND_V1, LEGACY_FEATURES, LEGACY_V0
from dataset_v2.npz_layout import channel_mask, load_layout, select_channels

N = 60
NAMES_V1 = loader.feature_names(loader.DEFAULT_FEATURES)
NAMES_V0 = loader.feature_names(LEGACY_FEATURES)


def make_data(version=HAND_V1, T=6, seed=0):
    rng = np.random.RandomState(seed)
    C = 198 if version == HAND_V1 else 150
    y = np.arange(N) % 4
    X = rng.randn(N, T, C).astype(np.float32) + y[:, None, None] * 0.5
    h = C // 2
    X[y < 2, :, h:] = 0.0  # right hand absent for classes 0, 1
    X[y >= 2, :, :h] = 0.0  # left hand absent for classes 2, 3
    return X, y


def write_npz(tmp_path, version=HAND_V1, stem="d", unversioned=False):
    X, y = make_data(version)
    feats = loader.DEFAULT_FEATURES if version == HAND_V1 else LEGACY_FEATURES
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        out = loader.save_npz(tmp_path / f"{stem}.npz", X, y, np.zeros(N, int), ["s"], ["c0", "c1", "c2", "c3"], feats, 6,
                              False, True, [f"r{i}.json" for i in range(N)], feature_version=version)
    if unversioned:
        np.savez_compressed(out, X=X, y=y, session=np.zeros(N, int))
        meta = json.loads(out.with_name(f"{stem}.meta.json").read_text())
        meta.pop("feature_version")
        out.with_name(f"{stem}.meta.json").write_text(json.dumps(meta))
    split = ["train"] * 36 + ["val"] * 12 + ["test"] * 12
    rows = [{"relative_path": f"r{i}.json", "split": split[i], "session_id": f"s{i % 6}", "date": f"d{i % 6}"}
            for i in range(N)]
    sp = tmp_path / "splits.csv"
    with open(sp, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    return out, sp


def test_load_layout_version_gate(tmp_path):
    ok, _ = write_npz(tmp_path)
    lay = load_layout(ok)
    assert lay["feature_version"] == HAND_V1 and lay["channel_names"] == NAMES_V1
    old, _ = write_npz(tmp_path, LEGACY_V0, stem="old")
    with pytest.raises(ValueError, match="legacy"):
        load_layout(old)
    assert load_layout(old, allow_legacy=True)["feature_version"] == LEGACY_V0
    nov, _ = write_npz(tmp_path, stem="nov", unversioned=True)
    with pytest.raises(ValueError, match="no feature_version"):
        load_layout(nov)
    assert load_layout(nov, allow_legacy=True)["feature_version"] == "unversioned"


def test_channel_masks_follow_names():
    assert channel_mask(NAMES_V1, "root").sum() == 6 and channel_mask(NAMES_V1, "rotations").sum() == 192
    assert channel_mask(NAMES_V1, "local_pos").sum() == 0
    assert channel_mask(NAMES_V0, "local_pos").sum() == 144 and channel_mask(NAMES_V0, "root").sum() == 6
    assert channel_mask(NAMES_V0, "rotations").sum() == 0
    X, _ = make_data()
    sub, names = select_channels(X, {"channel_names": NAMES_V1}, "root")
    assert sub.shape == (N, 6, 6) and all("_root_" in n for n in names)
    assert np.array_equal(sub[:, :, :3], X[:, :, 96:99])
    with pytest.raises(ValueError):
        select_channels(X, {"channel_names": NAMES_V0}, "root")  # 150 names, 198 channels
    with pytest.raises(ValueError):
        select_channels(X[:, :, :150], {"channel_names": NAMES_V0}, "rotations")  # nothing to select


def test_hand_presence_from_names_not_halves():
    X, y = make_data()
    lp, rp = baselines.hand_presence(X, NAMES_V1)
    assert np.array_equal(lp, y < 2) and np.array_equal(rp, y >= 2)
    # channels in a different order: the names, not the halves, decide
    perm = np.r_[99:198, 0:99]
    lp2, rp2 = baselines.hand_presence(X[:, :, perm], [NAMES_V1[i] for i in perm])
    assert np.array_equal(lp2, lp) and np.array_equal(rp2, rp)
    lp3, rp3 = baselines.hand_presence(X)  # no names: equal halves
    assert np.array_equal(lp3, lp)


def run_main(mod, argv):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        mod.main(argv)


def test_baselines_cli_hand_v1_records_version_and_ablations(tmp_path):
    npz, sp = write_npz(tmp_path)
    out = tmp_path / "b.json"
    run_main(baselines, ["--npz", str(npz), "--splits", str(sp), "--out", str(out), "--ablations", "root", "rotations"])
    r = json.loads(out.read_text())
    assert r["feature_version"] == HAND_V1 and r["n_channels"] == 198 and r["test_scored"] is False
    assert r["ablation_root_only"]["n_channels"] == 6 and r["ablation_rotations_only"]["n_channels"] == 192
    assert "ablation_local_pos_only" not in r and "val" in r["hand_presence_baseline"]
    assert "val" in r["ablation_root_only"]["models"]["logreg"]


def test_ablations_are_never_test_scored(tmp_path):
    npz, sp = write_npz(tmp_path)
    with pytest.raises(SystemExit):
        run_main(baselines, ["--npz", str(npz), "--splits", str(sp), "--out", str(tmp_path / "o.json"),
                             "--ablations", "root", "--score-test"])
    assert not (tmp_path / "o.json").exists()
    X, y = make_data()
    split = np.asarray(["train"] * 36 + ["val"] * 12 + ["test"] * 12)
    with pytest.raises(ValueError, match="validation-only"):
        baselines.run_baselines(X, y, split, feat_len=3, models=("logreg",), channel_names=NAMES_V1,
                                ablations=("root",), score_test=True)
    # legacy local-position ablation: the main models are test-scored, the ablation is not
    old, _ = write_npz(tmp_path, LEGACY_V0, stem="old")
    Xo, yo = make_data(LEGACY_V0)
    r = baselines.run_baselines(Xo, yo, split, feat_len=3, models=("logreg",), score_test=True)
    assert "test" in r["models"]["logreg"] and "ablation_local_pos_only" in r
    assert "test" not in r["ablation_local_pos_only"]["models"]["logreg"]


def test_load_layout_validates_hand_v1_meta(tmp_path):
    npz, _ = write_npz(tmp_path)
    meta_path = tmp_path / "d.meta.json"
    meta = json.loads(meta_path.read_text())
    meta["channel_names"] = meta["channel_names"][:150]
    meta_path.write_text(json.dumps(meta))
    with pytest.raises(ValueError, match="channel_names"):
        load_layout(npz)
    meta["channel_names"] = NAMES_V1
    meta["feature_version"] = LEGACY_V0  # disagrees with the array in the npz
    meta_path.write_text(json.dumps(meta))
    with pytest.raises(ValueError, match="meta.json"):
        load_layout(npz)
    with pytest.raises(ValueError, match="198 channels"):
        loader.save_npz(tmp_path / "bad.npz", np.zeros((2, 6, 150), np.float32), np.zeros(2, int), np.zeros(2, int), ["s"], ["c"],
                        loader.DEFAULT_FEATURES, 6, False, True)


def test_baselines_cli_refuses_legacy_without_flag(tmp_path):
    old, sp = write_npz(tmp_path, LEGACY_V0)
    with pytest.raises(ValueError, match="legacy"):
        run_main(baselines, ["--npz", str(old), "--splits", str(sp), "--out", str(tmp_path / "o.json")])
    run_main(baselines, ["--npz", str(old), "--splits", str(sp), "--out", str(tmp_path / "o.json"), "--allow-legacy"])
    r = json.loads((tmp_path / "o.json").read_text())
    assert r["feature_version"] == LEGACY_V0 and "ablation_local_pos_only" in r  # legacy ablation unchanged


def test_grouped_cv_cli_channels_and_version(tmp_path):
    npz, sp = write_npz(tmp_path)
    out = tmp_path / "cv.json"
    run_main(grouped_cv, ["--npz", str(npz), "--splits", str(sp), "--model", "logreg", "--folds", "2", "--out", str(out),
                          "--channels", "root"])
    r = json.loads(out.read_text())
    assert r["feature_version"] == HAND_V1 and r["channels"] == {"subset": "root", "n_channels": 6}
    assert r["test_scored"] is False
    with pytest.raises(SystemExit):  # ablations are val-only
        run_main(grouped_cv, ["--npz", str(npz), "--splits", str(sp), "--model", "logreg", "--out", str(out),
                              "--channels", "root", "--score-test"])
    old, sp2 = write_npz(tmp_path, LEGACY_V0, stem="old")
    with pytest.raises(ValueError, match="legacy"):
        run_main(grouped_cv, ["--npz", str(old), "--splits", str(sp2), "--model", "logreg", "--out", str(out)])


def test_deep_baseline_cli_version_and_channels(tmp_path):
    pytest.importorskip("torch")
    from dataset_v2 import deep_baseline

    npz, sp = write_npz(tmp_path)
    base = tmp_path / "b.json"
    run_main(baselines, ["--npz", str(npz), "--splits", str(sp), "--out", str(base)])
    out = tmp_path / "deep.json"
    argv = ["--npz", str(npz), "--splits", str(sp), "--baselines-json", str(base), "--out", str(out),
            "--models", "gru", "--seeds", "0", "--epochs", "1"]
    run_main(deep_baseline, argv + ["--channels", "rotations"])
    r = json.loads(out.read_text())
    assert r["feature_version"] == HAND_V1 and r["channels"] == {"subset": "rotations", "n_channels": 192}
    assert r["input_shape"] == [6, 192] and r["test_scored"] is False
    b = json.loads(base.read_text())
    b["feature_version"] = LEGACY_V0  # a baselines json from another layout is refused
    base.write_text(json.dumps(b))
    with pytest.raises(RuntimeError, match="feature_version"):
        run_main(deep_baseline, argv)
