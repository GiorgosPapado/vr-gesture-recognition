"""Pins the paper-comparison experiment module (dataset_v2/paper_comparison.py): subset selection, frame-0
subtraction, interpolation to 180, constant-channel report, split reproducibility. Pure (synthetic data, numpy +
scikit-learn). Run: pytest dataset_v2/tests/test_paper_comparison.py."""
import numpy as np

from dataset_v2.classes import CLASS_ID
from dataset_v2.paper_comparison import (
    N_PAPER_CHANNELS,
    PAPER_CLASS_IDS,
    PAPER_CLASS_NAMES,
    PAPER_LENGTH,
    channel_report,
    frame0_subtract,
    paper_channel_names,
    paper_features,
    paper_series,
    random_split,
    select_subset,
    summarise,
)


def _rec(T=10, seed=0, right=True):
    rng = np.random.RandomState(seed)
    table = rng.rand(24, 3)  # constant bind-pose table, like the real data
    return {"right_pos": np.repeat(table[None], T, axis=0) if right else None,
            "right_gpos": rng.rand(T, 3) + 5.0 if right else None}


def test_subset_is_the_five_right_hand_classes():
    assert PAPER_CLASS_NAMES == ("RightInfinity", "RightScroll", "RightBack", "RightGrab", "RightPoint")
    assert PAPER_CLASS_IDS == tuple(CLASS_ID[n] for n in PAPER_CLASS_NAMES)
    y = np.arange(24)
    assert set(y[select_subset(y)]) == set(PAPER_CLASS_IDS)


def test_select_subset_never_returns_test_rows():
    y = np.asarray([PAPER_CLASS_IDS[0]] * 4 + [0])
    split = np.asarray(["train", "val", "test", "test", "train"])
    assert select_subset(y, split).tolist() == [0, 1]


def test_frame0_subtraction_zeroes_the_first_frame():
    a = np.random.RandomState(1).rand(7, 5) + 3
    out = frame0_subtract(a)
    assert np.all(out[0] == 0)
    assert np.allclose(out[3], a[3] - a[0])


def test_paper_series_layout_and_constant_joints():
    s = paper_series(_rec())
    assert s.shape == (10, N_PAPER_CHANNELS) == (10, len(paper_channel_names()))
    assert np.all(s[0] == 0)
    assert np.all(s[:, 3:] == 0)  # constant bind pose -> every joint channel is zero after frame 0 subtraction
    assert np.abs(s[:, :3]).max() > 0  # the root moves


def test_paper_features_interpolates_to_180_and_keeps_endpoints():
    rec = _rec(T=37)
    f = paper_features(rec)
    s = paper_series(rec)
    assert f.shape == (PAPER_LENGTH, N_PAPER_CHANNELS) == (180, 75)
    assert f.dtype == np.float32
    assert np.allclose(f[0], s[0], atol=1e-6) and np.allclose(f[-1], s[-1], atol=1e-6)


def test_paper_series_rejects_absent_hand():
    try:
        paper_series(_rec(right=False))
    except ValueError as e:
        assert "right" in str(e)
    else:
        raise AssertionError("expected ValueError")


def test_channel_report_counts_constant_channels():
    X = np.stack([paper_features(_rec(seed=s)) for s in range(3)])
    rep = channel_report(X, paper_channel_names())
    assert rep["n_zero_or_constant"] == 72
    assert rep["root_channels"]["n_zero_or_constant"] == 0
    assert rep["joint_channels"] == {"n": 72, "n_zero_or_constant": 72}


def test_random_split_is_reproducible_stratified_and_disjoint():
    y = np.repeat(np.arange(5), 40)
    a, b = random_split(y, 3), random_split(y, 3)
    assert np.array_equal(a[0], b[0]) and np.array_equal(a[1], b[1])
    assert not np.array_equal(a[1], random_split(y, 4)[1])
    assert len(set(a[0]) & set(a[1])) == 0 and len(a[0]) + len(a[1]) == len(y)
    assert len(a[1]) == 60
    assert np.all(np.bincount(y[a[1]]) == 12)


def test_summarise_mean_std():
    s = summarise([{"accuracy": 0.5, "macro_f1": 0.4}, {"accuracy": 0.7, "macro_f1": 0.6}])
    assert abs(s["accuracy_mean"] - 0.6) < 1e-12 and abs(s["accuracy_std"] - 0.1) < 1e-12
    assert s["n_runs"] == 2
