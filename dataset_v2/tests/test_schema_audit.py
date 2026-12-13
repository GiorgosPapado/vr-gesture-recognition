"""Schema audit (P1) on synthetic recordings: gate outcomes, presence, dropouts, bones, axes, no paths."""
import json

import numpy as np
import pytest
from conftest import write_recording

from dataset_v2.schema_audit import _to_local, audit_recording, controller_gate, run_audit, summarize


def _xyz(v):
    return dict(zip("xyz", map(float, v)))


def _doc(T=6, left=True, right=False, extra=None):
    """Hand-built v2-shaped dict: hands at a fixed offset in front of an identity-rotated HMD."""
    def hand():
        return [{"pos": [_xyz((0.01 * j, 0, 0)) for j in range(24)],
                 "rotation": [dict(zip("xyzw", (0, 0, 0, 1))) for _ in range(24)]} for _ in range(T)]

    def pose(p):
        return {"pos": [_xyz(p)] * T, "rotation": [dict(zip("xyzw", (0, 0, 0, 1)))] * T}

    fd = {"left_hand": hand() if left else [], "right_hand": hand() if right else [], "hmd": pose((0, 1.6, 0)),
          "left_hand_global": pose((-0.2, 1.3, 0.4)) if left else {"pos": [], "rotation": []},
          "right_hand_global": pose((0.2, 1.3, 0.4)) if right else {"pos": [], "rotation": []},
          "timestamps": [0.03 * i for i in range(T)]}
    if extra:
        fd.update(extra)
    return {"class_name": "LeftClick", "class_ID": 3, "frameData": fd}


def test_basic_facts():
    f = audit_recording(_doc(T=6))
    assert f["present"] == (True, False)
    assert f["lengths"]["left_hand"]["rel"] == "==T" and f["lengths"]["right_hand"]["rel"] == "0"
    assert f["joints"] == {(24, 24): 6}
    assert f["controller"] == {}
    assert "frameData.left_hand[].pos[].x" in f["paths"]
    assert f["timing"]["nonmonotonic"] is False
    # constant-length joints (all frames identical) -> zero coefficient of variation; repeated frames counted
    assert np.allclose(f["bones"]["left"]["cv"][1:], 0)
    assert f["dropouts"]["left_pos"]["repeated"] == 5
    # hand is 0.4 in front (+z) and 0.3 below the HMD, 0.2 to the left (-x); identity rotation
    assert np.allclose(f["axes"]["left_off_local"], [-0.2, -0.3, 0.4])


def test_to_local_rotation():
    q = np.array([[0, np.sqrt(0.5), 0, np.sqrt(0.5)]])  # +90 deg about y
    assert np.allclose(_to_local(q, np.array([[0.0, 0.0, 1.0]])), [[-1.0, 0.0, 0.0]])


def test_dropout_and_timing_signatures():
    d = _doc(T=4)
    d["frameData"]["left_hand"][1]["pos"][3]["x"] = float("nan")
    d["frameData"]["left_hand_global"]["pos"][2] = _xyz((0, 0, 0))
    d["frameData"]["timestamps"] = [0.0, 0.1, 0.05, 0.05]
    f = audit_recording(d)
    assert f["dropouts"]["left_pos"]["nonfinite"] == 1
    assert f["dropouts"]["left_gpos"]["all_zero"] == 1
    assert f["timing"]["nonmonotonic"] is True and f["timing"]["zero_dt"] == 1
    assert "left" not in f["bones"]  # NaN positions are not used for bone statistics


def test_gate_no_controller_and_controller_data():
    plain = [("LeftClick", audit_recording(_doc())) for _ in range(3)]
    s = summarize(plain, 3)
    assert s["gate"] == "NO-CONTROLLER-DATA" and s["unexpected_key_paths"] == []
    assert s["per_class"]["LeftClick"]["presence"] == {"left_only": 3}

    ctrl = {"right_controller": {"pos": [{"x": 0, "y": 0, "z": 0}], "rotation": []}}
    with_ctrl = [("LeftClick", audit_recording(_doc(extra=ctrl))) for _ in range(3)]
    s = summarize(with_ctrl, 3)
    assert s["gate"] == "CONTROLLER-DATA"
    assert "frameData.right_controller" in s["unexpected_key_paths"]


def test_gate_inconclusive_when_rare_or_empty():
    ctrl = {"controller_aim": [1]}
    mixed = [("LeftClick", audit_recording(_doc(extra=ctrl if i == 0 else None))) for i in range(4)]
    assert summarize(mixed, 4)["gate"] == "INCONCLUSIVE"
    empty = [("LeftClick", audit_recording(_doc(extra={"grip": []})))]
    assert summarize(empty, 1)["gate"] == "INCONCLUSIVE"
    assert controller_gate({}) == "NO-CONTROLLER-DATA"


def test_run_audit_counts_errors_and_leaks_no_paths(tmp_path):
    rng = np.random.RandomState(0)
    rows = []
    for i, cls in enumerate(["LeftClick", "RightClick", "Zoom"]):
        name = f"s{i}/{cls} {i}.json"
        write_recording(tmp_path / name, cls, 8, rng)
        rows.append({"relative_path": name, "class_name_canonical": cls})
    (tmp_path / "bad.json").write_text("{not json", encoding="utf-8")
    rows.append({"relative_path": "bad.json", "class_name_canonical": "LeftClick"})
    rows.append({"relative_path": "missing.json", "class_name_canonical": "LeftClick"})
    s = run_audit(rows, str(tmp_path), workers=1)
    assert s["n_audited"] == 3 and sum(s["read_errors"].values()) == 2
    assert s["gate"] == "NO-CONTROLLER-DATA"
    assert s["joint_count_signature_frames"] == {"pos24_rot24": 8 * 4}  # left, right, and Zoom both hands
    assert s["per_class"]["Zoom"]["presence"] == {"both": 1}
    assert s["per_class"]["RightClick"]["presence"] == {"right_only": 1}
    assert str(tmp_path) not in json.dumps(s)
    assert pytest.approx(s["timing"]["rate_hz_percentiles"]["p50"], rel=1e-6) == 1 / 0.03
