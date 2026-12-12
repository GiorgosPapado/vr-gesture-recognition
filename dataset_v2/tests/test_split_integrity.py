"""Pins date-grouped splitting, exact-duplicate handling and class_id mismatch exclusion.

Pure: synthetic manifest rows and tmp_path recordings only, no real data. Run: pytest dataset_v2/tests/test_split_integrity.py
"""
import csv
import json
import shutil

import numpy as np
import pytest
from conftest import file_class_id, write_recording

from dataset_v2 import build_manifest, loader, splits
from dataset_v2.classes import CLASS_ID, CLASSES


def _rows(n_dates=10, per_date=4, root=0, dup_pairs=()):
    """Manifest-like rows: n_dates dates x 2 sessions each; every date holds all of 4 classes (so no class is missing)."""
    rows = []
    for d in range(n_dates):
        for s in range(2):
            sess = f"h{d}{s}abc October 1{s} 1{s}"
            for c in CLASSES[:4]:
                for k in range(per_date // 4 or 1):
                    rows.append({"relative_path": f"{sess}/{c} {CLASS_ID[c]} x{d}{s}{k} {d + 1:02d} October 1{s} 1{s} {k}.json",
                                 "session_id": sess, "class_name_canonical": c, "class_id": CLASS_ID[c],
                                 "included": "True", "class_in_vocabulary": "True", "sha256": f"u{d}{s}{c}{k}"})
    for i in range(root):
        rows.append({"relative_path": f"Loose{i}.json", "session_id": "(root)", "class_name_canonical": CLASSES[0],
                     "class_id": 0, "included": "True", "class_in_vocabulary": "True", "sha256": f"r{i}"})
    for a, b in dup_pairs:  # make rows a and b byte-identical
        rows[b]["sha256"] = rows[a]["sha256"]
    return rows


@pytest.mark.parametrize("name,expected", [
    ("LeftBack 10 0f4de 07 October 16 57 10.json", "October 07"),
    ("g/h October 16 42/Zoom 23 ab 28 September 09 55 3.json", "September 28"),
    ("RightPush 18 ab 5 october 1 2 0.json", "October 05"),
])
def test_parse_date_from_file_name_not_folder(name, expected):
    assert splits.parse_date(name) == expected


@pytest.mark.parametrize("bad", ["LeftClick.json", "033bf07 October 16 42/notes.json", "x 07 October.json"])
def test_parse_date_rejects_unparsable(bad):
    with pytest.raises(ValueError, match="cannot parse"):
        splits.parse_date(bad)


@pytest.mark.parametrize("seed", [0, 1, 5])
def test_no_date_in_more_than_one_split(tmp_path, seed):
    rows = _rows()  # 10 dates, 2 sessions per date, so a session-grouped split could separate a date
    assign, rep = splits.make_splits(rows, seed=seed)
    splits.write_splits(rows, assign, tmp_path / "s.csv")
    with open(tmp_path / "s.csv", newline="", encoding="utf-8") as f:
        got = list(csv.DictReader(f))
    assert len(got) == len(rows) and len({r["relative_path"] for r in got}) == len(rows), "row lost or repeated"
    by_date, by_session = {}, {}
    for r in got:
        by_date.setdefault(r["date"], set()).add(r["split"])
        by_session.setdefault(r["session_id"], set()).add(r["split"])
    assert len(by_date) == 10 and len(by_session) == 20
    assert all(len(v) == 1 for v in by_date.values()), "a date lies in several splits"
    assert all(len(v) == 1 for v in by_session.values()), "a session lies in several splits"
    dates = [d for s in splits.SPLITS for d in rep["dates"][s]]
    assert len(dates) == len(set(dates)) == 10, "date listed in several splits in the report"


def test_root_pseudo_session_dropped(tmp_path):
    rows = _rows(root=3)
    assign, rep = splits.make_splits(rows, seed=0)
    assert sum(rep["n_recordings"].values()) == len(rows) - 3
    splits.write_splits(rows, assign, tmp_path / "s.csv")
    text = (tmp_path / "s.csv").read_text(encoding="utf-8")
    assert "(root)" not in text and "Loose" not in text


def test_deterministic_and_report_fields():
    rows = _rows()
    a1, r1 = splits.make_splits(rows, seed=7)
    a2, r2 = splits.make_splits(list(reversed(rows)), seed=7)
    assert a1 == a2 and r1 == r2
    assert r1["grouping_key"] == "date" and r1["seed_requested"] == 7 and r1["seed_used"] >= 7
    assert "NOT claimed" in r1["note"]


def test_exact_duplicate_across_val_is_reported_not_fatal():
    rows = _rows(n_dates=4)  # 2 train / 1 val / 1 test dates
    rows[8]["sha256"] = rows[0]["sha256"]  # a file of date 02 duplicated into date 01
    reported = None
    for seed in range(60):  # single try per seed: look for a cut where the duplicate crosses train/val only
        try:
            _, rep = splits.make_splits(rows, seed=seed, tries=1)
        except ValueError:
            continue
        if rep["duplicates"]["n_groups_crossing_splits"]:
            reported = rep["duplicates"]
            break
    assert reported is not None, "no seed produced a reported (non-fatal) crossing"
    assert reported["n_exact_duplicate_groups"] == 1 and reported["n_groups_crossing_train_test"] == 0
    x = reported["crossing_splits"][0]
    assert not {"train", "test"} <= set(x["splits"]) and len(x["files"]) == 2


def test_seed_search_avoids_train_test_duplicate():
    rows = _rows(n_dates=4)
    rows[8]["sha256"] = rows[0]["sha256"]
    _, rep = splits.make_splits(rows, seed=0, tries=200)
    assert rep["duplicates"]["n_groups_crossing_train_test"] == 0
    assert all(not {"train", "test"} <= set(x["splits"]) for x in rep["duplicates"]["crossing_splits"])


@pytest.mark.parametrize("bad", ["Foo 1 ab 07 Octoberx 16 57 3.json", "Foo 1 ab 07 Banana 16 57 3.json",
                                 "Foo 1 ab107 October 16 57 3.json", "Foo 1 ab 07 Oct 16 57 3.json"])
def test_parse_date_rejects_misparse(bad):
    with pytest.raises(ValueError, match="cannot parse"):
        splits.parse_date(bad)


def test_exact_duplicate_spanning_train_and_test_fails():
    rows = _rows(n_dates=3)  # 1 date per split, so every cross-date duplicate pair crosses splits
    by_date = {}
    for i, r in enumerate(rows):
        by_date.setdefault(splits.parse_date(r["relative_path"]), i)
    first = sorted(by_date.values())
    for j in first[1:]:  # all three dates share one file content
        rows[j]["sha256"] = rows[first[0]]["sha256"]
    with pytest.raises(ValueError, match="span train and test"):
        splits.make_splits(rows, seed=0, tries=20)


def _patch_file(path, **fields):
    d = json.loads(path.read_text(encoding="utf-8"))
    d.update(fields)
    path.write_text(json.dumps(d), encoding="utf-8")


def _tree(tmp_path, n_dup=0, wrong_id=False, wrong_name=False):
    root = tmp_path / "Gestures"
    rng = np.random.RandomState(0)
    check = {}
    for k in range(3):
        name = f"LeftClick 0 h{k} 0{k + 1} October 10 10 {k}.json"
        write_recording(root / "aaa0001 October 10 10" / name, "LeftClick", 6 + k, rng)
        check[name] = True
    first = root / "aaa0001 October 10 10" / "LeftClick 0 h0 01 October 10 10 0.json"
    for k in range(n_dup):
        name = f"LeftClick 0 d{k} 09 October 10 10 {k}.json"
        shutil.copy(first, first.parent / name)
        check[name] = True
    for flag, field, value in ((wrong_id, "class_ID", 99), (wrong_name, "class_name", "LeftBack")):
        if flag:  # a 4th LeftClick file whose own label disagrees with the other three
            bad = root / "aaa0001 October 10 10" / f"LeftClick 0 bad{field} 02 October 10 10 0.json"
            write_recording(bad, "LeftClick", 6, rng)
            _patch_file(bad, **{field: value})
            check[bad.name] = True
    return root, check


def test_manifest_hashes_and_reports_exact_duplicates(tmp_path):
    root, check = _tree(tmp_path, n_dup=2)
    rows, anomalies, tokens = build_manifest.build(root, check)
    inc = [r for r in rows if r["included"]]
    assert len(inc) == 5 and all(len(r["sha256"]) == 64 for r in inc)
    s = build_manifest.summarise(rows, anomalies, tokens, len(check))
    d = s["exact_duplicates"]
    assert d["n_groups"] == 1 and d["n_redundant_files"] == 2 and len(d["groups"][0]) == 3
    assert s["n_included_hashed"] == 5
    assert "Exact duplicates" in build_manifest.to_markdown(s)


@pytest.mark.parametrize("kw,reason", [({"wrong_id": True}, "class_id_mismatch"),
                                       ({"wrong_name": True}, "class_name_mismatch")])
def test_manifest_excludes_label_mismatch(tmp_path, kw, reason):
    root, check = _tree(tmp_path, **kw)
    rows, anomalies, tokens = build_manifest.build(root, check)
    bad = next(r for r in rows if "bad" in r["relative_path"])
    assert bad["exclusion_reason"] == reason and bad["included"] is False and bad["sha256"] == ""
    assert sum(1 for r in rows if r["included"]) == 3
    s = build_manifest.summarise(rows, anomalies, tokens, len(check))
    assert s["exclusion_reasons"][reason] == 1
    assert s["per_class_all_outcomes"]["LeftClick"][reason] == 1


def test_manifest_excludes_unreadable_or_unlabelled(tmp_path):
    root, check = _tree(tmp_path)
    d = root / "aaa0001 October 10 10"
    (d / "LeftClick 0 junk 03 October 10 10 0.json").write_text("{not json", encoding="utf-8")
    (d / "LeftClick 0 nolabel 03 October 10 10 1.json").write_text(json.dumps({"frameData": {}}), encoding="utf-8")
    check.update({"LeftClick 0 junk 03 October 10 10 0.json": True, "LeftClick 0 nolabel 03 October 10 10 1.json": True})
    rows, _, _ = build_manifest.build(root, check)
    bad = [r for r in rows if "junk" in r["relative_path"] or "nolabel" in r["relative_path"]]
    assert len(bad) == 2 and all(r["exclusion_reason"] == "unreadable_or_unlabelled" and not r["included"] for r in bad)
    assert sum(1 for r in rows if r["included"]) == 3


def test_label_mismatch_never_raises_on_non_numeric_ids():
    row = {"class_name_canonical": "LeftClick", "file_class_id": "9"}
    assert loader.label_mismatch(row, "LeftClick", 9) == ""
    assert loader.label_mismatch(row, "LeftClick", "abc").startswith("class_id_mismatch")
    assert loader.label_mismatch({**row, "file_class_id": "x"}, "LeftClick", 9).startswith("class_id_mismatch")
    assert loader.label_mismatch({**row, "file_class_id": ""}, "LeftClick", 9) == ""


def test_date_vector_reads_date_column(tmp_path):
    from dataset_v2 import baselines

    rows = _rows(n_dates=3)
    assign, _ = splits.make_splits(rows, seed=0)
    splits.write_splits(rows, assign, tmp_path / "s.csv")
    paths = [r["relative_path"] for r in rows[:5]]
    (tmp_path / "p.txt").write_text("\n".join(paths) + "\n", encoding="utf-8")
    got = baselines.load_date_vector(tmp_path / "p.txt", tmp_path / "s.csv")
    assert list(got) == [splits.parse_date(p) for p in paths]


def test_manifest_file_class_id_is_not_the_global_id(tmp_path):
    root, check = _tree(tmp_path)
    rows, _, _ = build_manifest.build(root, check)
    inc = [r for r in rows if r["included"]]
    assert len(inc) == 3 and {r["file_class_id"] for r in inc} == {file_class_id("LeftClick")}
    assert file_class_id("LeftClick") != CLASS_ID["LeftClick"]


def test_loader_excludes_and_counts_label_mismatch(tmp_path):
    root, check = _tree(tmp_path)
    rows, _, _ = build_manifest.build(root, check)
    rows = [dict(r) for r in rows]
    rows[0]["file_class_id"] = 5  # manifest recorded a different class_ID than the file holds
    rows[1]["class_name_canonical"] = "LeftBack"  # manifest name differs from the file's class_name
    X, y, _, _, paths, _, problems = loader.build_arrays(rows, root, length=8, workers=1)
    assert len(X) == len(y) == len(paths) == 1
    assert loader.count_label_mismatches(problems) == {"class_id_mismatch": 1, "class_name_mismatch": 1}
    assert {p for p, _ in problems} == {rows[0]["relative_path"], rows[1]["relative_path"]}
