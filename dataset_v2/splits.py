"""Date-grouped train/val/test splits for VRGestures v2.

All recordings of one recording DATE go to the same split. The date is parsed from the recording file name
``<Class> <n> <hash> <DD> <Month> <HH> <MM> <k>.json`` and is keyed ``"<Month> <DD>"`` (the year is not encoded).
It is NOT taken from the session folder name: in ``<hash> <Month> <HH> <MM>`` the two numbers are an hour and a
minute, not a day. Loose root files (session ``(root)``) are dropped: they carry no date and are not part of the
split.

Grouping by date is a stricter proxy than grouping by session (back-to-back sessions of one day are likely the same
person) but participant ids are not stored in the files, so participant independence is NOT claimed.

Dates are shuffled with a seed and assigned 70/15/15 by date count. Because most dates contain only a subset of
the classes, ``tries`` consecutive seeds (seed, seed+1, ...) are scanned and the best split is kept: fewest exact
duplicate groups (sha256) spanning train and test, then fewest classes missing from any split, then closest
recording fractions. The seed actually used is recorded. If an exact duplicate still spans train and test the
split FAILS (ValueError); duplicates that cross other split pairs are listed in the report.
This is a fresh cut: the old session-grouped assignments (whose test set was already scored) are not reused.

Run: python -m dataset_v2.splits --manifest dataset_v2/manifest.csv --out dataset_v2/splits.csv
"""
import argparse
import csv
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from .build_manifest import duplicate_groups

SPLITS = ("train", "val", "test")
GROUPING_KEY = "date"
ROOT_SESSION = "(root)"
NOTE = ("recordings are grouped by recording date (<Month> <DD> parsed from the file name; the year is not "
        "encoded); participant ids are not in the files, so participant independence is NOT claimed")
MONTHS = ("January", "February", "March", "April", "May", "June", "July", "August", "September", "October",
          "November", "December")
_DATE_RX = re.compile(r"(?:^|(?<= ))(\d{1,2}) (" + "|".join(MONTHS) + r") \d{1,2} \d{1,2} \d+\.json$", re.IGNORECASE)


def parse_date(relative_path):
    """'<...>/<Class> <n> <hash> <DD> <Month> <HH> <MM> <k>.json' -> '<Month> <DD>' (e.g. 'October 07')."""
    m = _DATE_RX.search(relative_path.replace("\\", "/").rsplit("/", 1)[-1])
    if not m:
        raise ValueError(f"cannot parse a recording date from file name {relative_path!r}")
    return f"{m[2].capitalize()} {int(m[1]):02d}"


def usable_rows(rows):
    """Included, in-vocabulary, non-``(root)`` manifest rows."""
    return [r for r in rows if str(r["included"]) == "True" and str(r.get("class_in_vocabulary", True)) == "True"
            and r["session_id"] != ROOT_SESSION]


def _assign(groups, rng, fractions):
    order = list(groups)
    rng.shuffle(order)
    n = len(order)
    n_val = max(1, round(n * fractions[1])) if n >= 3 else 0
    n_test = max(1, round(n * fractions[2])) if n >= 3 else 0
    n_train = n - n_val - n_test
    return {s: ("train" if i < n_train else "val" if i < n_train + n_val else "test") for i, s in enumerate(order)}


def _cross_split_duplicates(dup_groups, assign):
    """Duplicate groups whose files lie in more than one split -> list of dicts (files with their split)."""
    out = []
    for g in dup_groups:
        sp = {r["relative_path"]: assign[parse_date(r["relative_path"])] for r in g}
        if len(set(sp.values())) > 1:
            out.append({"sha256": g[0]["sha256"], "files": sp, "splits": sorted(set(sp.values()))})
    return out


def _is_train_test(dup):
    return "train" in dup["splits"] and "test" in dup["splits"]


def make_splits(rows, seed=0, fractions=(0.7, 0.15, 0.15), tries=500):
    """rows: manifest dicts. Returns (date -> split, report dict). Raises ValueError if an exact duplicate
    (same sha256) spans train and test."""
    rows = usable_rows(rows)
    per_date = defaultdict(Counter)
    for r in rows:
        per_date[parse_date(r["relative_path"])][r["class_name_canonical"]] += 1
    dates = sorted(per_date)
    all_classes = {c for v in per_date.values() for c in v}
    total = sum(sum(v.values()) for v in per_date.values())
    dups = duplicate_groups(rows)  # rows are already usable (included), so the string "True" flag is fine
    best = None
    for t in range(max(1, tries)):
        rng = np.random.RandomState(seed + t)
        a = _assign(dates, rng, fractions)
        counts = {s: Counter() for s in SPLITS}
        for d, cc in per_date.items():
            counts[a[d]].update(cc)
        missing = sum(len(all_classes - set(c)) for c in counts.values())
        dev = sum(abs(sum(counts[s].values()) / total - f) for s, f in zip(SPLITS, fractions))
        n_tt = sum(1 for x in _cross_split_duplicates(dups, a) if _is_train_test(x))
        if best is None or (n_tt, missing, dev) < best[0]:
            best = ((n_tt, missing, dev), a, counts, seed + t)
        if n_tt == 0 and missing == 0 and dev < 0.05:
            break
    (n_tt, _, _), assign, counts, used = best
    cross = _cross_split_duplicates(dups, assign)
    if n_tt:
        raise ValueError(f"{n_tt} exact-duplicate group(s) span train and test for every one of {max(1, tries)} "
                         f"seeds from {seed}; best split still leaks: {[x for x in cross if _is_train_test(x)][:3]}")
    report = {
        "grouping_key": GROUPING_KEY, "seed_requested": seed, "seed_used": used, "fractions": list(fractions),
        "tries": tries,
        "n_dates": {s: sum(1 for v in assign.values() if v == s) for s in SPLITS},
        "dates": {s: sorted(d for d, v in assign.items() if v == s) for s in SPLITS},
        "n_recordings": {s: int(sum(counts[s].values())) for s in SPLITS},
        "class_counts": {s: dict(sorted(counts[s].items())) for s in SPLITS},
        "duplicates": {"n_exact_duplicate_groups": len(dups), "n_groups_crossing_splits": len(cross),
                       "n_groups_crossing_train_test": sum(1 for x in cross if _is_train_test(x)), "crossing_splits": cross,
                       "policy": "split fails if an exact duplicate spans train and test; seed search prefers "
                                 "splits without such duplicates; other crossings are listed here"},
        "warnings": [f"split '{s}' has no recordings of class {c}" for s in SPLITS
                     for c in sorted(all_classes - set(counts[s]))],
        "note": NOTE,
    }
    return assign, report


def write_splits(rows, assign, path):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["relative_path", "session_id", "date", "class_name_canonical", "class_id", "split"])
        for r in usable_rows(rows):
            d = parse_date(r["relative_path"])
            w.writerow([r["relative_path"], r["session_id"], d, r["class_name_canonical"], r["class_id"], assign[d]])


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--manifest", default=str(Path(__file__).parent / "manifest.csv"))
    p.add_argument("--out", default=str(Path(__file__).parent / "splits.csv"))
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--tries", type=int, default=500)
    p.add_argument("--fractions", type=float, nargs=3, default=[0.7, 0.15, 0.15])
    a = p.parse_args(argv)
    with open(a.manifest, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assign, report = make_splits(rows, a.seed, tuple(a.fractions), a.tries)
    write_splits(rows, assign, a.out)
    rep = Path(a.out).with_name(Path(a.out).stem + "_report.json")
    rep.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: report[k] for k in ("grouping_key", "seed_used", "n_dates", "n_recordings", "warnings")},
                     indent=1))


if __name__ == "__main__":
    main()
