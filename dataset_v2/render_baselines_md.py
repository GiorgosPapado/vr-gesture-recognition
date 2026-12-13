"""Render BASELINES.md from baselines_results.json (every number comes from the json, nothing is typed by hand).

    python -m dataset_v2.render_baselines_md [--results baselines_results.json] [--out BASELINES.md]
"""
import argparse
import json
from pathlib import Path

from .classes import CLASSES

HERE = Path(__file__).parent


def _ci(c):
    return f"[{c[0]:.3f}, {c[1]:.3f}]"


def _render_test_scored(results):
    """Separate table for `grouped_cv --score-test` outputs (CV selection on train+val, refit, scored once)."""
    first = results[0]
    L = ["## Test (scored once)", "",
         f"feature_version `{first['feature_version']}`, {first['channels']['n_channels']} channels. Source: "
         "`results_hand_v1/test_scored_*.json` (`grouped_cv --score-test`). Hyper-parameter chosen by "
         f"{first['n_folds']}-fold date-grouped CV over the {first['n_dates_pool']} train+val dates "
         f"({first['n_pool']} recordings), refit on train+val, test scored once per model with no retuning. "
         "Date-grouped; no participant independence is claimed. Models not listed here were not test-scored.", "",
         "| model | selected | CV macro-F1 (selected) | test accuracy | test macro-F1 | lowest-recall class | "
         "highest-recall class |",
         "|---|---|---|---|---|---|---|"]
    for d in results:
        sel = d["selected"]
        cv = next(c["mean_macro_f1"] for c in d["cv"] if c["param"] == sel)
        rec = {CLASSES[int(k)]: v for k, v in d["test"]["per_class_recall"].items()}
        lo, hi = min(rec, key=rec.get), max(rec, key=rec.get)
        L.append(f"| {d['model']} | {', '.join(f'{k}={v}' for k, v in sel.items())} | {cv:.3f} | "
                 f"{d['test']['accuracy']:.3f} | {d['test']['macro_f1']:.3f} | {lo} ({rec[lo]:.2f}) | "
                 f"{hi} ({rec[hi]:.2f}) |")
    L += ["", "No bootstrap CI is computed for these runs.", "", "### Per-class test recall", "",
          "| class | " + " | ".join(d["model"] for d in results) + " |", "|---|" + "---|" * len(results)]
    for i, name in enumerate(CLASSES):
        L.append(f"| {name} | " + " | ".join(f"{d['test']['per_class_recall'][str(i)]:.2f}" for d in results) + " |")
    return L


def load_test_scored(directory):
    """test_scored_*.json files in `directory`, sorted by name; empty list if none."""
    return [json.loads(f.read_text(encoding="utf-8")) for f in sorted(Path(directory).glob("test_scored_*.json"))]


def _render_val_only(r, models, test_results=()):
    """Val-only summary (test_scored false): feature version, models, grid-edge flags, ablations, hand presence."""
    fv, nc = r.get("feature_version", "unknown"), r.get("n_channels")
    L = ["# Baselines (generated, validation only)", "",
         f"feature_version `{fv}`" + (f", {nc} channels" if nc else "") + f", {r['n_features']} features "
         f"(time series subsampled to {r['feat_len']} steps). **test_scored: false**: the test split was NOT scored, "
         "only validation metrics exist in this results file"
         + (" (see the separate test table below)" if test_results else "") + ". Recordings: "
         f"train {r['n']['train']}, val {r['n']['val']}, test {r['n']['test']} (not scored here); seed {r['seed']}. "
         "Date-grouped split; no participant independence is claimed.", "",
         "## Main result (validation)", "",
         "| model | selected | optimum on grid edge | iterations used | val accuracy | val macro-F1 |",
         "|---|---|---|---|---|---|"]
    for m in models:
        e = r["models"][m]
        L.append(f"| {m} | {e['selected']} | {e['selected_on_grid_edge']} | {e.get('n_iter_reached') or 'n/a'} | "
                 f"{e['val']['accuracy']:.3f} | {e['val']['macro_f1']:.3f} |")
    h = r.get("hand_presence_baseline")
    mc = r.get("majority_class_chance")
    if h:
        L += ["", f"Hand-presence-only baseline: val accuracy {h['val']['accuracy']:.3f}, macro-F1 "
              f"{h['val']['macro_f1']:.3f}."]
    if mc:
        L += ["", f"Chance: majority class val accuracy {mc['val_accuracy']:.3f}; uniform {mc['uniform_chance']:.3f}."]
    abl = [(k, r[k]) for k in ("ablation_root_only", "ablation_rotations_only") if k in r]
    if abl:
        L += ["", "## Channel ablations (validation)", "",
              "Same protocol, hyper-parameter reselected on val for each subset.", "",
              "| subset | channels | features | model | selected | grid edge | val accuracy | val macro-F1 |",
              "|---|---|---|---|---|---|---|---|"]
        for k, a in abl:
            for m, e in a["models"].items():
                L.append(f"| {k.removeprefix('ablation_')} | {a['n_channels']} | {a['n_features']} | {m} | "
                         f"{e['selected']} | {e['selected_on_grid_edge']} | {e['val']['accuracy']:.3f} | "
                         f"{e['val']['macro_f1']:.3f} |")
    if test_results:
        L += [""] + _render_test_scored(list(test_results))
    return "\n".join(L) + "\n"


def render(r, test_results=()):
    models = list(r["models"])
    if not r.get("test_scored", True):  # results without test metrics: val-only summary
        return _render_val_only(r, models, test_results)
    L = ["# Baselines (generated)", "",
         "Generated by `python -m dataset_v2.render_baselines_md` from `baselines_results.json` (written by "
         "`python -m dataset_v2.baselines`). All numbers below were computed on the same `manifest.csv` / `splits.csv` "
         f"(sha256 {r['inputs_sha256']['manifest.csv'][:12]} / {r['inputs_sha256']['splits.csv'][:12]}), seed {r['seed']}.",
         "", f"Recordings: train {r['n']['train']}, val {r['n']['val']}, test {r['n']['test']}. Features: the 64-step "
         f"series subsampled to {r['feat_len']} steps, {r['n_features']} features, standardised on train. Hyper-parameter "
         "chosen on val macro-F1 only; test scored once per model. Grids: "
         + "; ".join(f"{k} {v}" for k, v in r["grids"].items()) + ". "
         f"Logistic regression max_iter {r['models']['logreg']['max_iter']} (iterations used: "
         f"{r['models']['logreg']['n_iter_reached']}).", "",
         "Note: the two mislabelled loose files `Teleportation.json` and `Zoom.json` were removed from the source "
         "folders by the author and are not in the manifest, splits or npz (see DATA_CARD).", "",
         "## Main result (full test split)", "",
         "| model | selected | optimum on grid edge | val macro-F1 | test accuracy | test macro-F1 |",
         "|---|---|---|---|---|---|"]
    for m in models:
        e = r["models"][m]
        L.append(f"| {m} | {e['selected']} | {e['selected_on_grid_edge']} | {e['val']['macro_f1']:.3f} | "
                 f"{e['test']['accuracy']:.3f} | {e['test']['macro_f1']:.3f} |")
    edge = [m for m in models if r["models"][m]["selected_on_grid_edge"]]
    if edge:
        L += ["", "Grid edge: " + ", ".join(f"{m} selected {r['models'][m]['selected']}, the edge of its grid, so the true "
                                           "optimum may lie beyond; inspect the val curve"
                                           for m in edge) + " (see `val_search` in `baselines_results.json`)."]
    mc = r["majority_class_chance"]
    L += ["", f"Chance: majority class (train) test accuracy {mc['test_accuracy']:.3f}; uniform {mc['uniform_chance']:.3f}.", ""]

    miss = r.get("splits_rows_not_in_npz", [])
    nroot = r["models"][models[0]].get("test_root_only", {}).get("n")
    L += ["## Effect of the (root) pseudo-session", "",
          "The 24 loose root files (one per class) form the pseudo-session `(root)` and the split puts that whole "
          "session in the TEST split. They are single examples recorded outside any session, so they may be a "
          "different distribution from the session recordings. Test metrics are therefore given with and without them. "
          f"The npz used here contains {nroot} of them; rows of `splits.csv` that are not in the npz: "
          f"{', '.join(miss) if miss else 'none'}.", "",
          "| model | test acc (all) | test macro-F1 (all) | test acc (excl. root) | test macro-F1 (excl. root) "
          "| acc on the root files |",
          "|---|---|---|---|---|---|"]
    for m in models:
        e = r["models"][m]
        if "test_excl_root" in e:
            L.append(f"| {m} | {e['test']['accuracy']:.3f} | {e['test']['macro_f1']:.3f} | "
                     f"{e['test_excl_root']['accuracy']:.3f} | {e['test_excl_root']['macro_f1']:.3f} | "
                     f"{e['test_root_only']['accuracy']:.3f} (n={e['test_root_only']['n']}) |")
    L.append("")

    for key, title in (("bootstrap", "all test sessions"), ("bootstrap_excl_root", "excluding (root)")):
        b = r.get(key)
        if not b:
            continue
        L += [f"## Session-cluster bootstrap, 95% CI ({title})", "",
              f"{b['n_boot']} resamples of the {b.get('n_groups', b['n_sessions'])} test groups (recording dates; "
              "sessions in results from before the date split) with replacement (percentile interval; "
              "the same resamples for every model).", "", "| model | accuracy CI | macro-F1 CI |", "|---|---|---|"]
        for m, v in b["models"].items():
            L.append(f"| {m} | {_ci(v['accuracy_ci95'])} | {_ci(v['macro_f1_ci95'])} |")
        d = b.get("logreg_minus_lda")
        if d:
            L += ["", f"Paired difference logreg - lda: accuracy {_ci(d['accuracy_ci95'])}, macro-F1 {_ci(d['macro_f1_ci95'])}. "
                  + ("The interval excludes 0 for "
                     + ", ".join(n for n, f in (("accuracy", d["accuracy_differs"]), ("macro-F1", d["macro_f1_differs"])) if f)
                     + "." if (d["accuracy_differs"] or d["macro_f1_differs"]) else
                     "Both intervals contain 0: logreg and lda are not distinguishable on this test split, "
                     "so they are not ranked.")]
        L.append("")

    L += ["## Within-hand accuracy and hand-presence baseline", "",
          "The absent hand is zero-filled, so which hand was used (left / right / both) is trivially readable from the "
          "input. Within-hand accuracy restricts the prediction to the classes of the true hand group (11-way for left "
          "and right recordings, 2-way for Teleportation/Zoom), i.e. it removes the left-vs-right decision.", "",
          "| model | within-hand overall | left (11-way) | right (11-way) | both (2-way) "
          "| hand-group accuracy of the unrestricted prediction |",
          "|---|---|---|---|---|---|"]
    for m in models:
        w = r["models"][m]["within_hand"]
        L.append(f"| {m} | {w['overall']:.3f} | {w['left']['accuracy']:.3f} (n={w['left']['n']}) | "
                 f"{w['right']['accuracy']:.3f} (n={w['right']['n']}) | {w['both']['accuracy']:.3f} (n={w['both']['n']}) | "
                 f"{w['hand_group_accuracy_of_unrestricted_prediction']:.3f} |")
    h = r["hand_presence_baseline"]
    L += ["", f"Hand-presence-only baseline ({h['description']}): test accuracy {h['test']['accuracy']:.3f}, macro-F1 "
          f"{h['test']['macro_f1']:.3f} (presence agrees with the class hand for {h['presence_agrees_with_class_hand']:.3f} "
          "of the recordings). Any model has to beat this, not only the 1/24 chance level.", ""]

    a = r.get("ablation_local_pos_only")
    if a:
        st = r["local_pos_stats"]
        L += ["## Ablation: local joint positions only (no root channels)", "",
              f"{a['n_features']} features. Same protocol, reselected on val. In the npz, {st['n_channels_max_abs_above_1e-6']} "
              f"of the {st['n_channels']} local joint-position channels ever exceed 1e-6 in absolute value; the median "
              f"channel maximum is {st['median_channel_max_abs']:.2g} and the overall maximum {st['max_abs']:.2g}. "
              "The local positions therefore carry almost no gesture information in this export (cause not verified).", "",
              "| model | selected | val macro-F1 | test accuracy | test macro-F1 | test acc excl. root "
              "| within-hand overall |",
              "|---|---|---|---|---|---|---|"]
        for m, e in a["models"].items():
            ex = e.get("test_excl_root", {}).get("accuracy")
            te, wh = e.get("test"), e.get("within_hand")  # ablations are never test-scored in new runs
            L.append(f"| {m} | {e['selected']} | {e['val']['macro_f1']:.3f} | "
                     f"{'not scored' if te is None else format(te['accuracy'], '.3f')} | "
                     f"{'not scored' if te is None else format(te['macro_f1'], '.3f')} | "
                     f"{'n/a' if ex is None else format(ex, '.3f')} | "
                     f"{'n/a' if wh is None else format(wh['overall'], '.3f')} |")
        L.append("")

    L += ["## Per-class test recall (full test split)", "", "| class | " + " | ".join(models) + " |",
          "|---|" + "---|" * len(models)]
    for i, name in enumerate(CLASSES):
        L.append(f"| {name} | " + " | ".join(f"{r['models'][m]['test']['per_class_recall'][str(i)]:.2f}" for m in models) + " |")
    return "\n".join(L) + "\n"


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results", default=str(HERE / "baselines_results.json"))
    p.add_argument("--test-dir", default=str(HERE / "results_hand_v1"), help="dir with test_scored_*.json")
    p.add_argument("--out", default=str(HERE / "BASELINES.md"))
    a = p.parse_args(argv)
    r = json.loads(Path(a.results).read_text(encoding="utf-8"))
    Path(a.out).write_text(render(r, load_test_scored(a.test_dir)), encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
