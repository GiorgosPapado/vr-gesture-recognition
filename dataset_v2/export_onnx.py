"""ONNX export of the final hand-v1 GRU and its export-time checks. Reads the ``final_fit`` artifact, writes
``<model-id>.onnx`` next to it and extends the sidecar json (``outputs``, ``onnx``, ``env`` versions).

    python -m dataset_v2.export_onnx --model-dir <artifact dir> --npz <dir>/vrgestures_v2.npz [--model-id hand-v1-gru-r1]

The graph takes RAW hand-v1 features ``hand_v1`` [B,64,198] float32 (the standardisation is baked in as constants) and
returns ``logits`` [B,24] and ``probabilities`` = softmax(logits) [B,24] (uncalibrated, no reject class). Opset 18, only
the batch axis is dynamic. Exporter: torch's dynamo exporter first, the legacy exporter as a fallback; the one used is
recorded. Every numeric check uses train+val rows ONLY: test rows are filtered out before any array reaches a check and
nothing here reads test labels. Heavy imports (torch, onnx, onnxruntime) happen inside functions, never at import."""
import argparse
import getpass
import hashlib
import json
import re
import sys
import warnings
from pathlib import Path

import numpy as np

from .baselines import load_split_vector, redact_command
from .classes import CLASSES
from .deep_baseline import _git_commit, _sha, _torch, build_model
from .final_fit import _dirty, class_index, pool_mask
from .hand_contract import HAND_V1, N_CHANNELS, N_STEPS
from .model_card import validate_exported_sidecar

INPUT_NAME = "hand_v1"
OUTPUT_NAMES = ("logits", "probabilities")
OPSET = 18
LOGIT_TOL = 1e-4  # max abs logit difference, ORT vs torch
PROB_TOL = 1e-5  # max abs probability difference
MARGIN_TOL = 1e-4  # an argmax disagreement is tolerated only below this top-2 logit margin (and is counted)
SUM_TOL = 1e-5  # |sum(probabilities) - 1|
RECALL_MIN = 0.8  # per-class recall of the ORT argmax on the pool (permutation sanity check, not an estimate)
BATCH_SIZES = (1, 3, 64)  # plus the whole pool in one call
OUTPUTS = [
    {"name": "logits", "shape": ["B", len(CLASSES)], "dtype": "float32",
     "meaning": "raw class scores in the order of `classes`"},
    {"name": "probabilities", "shape": ["B", len(CLASSES)], "dtype": "float32",
     "meaning": "softmax(logits); uncalibrated; there is no reject class"},
]


def _ort():
    try:
        import onnxruntime
    except ImportError as e:  # pragma: no cover
        raise SystemExit("export_onnx needs onnx, onnxruntime and onnxscript: pip install -r dataset_v2/requirements.txt") from e
    return onnxruntime


def _onnx():
    import onnx
    return onnx


_WIN_PATH = re.compile(r"(?<![A-Za-z])[A-Za-z]:[\\/][^\s'\"<>|]*")
_POSIX_PATH = re.compile(r"(?<![\w.:/])/(?:[\w.\-]+/)+[\w.\-]*")


def scrub_text(text):
    """Remove host details from a message before it goes into the sidecar: absolute paths (Windows or POSIX) become
    ``<abs>/<basename>`` and the current user name becomes ``<user>``."""

    def base(m):
        return "<abs>/" + re.split(r"[\\/]", m.group(0).rstrip("\\/"))[-1]

    text = _POSIX_PATH.sub(base, _WIN_PATH.sub(base, text))
    try:
        user = getpass.getuser()
    except Exception:  # noqa: BLE001 - no user name available: nothing more to scrub
        return text
    return re.sub(re.escape(user), "<user>", text, flags=re.IGNORECASE) if len(user) > 2 else text


def export_code_block(allow_dirty, command):
    """Provenance of the export code itself (the sidecar's ``code`` block describes the fit code). A git failure counts
    as dirty."""
    return {"git_commit": _git_commit(), "dirty": _dirty(), "allow_dirty": bool(allow_dirty), "command": command}


def build_wrapper(model, mean, std):
    """Standardise (constant buffers) -> GRU -> head -> (logits, softmax). ``mean``/``std``: (C,) tensors."""
    torch = _torch()

    class HandV1Export(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.model = model
            self.register_buffer("mean", mean.clone().float())
            self.register_buffer("std", std.clone().float())

        def forward(self, x):  # x: raw hand-v1 features [B, T, C]
            logits = self.model((x - self.mean) / self.std)
            return logits, torch.softmax(logits, dim=-1)

    return HandV1Export().eval()


def load_wrapper(pt_path, card):
    """Wrapper from the ``final_fit`` .pt (tensors only) after checking its sha256 and scaler against the sidecar."""
    torch = _torch()
    if _sha(pt_path) != card["pt_sha256"]:
        raise ValueError("the .pt file does not match pt_sha256 in the sidecar")
    ckpt = torch.load(pt_path, map_location="cpu", weights_only=True)
    for key in ("mean", "std"):
        if not np.array_equal(ckpt[f"scaler_{key}"].numpy(), np.asarray(card["scaler"][key], dtype=np.float32)):
            raise ValueError(f"scaler {key} in the .pt differs from the sidecar")
    model = build_model("gru", len(card["input"]["channel_names"]), len(card["classes"]))
    model.load_state_dict(ckpt["state_dict"])
    return build_wrapper(model.eval(), ckpt["scaler_mean"], ckpt["scaler_std"])


def _export_dynamo(torch, wrapper, example, path):
    from torch.export import Dim
    torch.onnx.export(wrapper, (example,), str(path), input_names=[INPUT_NAME], output_names=list(OUTPUT_NAMES),
                      opset_version=OPSET, dynamo=True, external_data=False,
                      dynamic_shapes={"x": {0: Dim("batch")}})


def _export_legacy(torch, wrapper, example, path):
    axes = {INPUT_NAME: {0: "batch"}, OUTPUT_NAMES[0]: {0: "batch"}, OUTPUT_NAMES[1]: {0: "batch"}}
    torch.onnx.export(wrapper, (example,), str(path), input_names=[INPUT_NAME], output_names=list(OUTPUT_NAMES),
                      opset_version=OPSET, dynamo=False, dynamic_axes=axes)


def export_model(wrapper, path, n_steps, n_channels, exporter="auto"):
    """Write the ONNX file. ``auto``: dynamo, then legacy if dynamo raises. -> {"exporter", "fallback_reason", "warnings"}."""
    torch = _torch()
    example = torch.zeros(2, n_steps, n_channels)
    order = {"auto": ("dynamo", "legacy"), "dynamo": ("dynamo",), "legacy": ("legacy",)}[exporter]
    fns = {"dynamo": _export_dynamo, "legacy": _export_legacy}
    reason = None
    for name in order:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            try:
                fns[name](torch, wrapper, example, path)
            except Exception as e:  # noqa: BLE001 - any exporter failure falls through to the next exporter
                reason = scrub_text(f"{name} exporter failed: {type(e).__name__}: {str(e)[:200]}")
                continue
        return {"exporter": name, "fallback_reason": reason, "warnings": sorted({_warning_text(w) for w in caught})}
    raise RuntimeError(f"no exporter worked; last: {reason}")


def _warning_text(w):
    msg = " ".join(str(w.message).split())[:400]
    return scrub_text(f"{w.category.__name__}: {msg}")


def embed_metadata(path, card, exporter_info, export_commit=None):
    """Write the contract keys into the model's ``metadata_props`` (the same values the sidecar holds).
    ``git_commit`` is the commit of the fit code, ``export_commit`` the commit of this export code."""
    onnx = _onnx()
    m = onnx.load(str(path))
    props = {"model_id": card["model_id"], "feature_version": card["feature_version"],
             "classes": json.dumps(card["classes"]), "channel_names_sha256": card["input"]["channel_names_sha256"],
             "opset": str(OPSET), "git_commit": str(card["code"]["git_commit"]), "export_commit": str(export_commit),
             "pt_sha256": card["pt_sha256"], "exporter": exporter_info["exporter"],
             "outputs": "logits; probabilities=softmax(logits), uncalibrated"}
    del m.metadata_props[:]
    for k, v in props.items():
        entry = m.metadata_props.add()
        entry.key, entry.value = k, v
    onnx.save(m, str(path))


def structure_checks(path, n_steps, n_channels, n_classes):
    """onnx.checker + names, shapes, opset and op types of the final file. -> dict (raises on a violation)."""
    onnx = _onnx()
    m = onnx.load(str(path))
    onnx.checker.check_model(m)
    opset = {o.domain: o.version for o in m.opset_import}.get("", None)
    if opset != OPSET:
        raise ValueError(f"opset {opset} != {OPSET}")

    def dims(t):
        return [d.dim_value if d.HasField("dim_value") else d.dim_param for d in t.type.tensor_type.shape.dim]

    ins, outs = list(m.graph.input), list(m.graph.output)
    if [i.name for i in ins] != [INPUT_NAME] or [o.name for o in outs] != list(OUTPUT_NAMES):
        raise ValueError("input/output names differ from the contract")
    d_in = dims(ins[0])
    if not (isinstance(d_in[0], str) and d_in[0] and d_in[1:] == [n_steps, n_channels]):
        raise ValueError(f"input shape {d_in}: only the batch axis may be dynamic")
    for o in outs:
        d_out = dims(o)
        if not (isinstance(d_out[0], str) and d_out[0] and d_out[1:] == [n_classes]):
            raise ValueError(f"output {o.name} shape {d_out}")
    return {"checker": "passed", "input_shape": d_in, "opset": opset,
            "op_types": sorted({n.op_type for n in m.graph.node}),
            "metadata_keys": sorted(p.key for p in m.metadata_props)}


def torch_outputs(wrapper, X, bs=512):
    torch = _torch()
    logits, probs = [], []
    with torch.no_grad():
        for i in range(0, len(X), bs):
            lg, pr = wrapper(torch.from_numpy(np.ascontiguousarray(X[i:i + bs], dtype=np.float32)))
            logits.append(lg.numpy())
            probs.append(pr.numpy())
    return np.concatenate(logits), np.concatenate(probs)


def new_session(path):
    return _ort().InferenceSession(str(path), providers=["CPUExecutionProvider"])


def ort_outputs(sess, X, bs):
    X = np.ascontiguousarray(X, dtype=np.float32)
    parts = [sess.run(list(OUTPUT_NAMES), {INPUT_NAME: X[i:i + bs]}) for i in range(0, len(X), bs)]
    return np.concatenate([p[0] for p in parts]), np.concatenate([p[1] for p in parts])


def numeric_checks(sess, t_logits, t_probs, X, batch_sizes=BATCH_SIZES):
    """ORT CPU vs the torch wrapper on the given (train+val) rows at several batch sizes plus the whole set at once."""
    top2 = np.sort(t_logits, axis=1)[:, -2:]
    margin = top2[:, 1] - top2[:, 0]
    t_arg = t_logits.argmax(1)
    res = {}
    for bs in (*batch_sizes, len(X)):
        lg, pr = ort_outputs(sess, X, bs)
        wrong = lg.argmax(1) != t_arg
        res[str(bs) if bs != len(X) else "whole_pool"] = {
            "batch_size": int(bs), "n_rows": int(len(X)), "max_abs_logit_diff": float(np.abs(lg - t_logits).max()),
            "max_abs_prob_diff": float(np.abs(pr - t_probs).max()), "argmax_disagreements": int(wrong.sum()),
            "argmax_disagreements_with_margin_ge_tol": int((wrong & (margin >= MARGIN_TOL)).sum()),
            "rows_with_margin_lt_tol": int((margin < MARGIN_TOL).sum()),
            "max_abs_prob_sum_error": float(np.abs(pr.sum(1) - 1).max())}
    bad = {k: v for k, v in res.items() if v["max_abs_logit_diff"] > LOGIT_TOL or v["max_abs_prob_diff"] > PROB_TOL
           or v["argmax_disagreements_with_margin_ge_tol"] or v["max_abs_prob_sum_error"] > SUM_TOL}
    if bad:
        raise ValueError(f"numeric check failed (tolerances: logit {LOGIT_TOL}, prob {PROB_TOL}): {bad}")
    return res


def check_class_order(card_classes, onnx_path):
    """Sidecar classes and the model's metadata classes must both equal ``classes.CLASSES`` (same order)."""
    onnx = _onnx()
    meta = {p.key: p.value for p in onnx.load(str(onnx_path)).metadata_props}
    if list(card_classes) != list(CLASSES) or json.loads(meta["classes"]) != list(CLASSES):
        raise ValueError("class order differs from classes.CLASSES")
    return {"classes_equal_CLASSES": True, "n_classes": len(CLASSES)}


def recall_check(pred_idx, y_idx, classes):
    """Per-class recall of the ORT argmax (names via the metadata order) on the train+val pool; each must exceed the floor.
    A permutation sanity check on training data, not a performance estimate."""
    recall = {}
    for i, name in enumerate(classes):
        sel = y_idx == i
        recall[name] = float((pred_idx[sel] == i).mean()) if sel.any() else float("nan")
    low = {k: v for k, v in recall.items() if not v > RECALL_MIN}
    if low:
        raise ValueError(f"per-class recall <= {RECALL_MIN} on the pool (class order skew?): {low}")
    return {"min_recall": min(recall.values()), "floor": RECALL_MIN, "per_class": recall,
            "note": "training-data sanity check (train+val), not an estimate"}


def runtime_checks(path, X_row, n_steps, n_channels, n_classes):
    """Fresh CPU session: zero tensor and one real row give finite outputs with probabilities summing to 1; a wrong
    shape or dtype is rejected."""
    sess = new_session(path)
    out = {"providers": sess.get_providers()}
    for label, x in (("zeros", np.zeros((1, n_steps, n_channels), np.float32)), ("row", X_row[None].astype(np.float32))):
        lg, pr = sess.run(list(OUTPUT_NAMES), {INPUT_NAME: x})
        if lg.shape != (1, n_classes) or pr.shape != (1, n_classes) or not (np.isfinite(lg).all() and np.isfinite(pr).all()):
            raise ValueError(f"smoke test ({label}): bad shape or non-finite output")
        if abs(float(pr.sum()) - 1) > SUM_TOL:
            raise ValueError(f"smoke test ({label}): probabilities do not sum to 1")
    rejected = {}
    bad_inputs = {"wrong_steps": np.zeros((1, n_steps - 1, n_channels), np.float32),
                  "wrong_channels": np.zeros((1, n_steps, n_channels + 1), np.float32),
                  "wrong_rank": np.zeros((n_steps, n_channels), np.float32),
                  "float64": np.zeros((1, n_steps, n_channels), np.float64)}
    for label, x in bad_inputs.items():
        try:
            sess.run(list(OUTPUT_NAMES), {INPUT_NAME: x})
        except Exception as e:  # noqa: BLE001 - ORT raises its own InvalidArgument; we record the class name
            rejected[label] = type(e).__name__
        else:
            raise ValueError(f"onnxruntime accepted a {label} input")
    out["smoke"] = "passed (zeros and one pool row: finite, shapes, probabilities sum to 1)"
    out["rejected_inputs"] = rejected
    return out


def pool_arrays(X, y, split):
    """train+val rows only, with labels as class indices. Everything after this call is test-free."""
    pool = pool_mask(split)
    return np.ascontiguousarray(X[pool], dtype=np.float32), class_index(y[pool])


def export_artifact(model_dir, model_id, X_pool, y_pool_idx, exporter="auto", versions=None, strict_hand_v1=True,
                    code=None):
    """Export, check and extend the sidecar. ``X_pool``/``y_pool_idx`` must be train+val only. ``code``: provenance of
    the export code (``export_code_block``). -> the extended sidecar."""
    model_dir = Path(model_dir)
    card = json.loads((model_dir / f"{model_id}.json").read_text(encoding="utf-8"))
    n_steps, n_channels = card["input"]["shape"][1], card["input"]["shape"][2]
    if strict_hand_v1 and (card["feature_version"], n_steps, n_channels) != (HAND_V1, N_STEPS, N_CHANNELS):
        raise ValueError("sidecar is not a hand-v1 [B,64,198] model")
    if card["data"]["n_test_in_fit"] != 0 or X_pool.shape[1:] != (n_steps, n_channels) or len(X_pool) != len(y_pool_idx):
        raise ValueError("pool arrays do not match the sidecar")
    if hashlib.sha256("\n".join(card["input"]["channel_names"]).encode("utf-8")).hexdigest() != \
            card["input"]["channel_names_sha256"]:
        raise ValueError("channel_names_sha256 does not match the channel names")
    wrapper = load_wrapper(model_dir / f"{model_id}.pt", card)
    path = model_dir / f"{model_id}.onnx"
    code = code or export_code_block(False, "export_onnx.export_artifact (library call)")
    info = export_model(wrapper, path, n_steps, n_channels, exporter)
    embed_metadata(path, card, info, code["git_commit"])
    checks = {"structure": structure_checks(path, n_steps, n_channels, len(card["classes"]))}
    sess = new_session(path)
    t_logits, t_probs = torch_outputs(wrapper, X_pool)
    checks["numerics_vs_torch"] = {"tolerances": {"max_abs_logit_diff": LOGIT_TOL, "max_abs_prob_diff": PROB_TOL,
                                                  "argmax_margin": MARGIN_TOL, "rows": "train+val only"},
                                   "by_batch_size": numeric_checks(sess, t_logits, t_probs, X_pool)}
    checks["class_order"] = check_class_order(card["classes"], path)
    checks["class_order"]["recall_on_pool"] = recall_check(ort_outputs(sess, X_pool, 512)[0].argmax(1), y_pool_idx,
                                                           card["classes"])
    checks["runtime"] = runtime_checks(path, X_pool[0], n_steps, n_channels, len(card["classes"]))
    card["outputs"] = OUTPUTS
    card["onnx"] = {"file": path.name, "opset": OPSET, "exporter": info["exporter"],
                    "fallback_reason": info["fallback_reason"], "export_warnings": info["warnings"],
                    "sha256": _sha(path), "size_bytes": path.stat().st_size, "input_names": [INPUT_NAME],
                    "output_names": list(OUTPUT_NAMES), "dynamic_axes": "batch (axis 0) of input and outputs",
                    "code": code, "checks": checks}
    card["env"].update(versions or _versions())
    validate_exported_sidecar(card)
    (model_dir / f"{model_id}.json").write_text(json.dumps(card, indent=2) + "\n", encoding="utf-8")
    return card


def _versions():
    """Versions of the export stack and the transitive packages that shape the file bytes (fingerprint of the environment)."""
    from importlib import metadata

    out = {}
    for name in ("onnx", "onnxruntime", "onnxscript", "protobuf", "onnx_ir", "ml_dtypes"):
        try:
            out[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            out[name] = "not installed"
    return out


def main(argv=None):
    for stream in (sys.stdout, sys.stderr):  # the dynamo exporter prints a non-cp1252 character on a Windows console
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model-dir", required=True, help="directory with <model-id>.pt and .json from final_fit")
    p.add_argument("--model-id", default="hand-v1-gru-r1")
    p.add_argument("--npz", required=True, help="the hand-v1 npz the model was fitted on (checked against the sidecar)")
    p.add_argument("--splits", default=str(Path(__file__).parent / "splits.csv"))
    p.add_argument("--exporter", choices=("auto", "dynamo", "legacy"), default="auto")
    p.add_argument("--allow-dirty", action="store_true",
                   help="allow a tracked-file-dirty git tree, or one whose state git cannot report (recorded)")
    a = p.parse_args(argv)
    model_dir, repo = Path(a.model_dir).resolve(), Path(__file__).resolve().parents[1]
    if model_dir == repo or repo in model_dir.parents:
        p.error("--model-dir must be outside the repository (weights are never committed)")
    code = export_code_block(a.allow_dirty, redact_command(argv if argv is not None else sys.argv[1:],
                                                             "python -m dataset_v2.export_onnx"))
    if code["dirty"] and not a.allow_dirty:
        p.error("git tree has uncommitted changes to tracked files (or git cannot report its state): "
                "commit them or pass --allow-dirty (recorded)")
    card = json.loads((Path(a.model_dir) / f"{a.model_id}.json").read_text(encoding="utf-8"))
    npz = Path(a.npz)
    if _sha(npz) != card["data"]["npz_sha256"] or _sha(a.splits) != card["data"]["splits_sha256"]:
        raise ValueError("npz or splits.csv differ from the ones the model was fitted on (sidecar sha256)")
    split = load_split_vector(npz.with_name(npz.stem + ".paths.txt"), a.splits)
    with np.load(npz) as d:
        X_pool, y_idx = pool_arrays(d["X"], d["y"], split)
    if len(X_pool) != card["data"]["n_pool"]:
        raise ValueError("pool size differs from the sidecar")
    out = export_artifact(a.model_dir, a.model_id, X_pool, y_idx, a.exporter, code=code)
    o = out["onnx"]
    print(f"wrote {o['file']} exporter={o['exporter']} opset={o['opset']} size={o['size_bytes']} sha256={o['sha256']}")
    for bs, r in o["checks"]["numerics_vs_torch"]["by_batch_size"].items():
        print(f"  batch {bs}: max|dlogit|={r['max_abs_logit_diff']:.2e} max|dprob|={r['max_abs_prob_diff']:.2e} "
              f"argmax disagreements={r['argmax_disagreements']}")


if __name__ == "__main__":
    main()
