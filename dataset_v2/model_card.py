"""Sidecar (model card) schema for a shipped hand-v1 model: required keys and validation only, no logic.

Shared by ``final_fit`` (writes it) and, later, the ONNX export (extends it). The sidecar json is committed
(provenance in git); the weights are not."""

REQUIRED_KEYS = (
    "model_id", "feature_version", "classes", "input", "scaler", "recipe", "seed", "fit_split", "data", "code", "env",
    "metrics_reference", "caveats", "pt_sha256",
)
INPUT_KEYS = ("name", "shape", "dtype", "channel_names_sha256", "channel_names")
DATA_KEYS = ("npz_sha256", "splits_sha256", "paths_sha256", "split_seed_used", "grouping_key", "n_pool", "n_dates_pool",
             "n_test_in_fit")
CODE_KEYS = ("git_commit", "dirty", "allow_dirty", "command")
ENV_KEYS = ("torch", "numpy", "python", "threads", "deterministic", "device")
REFERENCE_KEYS = ("source", "test_accuracy", "test_macro_f1", "cv_macro_f1_selected", "identity_check")
CAVEATS = (
    "splits are date-grouped: no participant independence is claimed",
    "the test split holds only 2 recording dates (926 recordings): wide uncertainty",
    "the GRU grid and epoch cap were changed after earlier validation results (protocol change)",
    "probabilities are uncalibrated and there is no reject class: the model always outputs one of the 24 classes",
    "test metrics refer to the scored run of the same recipe; they are not a fresh estimate for these weights",
)


def validate_sidecar(card):
    """Raise ValueError naming every missing key (top level and the nested groups); return ``card``."""
    missing = [k for k in REQUIRED_KEYS if k not in card]
    for group, keys in (("input", INPUT_KEYS), ("data", DATA_KEYS), ("code", CODE_KEYS), ("env", ENV_KEYS),
                        ("metrics_reference", REFERENCE_KEYS)):
        if isinstance(card.get(group), dict):
            missing += [f"{group}.{k}" for k in keys if k not in card[group]]
    if missing:
        raise ValueError(f"sidecar is missing keys: {missing}")
    if card["data"]["n_test_in_fit"] != 0:
        raise ValueError("sidecar records test rows in the fit")
    if not card["caveats"]:
        raise ValueError("sidecar has no caveats")
    return card
