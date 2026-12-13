"""Feature layout of a loader npz: version gate and channel subsets, read from the npz / its meta.json.

baselines, deep_baseline and grouped_cv take the layout from here instead of assuming the old 150-channel
(``v0-pos150``) layout. A legacy or unversioned npz is refused unless ``--allow-legacy`` is given."""
import json
import re
from pathlib import Path

import numpy as np

from .hand_contract import FEATURE_VERSIONS, HAND_V1, LEGACY_V0, N_CHANNELS

UNVERSIONED = "unversioned"
CHANNEL_KINDS = ("all", "root", "rotations")  # channel subsets for the --channels option (ablations)
_PATTERNS = {"root": r"_root_[xyz]$", "rotations": r"_j\d+_q[xyzw]$", "local_pos": r"_j\d+_[xyz]$"}


def add_layout_args(parser, channels=False):
    parser.add_argument("--allow-legacy", action="store_true",
                        help="accept an npz without feature_version or with the deprecated v0-pos150 features "
                             "(old numbers are not comparable with hand-v1)")
    if channels:
        parser.add_argument("--channels", choices=CHANNEL_KINDS, default="all",
                            help="ablation: use only the root channels or only the joint-rotation channels "
                                 "(chosen from the npz meta); val-only use, results record it")


def load_layout(npz_path, allow_legacy=False):
    """-> {"feature_version": str, "channel_names": list[str] | None}. Raises ValueError for an npz that has no
    feature_version, an unknown one or the legacy one, unless ``allow_legacy``."""
    npz_path = Path(npz_path)
    meta_path = npz_path.with_name(npz_path.stem + ".meta.json")
    meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
    with np.load(npz_path) as d:
        arr_version = str(d["feature_version"]) if "feature_version" in d.files else None
        n_channels = int(d["X"].shape[2])
    if arr_version and meta.get("feature_version") and arr_version != meta["feature_version"]:
        raise ValueError(f"npz feature_version {arr_version!r} != meta.json {meta['feature_version']!r}")
    version = arr_version or meta.get("feature_version") or UNVERSIONED
    if version != HAND_V1 and not allow_legacy:
        why = "has no feature_version" if version == UNVERSIONED else (
            "is the deprecated legacy layout" if version == LEGACY_V0 else f"has unknown feature_version {version!r}")
        raise ValueError(f"npz {why}: rebuild it with dataset_v2.loader (hand-v1) or pass --allow-legacy "
                         f"(known versions: {FEATURE_VERSIONS})")
    names = meta.get("channel_names")
    if version == HAND_V1 and (not names or len(names) != n_channels or n_channels != N_CHANNELS):
        raise ValueError(f"hand-v1 npz needs meta.json channel_names with {N_CHANNELS} entries matching X "
                         f"(got {len(names) if names else 0} names, X has {n_channels} channels)")
    return {"feature_version": version, "channel_names": list(names) if names else None}


def channel_mask(channel_names, kind):
    """Boolean mask over channels: ``root`` (``*_root_{x,y,z}``), ``rotations`` (``*_j<k>_q{x,y,z,w}``) or
    ``local_pos`` (``*_j<k>_{x,y,z}``); ``all`` selects everything."""
    names = list(channel_names)
    if kind == "all":
        return np.ones(len(names), dtype=bool)
    if kind not in _PATTERNS:
        raise ValueError(f"unknown channel kind {kind!r}; choose from {sorted(_PATTERNS) + ['all']}")
    rx = re.compile(_PATTERNS[kind])
    return np.asarray([bool(rx.search(n)) for n in names])


def side_masks(channel_names):
    """(left, right) boolean masks from the ``left_`` / ``right_`` channel-name prefixes."""
    names = list(channel_names)
    return (np.asarray([n.startswith("left_") for n in names]), np.asarray([n.startswith("right_") for n in names]))


def select_channels(X, layout, kind):
    """X restricted to ``kind`` channels (chosen from the meta channel names). Returns (X_sub, names_sub). ``all``
    returns X unchanged; another kind without channel names, or selecting nothing, raises ValueError."""
    names = layout["channel_names"]
    if kind == "all":
        return X, names
    if names is None:
        raise ValueError("--channels needs channel_names in the npz meta.json")
    if len(names) != X.shape[2]:
        raise ValueError(f"meta has {len(names)} channel names but X has {X.shape[2]} channels")
    m = channel_mask(names, kind)
    if not m.any():
        raise ValueError(f"no {kind!r} channels in this layout")
    return X[:, :, m], [n for n, k in zip(names, m) if k]
