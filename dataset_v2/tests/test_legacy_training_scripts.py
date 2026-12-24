"""Seeding and class balancing in the legacy scripts (training/components/ml/src).

Their dependencies (hydra, mlflow, sktime, pandas) are not installed in CI, so they are stubbed: each script runs
only up to the point where it would load the dataset.
"""
import random
import runpy
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import numpy as np
import pytest

SRC = Path(__file__).resolve().parents[2] / "training" / "components" / "ml" / "src"
STUBS = {
    "hydra": {"main": lambda **_: lambda fn: fn}, "hydra.utils": {"instantiate": None},
    "hydra.core": {}, "hydra.core.hydra_config": {"HydraConfig": None}, "omegaconf": {"DictConfig": dict},
    "mlflow": {}, "pandas": {}, "utils": {}, "utils.log": {"log_hyperparams": None, "write_scores": None},
    "utils.preproc": {"TSControllerTranslationCoordinateTransform": None},
}


class ReachedLoad(Exception):
    """Raised by the stubbed dataset loader."""


class Dataset(dict):
    """Minimal config node: attribute access plus the ``in`` operator."""

    __getattr__ = dict.__getitem__


@pytest.fixture
def run(monkeypatch):
    def load_dataset(**_):
        raise ReachedLoad

    stubs = {**STUBS, "utils.dataset": {"load_dataset": load_dataset, "balance_dataset": None}}
    for name, attributes in stubs.items():
        module = ModuleType(name)
        vars(module).update(attributes)
        monkeypatch.setitem(sys.modules, name, module)
    monkeypatch.setattr(random, "seed", random.seed)  # restored even if a script overwrites it
    states = random.getstate(), np.random.get_state()

    def _run(script, **extra):
        dataset = Dataset(dataset_loader="hand", path_to_dataset_dir="", feature_names=[], train_index_file="",
                          gesture_names=[], **extra)
        runpy.run_path(str(SRC / script))["main"](SimpleNamespace(random=SimpleNamespace(seed=7), dataset=dataset))

    yield _run
    random.setstate(states[0])
    np.random.set_state(states[1])


@pytest.mark.parametrize("script", ["train.py", "evaluate_cv.py"])
def test_script_seeds_both_generators(run, script):
    with pytest.raises(ReachedLoad):
        run(script)
    assert (random.random(), np.random.random()) == (random.Random(7).random(), np.random.RandomState(7).random())


def test_train_refuses_to_balance_before_cross_validation(run):
    with pytest.raises(ValueError, match="cross-validation folds"):
        run("train.py", balanced=True)


def test_train_accepts_balanced_false(run):
    with pytest.raises(ReachedLoad):
        run("train.py", balanced=False)
