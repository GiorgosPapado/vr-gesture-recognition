"""Installed versions of the pinned packages must equal dataset_v2/requirements.txt.

A package that is not installed is skipped (CI installs only the light pins, no torch/onnx). A package that IS installed
with another version fails: the numbers in the docs and the ONNX file bytes belong to the pinned environment. To tolerate
drift on a development machine, deselect the check: ``pytest -m "not pins"``. A torch local version such as ``+cpu``
is ignored in the comparison."""

from importlib import metadata
from pathlib import Path

import pytest

REQUIREMENTS = Path(__file__).resolve().parents[1] / "requirements.txt"
EXPECTED_PINNED = ("numpy", "scipy", "scikit-learn", "torch", "onnx", "onnxruntime", "onnxscript")


def _pins() -> dict[str, str]:
    pins: dict[str, str] = {}
    for line in REQUIREMENTS.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith(("#", "-")) and "==" in line:
            name, version = line.split("==", 1)
            pins[name.strip().lower()] = version.strip()
    return pins


def test_every_expected_package_is_pinned_with_equals() -> None:
    assert set(EXPECTED_PINNED) <= set(_pins())


@pytest.mark.pins
@pytest.mark.parametrize("name", EXPECTED_PINNED)
def test_installed_version_equals_pin(name: str) -> None:
    pinned = _pins()[name]
    try:
        installed = metadata.version(name)
    except metadata.PackageNotFoundError:
        pytest.skip(f"{name} is not installed here")
    assert installed.split("+", 1)[0] == pinned, f"{name} {installed} installed, {pinned} pinned"
