"""Installed versions of the pinned export dependencies must equal dataset_v2/requirements.txt."""

from importlib import metadata
from pathlib import Path

import pytest

REQUIREMENTS = Path(__file__).resolve().parents[1] / "requirements.txt"
CHECKED = ("onnx", "onnxruntime", "onnxscript")


def _pins() -> dict[str, str]:
    pins: dict[str, str] = {}
    for line in REQUIREMENTS.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "==" in line:
            name, version = line.split("==", 1)
            pins[name.strip().lower()] = version.strip()
    return pins


@pytest.mark.parametrize("name", CHECKED)
def test_installed_version_equals_pin(name: str) -> None:
    pins = _pins()
    assert name in pins, f"{name} is not pinned with == in requirements.txt"
    try:
        installed = metadata.version(name)
    except metadata.PackageNotFoundError:
        pytest.fail(f"{name} is pinned but not installed")
    assert installed == pins[name]
