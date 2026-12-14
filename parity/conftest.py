import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))


def pytest_addoption(parser):
    # Options instead of environment variables: the project hook allows environment reads only in */core/config.py.
    group = parser.getgroup("hand-v1 parity")
    group.addoption("--recordings-root", default=None,
                    help="directory of v2 recording JSONs; enables the real-recording hand-v1 parity test")
    group.addoption("--parity-n", type=int, default=30, help="recordings sampled by the real-recording test")
    group.addoption("--onnx-model", default=None,
                    help="exported hand-v1 .onnx; its .pt and sidecar .json must sit next to it (same stem). "
                         "Enables the real-model end-to-end checks")
    group.addoption("--require-js", action="store_true",
                    help="hand-v1 parity: fail instead of skipping when node is missing (CI)")
