# Legacy training pipeline

**LEGACY pipeline. Do not reuse its splits or numbers.** It trains on a different dataset (`.bin` msgpack recordings with different class ids than VRGestures v2) with an ungrouped random split, so its scores are not comparable to `dataset_v2` (date-grouped split). For current work see `dataset_v2/` and [docs/REPRODUCE.md](../../../docs/REPRODUCE.md).

## Setup

Use Python 3.10: the pins (numpy 1.22, sktime 0.15.1, tensorflow 2.11, ...) predate newer interpreters, and no other version was tested. The requirements are Windows-oriented (e.g. pywin32, tensorflow-intel) and were not rewritten for other platforms. torch and onnxruntime are listed unpinned.

```bash
cd training/components/ml
pip install -r training-pins.txt
pip install deps/hydra-nevergrad-sweeper-1.2.0.tar
```

The sweeper archive is an edited copy of the PyPI one, patched for numpy and nevergrad version incompatibilities. Nevergrad is pinned to a git commit because a release was not verified with the patched sweeper (see the comment in `training-pins.txt`).

Machine-specific settings come from `src/conf/environment/local.yaml` and can be overridden with environment variables: `VRG_PYTHON`, `VRG_SRC_DIR` (also the MLflow `mlruns` location), `VRG_CONTROLLER_DATASET_DIR`, `VRG_HAND_DATASET_DIR`, `VRG_ONNX_MODEL` (the model used by `evaluate_onnx`).

`.vscode/launch.json` reads dataset locations from `VRG_DATASET_ROOT_A` (root holding `controller-gesture-dataset/` and `hand-gesture-dataset/`) and `VRG_DATASET_ROOT_B` (root holding the other dataset folders named in that file).

## Run

```bash
cd training/components/ml/src
export VRG_CONTROLLER_DATASET_DIR=/path/to/controller-gesture-dataset
python train.py --config-name train-all -m
```

| Entry point | Default config | Other configs |
|---|---|---|
| `train.py` | `train-all` | `train-alex`, `train-george` |
| `bench.py` | `bench-all` | `bench-controller`, `bench-left-hands`, `bench-right-hands` |
| `evaluate_cv.py` (used by `run_evaluation.bat`) | `test` | |
| `export_onnx_cli.py`, `test_onnx.py` | `onnx` | |

The `run_*.bat` scripts are Windows examples. Run outputs (`mlruns/`, `multirun/`) are git-ignored.

`train.py` refuses `dataset.balanced: true`. Balancing repeats rows, and repeating them before cross-validation would put copies of one recording in both the training and the validation fold. No config in `src/conf` sets it.

Not documented: the `.bin` dataset format, the sweep results and the ONNX export workflow of this pipeline.

## Export to the generic npz format

`src/export_npz.py` converts the controller or hand dataset (via the existing `dataset/controller.py` / `dataset/hands.py`
loaders) to `X` (N, T, C) float32 + `y` (N,) int64 in an `.npz` with a `.meta.json`, the interchange format used by
`efficient-inference/ofa_transformer`. Each recording is linearly resampled to `--length` steps (or zero-padded / cropped
with `--pad`); the datasets have no subject id, so none is written. Run it from `src/`:

```
python export_npz.py --loader controller --dataset-dir <folder with *.bin> --out out/controller.npz
python export_npz.py --loader hand --dataset-dir <folder with *.bin> --out out/hand.npz --handedness right --length 64
```
