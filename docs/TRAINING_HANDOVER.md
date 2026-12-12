# Training handover: VR gesture recognition

Written 2026-12-12. **State: baselines only, no final model.** On the v2 data (24 classes, session-grouped split, CPU) logistic regression scored 0.397 test accuracy and a GRU 0.409 ± 0.022; no neural model clearly beat the linear one (see README, Results). The ONNX files in this repo are of unknown provenance (`MODELS.md`).

CPU is enough; the recorded deep baselines took about 1 hour.

## Data

Recordings are **not in git** and are never committed. Copy the hand-gesture dataset (about 18 GB, with its `meta` check file) from the old PC by drive. It holds participant recordings, so do not upload it to a public or shared place.

## Setup and reproduce

```bash
git clone https://github.com/GiorgosPapado/vr-gesture-recognition.git
cd vr-gesture-recognition && git checkout training-handover
python -m venv .venv
.venv/Scripts/python -m pip install numpy scikit-learn pytest torch
export VRG_V2_RECORDINGS_ROOT=<recordings folder>
export VRG_V2_CHECK_FILE=<check json from meta/>
python -m dataset_v2.build_manifest
python -m dataset_v2.splits
python -m dataset_v2.loader --out <outside-repo>/vrgestures_v2.npz --workers 4
python -m dataset_v2.baselines --npz <outside-repo>/vrgestures_v2.npz
python -m dataset_v2.deep_baseline --npz <outside-repo>/vrgestures_v2.npz --seeds 0 1 2 --epochs 60
```

Run `git diff` after `build_manifest` and `splits`: `manifest.csv` and `splits.csv` should be unchanged. If they changed, the data copy or the root folder is wrong.

## Toward a final model (not done)

1. Improve on the baselines using train and validation only (augmentation, tuning, ROCKET or other classical classifiers from `training/research-report.md`). The test split was already scored by the baselines, so say so with any new test number.
2. Add saving and ONNX export to the training script (`deep_baseline.py` is a benchmark), with a model card and a row in `MODELS.md`.
3. Check the export against the client preprocessing: Unity, the bridge and WebXR do not preprocess identically (`parity/`).

Participant independence cannot be guaranteed: recordings carry no participant id.
