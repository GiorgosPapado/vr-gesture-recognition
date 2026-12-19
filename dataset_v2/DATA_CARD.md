# Data card: VRGestures v2 (draft)

Status: draft. Every number below was computed from the recordings and the author's check file on the
preparation machine with the scripts in this folder (`manifest_summary.md`, `manifest_summary.json`,
`data_stats.json`). Facts only the author knows are listed under "Not yet documented" and are intentionally not filled in.
The recordings are not part of this repository and must never be added to it: they are kept locally and
the path is given by the `VRG_V2_RECORDINGS_ROOT` environment variable or `--recordings-root`.

## Contents (from the data)

- 24 classes: 11 gestures per hand (Click, Close, Grab, Home, Infinity, OpenPalm, Push, Rotate, Point, Scroll,
  Back) for the left and the right hand, plus the two-hand gestures Teleportation and Zoom. Canonical names:
  `Left<Gesture>`, `Right<Gesture>`, `Teleportation`, `Zoom`; ids 0-10 left, 11-21 right, 22 Teleportation, 23 Zoom
  (`classes.py`).
- Recordings root: 58 session folders (`<hash> <Month> <HH> <MM>`) with 7,846 `.json` recordings, plus 24 loose
  `.json` files in the root (7,870 on disk). File names: `<Class> <n> <hash> <DD> <Month> <HH> <MM> <k>.json`.
  No basename occurs twice.
- The author's check file has 7,460 entries (7,219 true, 241 false); 7,423 on-disk files are covered, 447 are not
  (320 + 124 of them are the two whole sessions `af2c212 October 09 43` and `3f8f813 October 10 42`), 37 entries
  point to files that are not on disk.
- Date range of the included recordings, recomputed from `manifest.csv` (included rows) using the file-name fields
  `<DD> <Month> <HH> <MM>`: September 28 09:55 to October 11 14:57 (the year is not encoded; 2,297 files from
  September, 4,861 from October; the 24 loose root files carry no date, so 7,158 of the 7,182 included files are
  dated). The session-folder names are not used for dates: in `<hash> <Month> <HH> <MM>` the two numbers are an
  hour and minute (e.g. a folder `... October 16 42` holds files dated `07 October 16 57`), not a day, so folder
  names such as "October 12/15/16" do not contradict the range. The month in every folder name equals the month in
  its file names (0 mismatches).
- File sizes: on disk 15.2 GB in total (7,870 files), median 1.67 MB, mean 1.93 MB, max 12.1 MB; exported set (7,180 files) 14.1 GB.

## Cleaning rules (author's decisions)

| rule | result |
|---|---|
| check value `false` -> excluded (`flagged_false`) | 241 |
| not in check file -> excluded until verified (`unchecked`) | 447 |
| check entry without a file (`not_found_on_disk`, listed only) | 37 |
| **included in the manifest** (true, on disk, not excluded; includes the 24 loose root files) | **7,182** |
| of which in the 24-class vocabulary (exported to npz, splits, baselines) | **7,180** |

Author's decision: the 24 loose `.json` files in the root (all `true` in the check file) are part of the dataset;
they form the pseudo-session `(root)`. 7,182 = 7,219 true - 37 missing, as expected. The 24 loose files are
`LeftBack.json` ... `RightScroll.json` (22, mapped to the canonical classes; there is no loose `Teleportation.json` / `Zoom.json` any more) plus `LeftOK.json` and `RightOK.json`:
**included in the manifest, outside the 24-class vocabulary**. Author statement (not independently verified):
`LeftOK.json` / `RightOK.json` are thumbs-up gestures (left hand / right hand). (`class_in_vocabulary`
= False, `class_id` -1; their `class_name` inside the file is `GestureAnimation`, which does not match the intended meaning; this inconsistency is kept as documented; each has one hand, 158 and 135
frames). They are not in the npz, splits or baselines.

Two former loose files, `Teleportation.json` and `Zoom.json`, contained `class_name` "LeftInfinity", so their content did
not agree with their file names. Author statement (not independently verified): they were mislabelled and the author
removed them from the source folders. They are no longer on disk; the check file still lists them, so they appear
as `not_found_on_disk`. All numbers in this card were regenerated after their removal.

[Stale counts: made with the old check file in which the 24 root files were `true`; with the Zenodo check file they are
`false`, so 7,158 files are included, and `(root)` is dropped from the splits.] Included in the vocabulary per hand:
right 3,678, left 3,059, both 443; 57 groups contribute (56 session folders + `(root)`; the two fully unchecked sessions do not). Per class and per session: see `manifest_summary.md`.

Class-name anomalies: the check file and the root contain 50 distinct leading name tokens instead of 24. The 24
canonical tokens occur in the session files without any variant. The other 26 tokens are the loose root file names in the check file
(24 map to a canonical class from the `X.json` form, of which 22 are on disk; `LeftOK.json` / `RightOK.json` are unmapped). No case
differences or alternative spellings occur in session files; the mapping table in `classes.py` nevertheless
accepts case and separator variants explicitly. For all included in-vocabulary recordings the `class_name` stored inside the JSON equals the manifest class (7,180 of 7,180 match, checked by reading every included in-vocabulary file).

## Recording format (from the data)

Top-level keys `frameData`, `class_name`, `class_ID`. `frameData` has `left_hand` / `right_hand` (list of frames,
each with 24 joints: `pos` x,y,z and `rotation` quaternion x,y,z,w, hand-local, joint 0 = (0,0,0)),
`left_hand_global` / `right_hand_global` and `hmd` (`pos`, `rotation`, one pose per frame), and `timestamps` (seconds,
one per frame). A hand not used in a gesture is an empty list. In the 300-recording sample: left-hand gestures
have only the left hand (131), right-hand gestures only the right (155), Teleportation/Zoom both (14). `class_ID` in
the files uses a per-hand numbering (e.g. LeftClick 9 vs RightClick 11); use the manifest `class_id`.

Random sample of 300 in-vocabulary included recordings (seed 0):

| statistic | min | median | mean | p95 | max |
|---|---|---|---|---|---|
| frames | 61 | 150.0 | 176.8 | 336.1 | 551 |
| duration (s) | 1.0 | 3.1 | 3.2 | 5.7 | 8.0 |
| frame rate (Hz) | 24.0 | 63.7 | 56.1 | 71.6 | 71.8 |

The frame rate is far from constant across recordings (p5 36 Hz); resampling to a fixed length ignores real time.

Full-data audit (all 7,158 usable recordings; `docs/contracts/v2-schema-audit.md`): T 37 to 721 frames (0.65 to 10 s), median about 69 Hz. The per-joint `pos` is one constant bind-pose table (identical in every frame), so the gesture lives in the joint rotations and the hand-root trajectory. Model input contracts built from this: [`docs/contracts/`](../docs/contracts/README.md). The sample table above is older and narrower than the full-data ranges.

## Splits and baselines

Participant ids are not in the files, and no session-to-participant mapping is available: the author states that if
it is not in the source folders it no longer exists, and a read-only search of the source folders found none.
**Current split (date-grouped, regenerated; supersedes the session-grouped text below).** `splits.py` now groups by
recording DATE (`<Month> <DD>`, parsed from the recording file name; the session-folder numbers are hour/minute, not a
day), 70/15/15 of dates, seeded, with a deterministic seed scan (seed, grouping key `date` and the note that participant
independence is NOT claimed are in `splits_report.json`). The `(root)` loose files are dropped from the splits. The
old test split was already scored and is spent: the new assignment is a fresh cut and shares nothing with it. Exact
duplicates (sha256, `manifest.csv` column `sha256`) are reported in `manifest_summary.*`; the split fails if one spans
train and test. The `class_ID` inside the files is NOT the global id of `classes.py` (it is a fixed per-name legacy
id, e.g. LeftClick=9, and not unique across hands). Files whose own `class_name` differs from the file-name class, or
whose `class_ID` differs from the majority id for that name, are excluded (`class_name_mismatch` /
`class_id_mismatch`) in the manifest and in the loader (column `file_class_id`). Numbers in `BASELINES.md` below predate this split and
must be re-run.

Current split facts: train 6 dates / 5,143 recordings, val 2 dates / 1,086, test 2 dates / 929 (seed 19). The test set
is only 2 dates, so test metrics have high variance. Participant independence is not claimed (results may be optimistic
for unseen people). Duplicate detection is exact sha256 only (0 exact-duplicate groups found); near-duplicates are not
detected. Only an exact duplicate spanning train and test blocks the split; train/val or val/test crossings are only
listed in `splits_report.json`. The label-mismatch count (`class_name_mismatch`, `class_id_mismatch`,
`unreadable_or_unlabelled`) is 0 on the real data.

**STALE (pre-date-split), do not rely on it:** the previous session-grouped split put the whole `(root)` pseudo-session
in test, and `BASELINES.md` / `baselines_results.json` / `deep_baseline_results.json` and their session-cluster
bootstrap over 9 test sessions were computed on it. They must be re-run on the date split before any comparison.

## Data, licence and attribution

The recordings are not in this repository. They are the VRGestures dataset (Zenodo, DOI 10.5281/zenodo.8027807, CC BY 4.0) by Papadopoulos, Doumanoglou and Zarpalas, EU INFINITY project (grant 883293). Files in this repo derived from the data (`manifest.csv`, `splits.csv`, `manifest_summary.*`, `splits_report.json`, results) carry that attribution under CC BY 4.0 as applicable; parity fixtures are synthetic. Code is MIT (see `LICENSE`). The `hand-v1-gru-r1` weights are derived from the CC BY data; their licence is to be stated with the release. Participant consent: see the author statement below and the dataset authors' paper. Cite the paper and dataset as in the README.

## Not yet documented

- device / headset used.
- hand-tracking SDK and version (the joint layout has 24 joints per hand).
- capture protocol (environment, posture, repetitions per session, recording trigger).
- number of participants (the session-to-participant mapping is not available, see Splits).
- Consent: author statement (not independently verified): participants gave consent for their gestures to be used.
  Exact consent/ethics wording and any approval ids.
- instructions given to participants.
- how the JSON v2 files relate to the .bin files described in the paper (owner states the JSON set is the Zenodo CC BY 4.0 release; the file-level mapping is not documented).
- year of the recordings and meaning of the check-file procedure (who/how recordings were verified).

## From the CGI 2023 paper (about v1; NOT verified for this JSON v2 set)

Source: Papadopoulos, Doumanoglou, Zarpalas, CGI 2023 (LNCS); dataset DOI 10.5281/zenodo.8027807. These facts
describe the published v1 and were supplied by the coordinator; none of them is checked against the v2 files. The v2
items under "Not yet documented" stay open until the author confirms what applies to v2.

- Device Meta Quest 2; Unity3D (left-handed coordinate system). Two Unity recording apps: controller app (SteamVR SDK)
  and hand app (Meta Oculus Integration + Voice SDK: a spoken predefined word starts and another stops recording; a
  voice command can erase a recording).
- Hand skeleton: 24 joints per hand (Oculus SDK); positions and orientation quaternions per joint, per hand as a
  whole and for the HMD, plus per-frame timestamps. One-handed recordings leave the other hand's array empty.
  v1 is stored as .bin files holding numpy arrays. Left-hand gestures mirror right-hand gestures.
- Participants were asked to repeat each gesture slightly differently. Recordings were reviewed with animation tools
  and only those not resembling the target gesture were removed (momentary HMD tracking loss was kept).
- v1 hand set: 34 subjects (25 right-handed, 9 left-handed), 11 one-handed gestures per hand + 2 two-handed;
  averages 307 samples/gesture right, 226 left, 266 both-handed. v1 controller set: 16 subjects (12 right, 4 left),
  15 classes, about 570 samples/class right-handed and about 120 left; anonymous sampling (not matchable to subjects).
  The hand set stored a subject id.
- Participants: computer-science related, age 25-40, little or no previous VR hand-tracking experience; "All
  participants were informed of the procedures and signed an informed consent form". Funding: H2020 EC project
  INFINITY, grant 883293.
- Paper benchmark (sktime Catch22, IndividualTDE, KNeighborsTimeSeries, Rocket; interpolation to 180 timestamps;
  translation invariance by subtracting frame 0; 70/30 split with 5-fold CV): on the 5-gesture right-hand subset
  accuracy Catch22 0.753, Rocket 0.692, IndividualTDE 0.559, KNN 0.368. That subset is Infinity, Scroll, Back, Grab,
  Point; it can be selected from the v2 manifest for a rough comparison, but protocols differ (date-grouped
  split here, different features and classifiers), so numbers are not directly comparable. The paper's controller
  benchmark (same four classifiers, controller data) reports on 5 classes accuracy 0.995-0.997 for Catch22, KNN and
  Rocket and 0.899 for IndividualTDE, and on 10 classes 0.992-0.994 and 0.862 for TDE. The hand benchmark used
  positions only (hand root and 24 joint positions, frame 0 subtracted) and no orientations. The v2 files contain
  no controller data (see docs/contracts/v2-schema-audit.md), so the controller numbers cannot be reproduced here.
  A rough re-run of the hand benchmark on this repo's data, with the protocol effect made explicit, is in
  `docs/evaluation/paper-comparison.md` (`dataset_v2/paper_comparison.py`, an experiment module, not a baseline
  option of the default pipeline).

### Subject / participant field in the v2 JSON files

Checked a random sample of 500 included recordings: top-level keys are always `class_ID`, `class_name`, `frameData`;
`frameData` keys always `hmd`, `left_hand`, `left_hand_global`, `right_hand`, `right_hand_global`, `timestamps`; hand
frames only `pos` and `rotation`. No subject / participant field was found (not every file was parsed, but the schema
was uniform in the sample). Participant-wise splits are therefore not possible from the files; the 7-character hash
in the session folder name and the 5-character token in each file name are not documented as subject ids
(no mapping from session hash to participant is available; see Splits).
