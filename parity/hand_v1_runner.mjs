// Runs webxr/hand_features.js (buildHandV1, extractHandV1) under Node, unchanged, and prints one JSON line per case.
// Usage:
//   node parity/hand_v1_runner.mjs fixture parity/fixtures/hand_v1.json
//   node parity/hand_v1_runner.mjs recordings <list.txt>   (list.txt: one recorder-format JSON path per line)
// Output line: {"name", "rejected": msg} or {"name", "frames", "used", "unresampled": [T*198], "features": [64*198]}
// (float64 values print with exact round-trip; features are the float32 model input widened to float64).
// The "recordings" mode reads the real VRGestures v2 schema directly (same fields as dataset_v2/loader.py read_recording);
// it is only used by the env-gated test and nothing from it is written anywhere.
import fs from "node:fs";

import { buildHandV1, extractHandV1, HandV1Rejected } from "../webxr/hand_features.js";

function run(name, rec) {
  try {
    const { data, frames, used } = buildHandV1(rec);
    const { features } = extractHandV1(rec);
    return { name, frames, used, unresampled: Array.from(data), features: Array.from(features) };
  } catch (e) {
    if (e instanceof HandV1Rejected) return { name, rejected: e.message };
    throw e;
  }
}

function xyz(list, keys) {
  return list.map((p) => Array.from(keys, (k) => p[k]));
}

function fromRecorder(path) {
  const fd = JSON.parse(fs.readFileSync(path, "utf8")).frameData;
  const rec = {
    hmd_pos: fd.hmd.pos && fd.hmd.pos.length ? xyz(fd.hmd.pos, "xyz") : null,
    hmd_rot: fd.hmd.rotation && fd.hmd.rotation.length ? xyz(fd.hmd.rotation, "xyzw") : null,
  };
  if (rec.hmd_pos === null) rec.hmd_pos = fd.timestamps.map(() => [0, 0, 0]);
  for (const side of ["left", "right"]) {
    const frames = fd[`${side}_hand`];
    if (!frames || frames.length === 0) {
      rec[`${side}_rot`] = null;
      rec[`${side}_gpos`] = null;
      continue;
    }
    rec[`${side}_rot`] = frames.map((fr) => xyz(fr.rotation, "xyzw"));
    rec[`${side}_gpos`] = xyz(fd[`${side}_hand_global`].pos, "xyz");
  }
  return rec;
}

const [mode, file] = process.argv.slice(2);
const lines = [];
if (mode === "fixture") {
  for (const c of JSON.parse(fs.readFileSync(file, "utf8")).cases) lines.push(JSON.stringify(run(c.name, c.rec)));
} else if (mode === "recordings") {
  const paths = fs.readFileSync(file, "utf8").split(/\r?\n/).filter(Boolean);
  paths.forEach((p, i) => lines.push(JSON.stringify(run(String(i), fromRecorder(p)))));
} else {
  console.error("usage: hand_v1_runner.mjs fixture|recordings <file>");
  process.exit(2);
}
process.stdout.write(lines.join("\n") + "\n");
