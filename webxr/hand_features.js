// hand-v1 feature extractor (docs/contracts/hand-track-input.md). Pure JS: no WebXR, no DOM, no I/O, no globals.
// Reference implementation: dataset_v2/loader.py (recording_to_hand_v1, resample_linear, renormalise_hand_v1).
//
// Input is ALREADY in the recorder's Unity convention (left-handed, +y up, +z forward, quaternions xyzw). The WebXR
// adapter (joint mapping, Unity <-> WebXR conversion) is a separate step and is not part of this file.
//
// `rec` mirrors the Python recording dict, one entry per frame, all arrays of length T:
//   hmd_pos : [[x, y, z] | null, ...]                    HMD world position (null = no pose = invalid frame)
//   hmd_rot : [[x, y, z, w] | null, ...]                 HMD world rotation; the field itself must be present
//   left_rot / right_rot  : [ [[x,y,z,w] x 24] , ...]    24 parent-relative joint quaternions per frame, or null/absent
//   left_gpos / right_gpos: [[x, y, z] | null, ...]      hand-root world position (null = invalid frame)
// A hand is "used" iff its *_rot is present (non-null, non-empty); an unused hand gives an exactly-zero block.
// (The hand root rotation is not a hand-v1 feature and is not read.)
import {
  CHANNELS_PER_HAND, HEADING_MIN_HORIZONTAL, MAX_INVALID_FRACTION, N_CHANNELS, N_JOINTS, N_STEPS,
  REFERENCE_QUATS,
} from "./hand_contract.js";

const ROT_CHANNELS = N_JOINTS * 4; // 96; the 3 root channels follow
const NORM_EPS = 1e-12;

export class HandV1Rejected extends Error {
  constructor(message) {
    super(message);
    this.name = "HandV1Rejected";
  }
}

function vec(arr, t, n) {
  const v = arr ? arr[t] : null;
  return v == null || v.length < n ? null : v;
}

function isZero3(v) {
  return v === null || (v[0] === 0 && v[1] === 0 && v[2] === 0);
}

// Unit-normalise an xyzw quaternion into out[o..o+3] with sign w >= 0 (if w == 0 the first non-zero of x, y, z is made
// positive); a zero-norm quaternion becomes the identity. Same as canonicalise_quaternions.
function canonQuat(x, y, z, w, out, o) {
  const n = Math.hypot(x, y, z, w);
  if (n > NORM_EPS) {
    x /= n; y /= n; z /= n; w /= n;
  } else {
    x = 0; y = 0; z = 0; w = 1;
  }
  const lead = x !== 0 ? x : y !== 0 ? y : z;
  if (w < 0 || (w === 0 && lead < 0)) {
    x = -x; y = -y; z = -z; w = -w;
  }
  out[o] = x; out[o + 1] = y; out[o + 2] = z; out[o + 3] = w;
}

// cols: array of Float64Array(T) (one per channel). Rows flagged in `bad` are replaced by linear interpolation over
// the frame index from the nearest valid rows; the nearest valid row is held before the first / after the last.
function fillInvalid(cols, bad) {
  const T = bad.length;
  let any = false;
  for (let t = 0; t < T; t++) any = any || bad[t];
  if (!any) return cols;
  const prev = new Int32Array(T);
  const next = new Int32Array(T);
  let last = -1;
  for (let t = 0; t < T; t++) {
    if (!bad[t]) last = t;
    prev[t] = last;
  }
  if (last < 0) throw new HandV1Rejected("no valid frame to fill from");
  last = -1;
  for (let t = T - 1; t >= 0; t--) {
    if (!bad[t]) last = t;
    next[t] = last;
  }
  return cols.map((col) => {
    const out = Float64Array.from(col);
    for (let t = 0; t < T; t++) {
      if (!bad[t]) continue;
      const a = prev[t];
      const b = next[t];
      if (a < 0) out[t] = col[b];
      else if (b < 0) out[t] = col[a];
      else out[t] = col[a] + ((col[b] - col[a]) * (t - a)) / (b - a);
    }
    return out;
  });
}

// Per-frame HMD yaw about +y, atan2(fx, fz) of the rotated forward axis. Invalid frames and frames looking almost
// straight up/down (horizontal forward norm below HEADING_MIN_HORIZONTAL) are filled before the angle is taken.
function hmdYaw(hmdRot, hmdBad) {
  const T = hmdBad.length;
  const fx = new Float64Array(T);
  const fz = new Float64Array(T);
  const bad = new Uint8Array(T);
  const q = new Float64Array(4);
  for (let t = 0; t < T; t++) {
    const r = vec(hmdRot, t, 4);
    canonQuat(r ? r[0] : 0, r ? r[1] : 0, r ? r[2] : 0, r ? r[3] : 0, q, 0);
    const [x, y, z, w] = q;
    fx[t] = 2 * (x * z + w * y);
    fz[t] = 1 - 2 * (x * x + y * y);
    bad[t] = hmdBad[t] || Math.hypot(fx[t], fz[t]) < HEADING_MIN_HORIZONTAL ? 1 : 0;
  }
  const [gx, gz] = fillInvalid([fx, fz], bad);
  return gx.map((v, t) => Math.atan2(v, gz[t]));
}

// Causal continuity sign rule for one hand: rot is T frames of 24 xyzw; writes T x 96 into dst (row stride `stride`).
function canonicaliseHand(rot, T, ref, dst, stride) {
  for (let t = 0; t < T; t++) {
    const fr = rot[t];
    if (!fr || fr.length < N_JOINTS) throw new HandV1Rejected(`frame ${t}: expected ${N_JOINTS} joint rotations`);
    for (let j = 0; j < N_JOINTS; j++) {
      const q = fr[j];
      if (!q || q.length < 4) throw new HandV1Rejected(`frame ${t} joint ${j}: expected an xyzw quaternion`);
      const o = t * stride + j * 4;
      canonQuat(q[0], q[1], q[2], q[3], dst, o);
      // frame 0 against the fixed reference, later frames against the previous canonicalised frame; a zero dot keeps w >= 0
      let dot = 0;
      if (t === 0) {
        const r = ref[j];
        dot = dst[o] * r[0] + dst[o + 1] * r[1] + dst[o + 2] * r[2] + dst[o + 3] * r[3];
      } else {
        const p = o - stride;
        dot = dst[o] * dst[p] + dst[o + 1] * dst[p + 1] + dst[o + 2] * dst[p + 2] + dst[o + 3] * dst[p + 3];
      }
      if (dot < 0) for (let k = 0; k < 4; k++) dst[o + k] = -dst[o + k];
    }
  }
}

function handUsed(rot) {
  return Array.isArray(rot) ? rot.length > 0 : rot != null && rot.length > 0;
}

/**
 * Build the hand-v1 array at the recording's own frame count (not resampled).
 * @returns {{data: Float64Array, frames: number, used: string[]}} data is row-major (frames x 198), left block first.
 * @throws {HandV1Rejected} no HMD rotation, no used hand, > 50% invalid frames of a used hand, malformed input.
 */
export function buildHandV1(rec) {
  if (!rec || rec.hmd_rot == null) throw new HandV1Rejected("no HMD rotation");
  const T = rec.hmd_pos ? rec.hmd_pos.length : 0;
  if (T === 0) throw new HandV1Rejected("empty recording");
  if (rec.hmd_rot.length !== T) throw new HandV1Rejected("hmd_rot and hmd_pos differ in length");
  const sides = ["left", "right"];
  const used = sides.filter((s) => handUsed(rec[`${s}_rot`]));
  if (used.length === 0) throw new HandV1Rejected("no hand present");

  const hmdBad = new Uint8Array(T);
  const hmdCols = [new Float64Array(T), new Float64Array(T), new Float64Array(T)];
  for (let t = 0; t < T; t++) {
    const p = vec(rec.hmd_pos, t, 3);
    const r = vec(rec.hmd_rot, t, 4);
    const zeroRot = r === null || Math.hypot(r[0], r[1], r[2], r[3]) < NORM_EPS;
    hmdBad[t] = isZero3(p) || zeroRot ? 1 : 0;
    if (p) for (let k = 0; k < 3; k++) hmdCols[k][t] = p[k];
  }

  const out = new Float64Array(T * N_CHANNELS); // unused hand blocks stay exactly 0
  let hmdFilled = null;
  let yaw = null;
  sides.forEach((side, h) => {
    if (!used.includes(side)) return;
    const rot = rec[`${side}_rot`];
    const gpos = rec[`${side}_gpos`];
    if (rot.length !== T || !gpos || gpos.length !== T) throw new HandV1Rejected(`${side} hand: length differs from hmd_pos`);
    const rootBad = new Uint8Array(T);
    let nBad = 0;
    const rootCols = [new Float64Array(T), new Float64Array(T), new Float64Array(T)];
    for (let t = 0; t < T; t++) {
      const g = vec(gpos, t, 3);
      rootBad[t] = isZero3(g) ? 1 : 0;
      if (g) for (let k = 0; k < 3; k++) rootCols[k][t] = g[k];
      if (rootBad[t] || hmdBad[t]) nBad++;
    }
    const frac = nBad / T;
    if (frac > MAX_INVALID_FRACTION) {
      throw new HandV1Rejected(`${side} hand: ${frac.toFixed(2)} of frames invalid (> ${MAX_INVALID_FRACTION})`);
    }
    if (hmdFilled === null) {
      hmdFilled = fillInvalid(hmdCols, hmdBad);
      yaw = hmdYaw(rec.hmd_rot, hmdBad);
    }
    const root = fillInvalid(rootCols, rootBad);
    const base = h * CHANNELS_PER_HAND;
    canonicaliseHand(rot, T, REFERENCE_QUATS[side], out.subarray(base), N_CHANNELS);
    for (let t = 0; t < T; t++) {
      const dx = root[0][t] - hmdFilled[0][t];
      const dy = root[1][t] - hmdFilled[1][t];
      const dz = root[2][t] - hmdFilled[2][t];
      const c = Math.cos(yaw[t]);
      const s = Math.sin(yaw[t]);
      const o = t * N_CHANNELS + base + ROT_CHANNELS;
      out[o] = dx * c - dz * s;
      out[o + 1] = dy;
      out[o + 2] = dx * s + dz * c;
    }
  });
  return { data: out, frames: T, used };
}

/** (n x C row-major) -> (length x C) by linear interpolation over the normalised frame index; n == 1 is repeated. */
export function resampleLinear(data, n, C, length = N_STEPS) {
  if (n === 0) throw new HandV1Rejected("empty recording");
  const out = new Float64Array(length * C);
  for (let i = 0; i < length; i++) {
    const pos = length === 1 ? 0 : (i / (length - 1)) * (n - 1);
    const a = Math.min(Math.floor(pos), n - 1);
    const b = Math.min(a + 1, n - 1);
    const f = pos - a;
    for (let c = 0; c < C; c++) {
      const va = data[a * C + c];
      out[i * C + c] = f === 0 || a === b ? va : va + (data[b * C + c] - va) * f;
    }
  }
  return out;
}

// Re-normalise every quaternion of both hand blocks in place; an all-zero quaternion (absent hand) stays zero.
function renormalise(data, rows) {
  for (let r = 0; r < rows; r++) {
    for (let h = 0; h < 2; h++) {
      for (let j = 0; j < N_JOINTS; j++) {
        const o = r * N_CHANNELS + h * CHANNELS_PER_HAND + j * 4;
        const n = Math.hypot(data[o], data[o + 1], data[o + 2], data[o + 3]);
        if (n > NORM_EPS) for (let k = 0; k < 4; k++) data[o + k] /= n;
      }
    }
  }
}

/**
 * hand-v1 model input for one segmented gesture.
 * @returns {{features: Float32Array, shape: number[], frames: number, used: string[]}} features is [64, 198] row-major
 *   (the model input is [1, 64, 198]). Throws HandV1Rejected when no prediction may be made.
 */
export function extractHandV1(rec) {
  const { data, frames, used } = buildHandV1(rec);
  const x = resampleLinear(data, frames, N_CHANNELS, N_STEPS);
  renormalise(x, N_STEPS);
  return { features: Float32Array.from(x), shape: [N_STEPS, N_CHANNELS], frames, used };
}
