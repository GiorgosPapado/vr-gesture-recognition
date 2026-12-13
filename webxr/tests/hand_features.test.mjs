// Run: node --test webxr/tests/   (Node >= 18; no dependencies, no real data)
import assert from "node:assert/strict";
import test from "node:test";

import { N_CHANNELS, N_STEPS, REFERENCE_QUATS } from "../hand_contract.js";
import { buildHandV1, extractHandV1, HandV1Rejected, resampleLinear } from "../hand_features.js";

const CPH = 99;
const IDENT = [0, 0, 0, 1];

function yawQ(theta) {
  return [0, Math.sin(theta / 2), 0, Math.cos(theta / 2)];
}

// T frames, one hand (default left), fixed head at (0, 1.6, 0).
function makeRec({ T = 10, sides = ["left"], hmdRot = IDENT, root = [0, 1.6, 0.4], jointRot = () => IDENT } = {}) {
  const rec = { hmd_pos: [], hmd_rot: [] };
  for (const s of ["left", "right"]) {
    rec[`${s}_rot`] = sides.includes(s) ? [] : null;
    rec[`${s}_gpos`] = sides.includes(s) ? [] : null;
  }
  for (let t = 0; t < T; t++) {
    rec.hmd_pos.push([0, 1.6, 0]);
    rec.hmd_rot.push(hmdRot);
    for (const s of sides) {
      rec[`${s}_rot`].push(Array.from({ length: 24 }, (_, j) => jointRot(t, j, s)));
      rec[`${s}_gpos`].push(root);
    }
  }
  return rec;
}

const close = (a, b, eps = 1e-9) => assert.ok(Math.abs(a - b) < eps, `${a} vs ${b}`);

test("shape, left block first, missing right hand is exactly zero", () => {
  const { features, shape, used } = extractHandV1(makeRec({ T: 30 }));
  assert.deepEqual(shape, [N_STEPS, N_CHANNELS]);
  assert.equal(features.length, N_STEPS * N_CHANNELS);
  assert.ok(features instanceof Float32Array);
  assert.deepEqual(used, ["left"]);
  for (let t = 0; t < N_STEPS; t++) {
    for (let c = CPH; c < N_CHANNELS; c++) assert.equal(features[t * N_CHANNELS + c], 0);
    // hand straight ahead of a head with identity rotation: root (0, 0, 0.4)
    close(features[t * N_CHANNELS + 96], 0);
    close(features[t * N_CHANNELS + 97], 0);
    close(features[t * N_CHANNELS + 98], 0.4);
  }
});

test("right-only hand fills the second block", () => {
  const { features } = extractHandV1(makeRec({ sides: ["right"] }));
  for (let c = 0; c < CPH; c++) assert.equal(features[c], 0);
  close(features[CPH + 98], 0.4);
});

test("root is rotated by the inverse HMD yaw only", () => {
  // head turned +90 degrees about +y; a hand 1 m along world +x is then straight ahead (+z)
  const rec = makeRec({ hmdRot: yawQ(Math.PI / 2), root: [1, 1.6, 0] });
  const { data } = buildHandV1(rec);
  close(data[96], 0);
  close(data[97], 0);
  close(data[98], 1);
});

test("head pitch and roll do not change the root", () => {
  const s = Math.sin(0.3 / 2);
  const pitched = makeRec({ hmdRot: [s, 0, 0, Math.cos(0.3 / 2)] });
  const { data } = buildHandV1(pitched);
  close(data[98], 0.4);
});

test("frame 0 is signed against the reference, later frames follow the previous frame", () => {
  const ref0 = REFERENCE_QUATS.left[0]; // (0, 1, 0, 0)
  const flipped = ref0.map((v) => -v);
  const rec = makeRec({
    T: 4,
    jointRot: (t, j) => (j === 0 ? (t % 2 === 0 ? flipped : ref0) : IDENT),
  });
  const { data } = buildHandV1(rec);
  for (let t = 0; t < 4; t++) {
    for (let k = 0; k < 4; k++) close(data[t * N_CHANNELS + k], ref0[k]); // all equal to the reference sign
  }
  // joint 1: identity frame 0, identity reference (0,0,0,1), w stays positive
  close(data[4 + 3], 1);
});

test("zero-norm quaternion becomes the identity", () => {
  const rec = makeRec({ T: 3, jointRot: (t, j) => (j === 5 ? [0, 0, 0, 0] : IDENT) });
  const { data } = buildHandV1(rec);
  close(data[5 * 4 + 3], 1);
});

test("dropout frames of the root are interpolated over the frame index", () => {
  const rec = makeRec({ T: 5 });
  rec.left_gpos = [[0, 1.6, 0.1], [0, 0, 0], [0, 0, 0], [0, 1.6, 0.4], [0, 1.6, 0.5]];
  const { data } = buildHandV1(rec);
  const z = (t) => data[t * N_CHANNELS + 98];
  close(z(0), 0.1);
  close(z(1), 0.2);
  close(z(2), 0.3);
  close(z(4), 0.5);
});

test("leading and trailing dropout hold the nearest valid frame", () => {
  const rec = makeRec({ T: 5 });
  rec.left_gpos = [[0, 0, 0], [0, 1.6, 0.2], [0, 1.6, 0.2], [0, 1.6, 0.2], [0, 0, 0]];
  const { data } = buildHandV1(rec);
  close(data[98], 0.2);
  close(data[4 * N_CHANNELS + 98], 0.2);
});

test("more than 50% invalid frames of a used hand is rejected, exactly 50% is accepted", () => {
  const bad = makeRec({ T: 4 });
  bad.left_gpos = [[0, 0, 0], [0, 0, 0], [0, 0, 0], [0, 1.6, 0.4]];
  assert.throws(() => extractHandV1(bad), HandV1Rejected);
  const half = makeRec({ T: 4 });
  half.left_gpos = [[0, 0, 0], [0, 0, 0], [0, 1.6, 0.4], [0, 1.6, 0.4]];
  assert.doesNotThrow(() => extractHandV1(half));
});

test("null poses count as invalid", () => {
  const rec = makeRec({ T: 4 });
  rec.hmd_pos = [null, null, null, [0, 1.6, 0]];
  assert.throws(() => extractHandV1(rec), HandV1Rejected);
});

test("HMD zero-norm rotation counts as dropout for the invalid fraction", () => {
  const rec = makeRec({ T: 4 });
  rec.hmd_rot = [[0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0], IDENT];
  assert.throws(() => extractHandV1(rec), HandV1Rejected);
});

test("missing HMD rotation and no hand are rejected", () => {
  const noRot = makeRec();
  noRot.hmd_rot = null;
  assert.throws(() => extractHandV1(noRot), HandV1Rejected);
  assert.throws(() => extractHandV1(makeRec({ sides: [] })), HandV1Rejected);
});

test("heading of a head looking straight up is filled from the neighbours", () => {
  // frames 1-2 look straight up (pitch -90 about x -> forward +y): no heading; frames 0 and 3 have yaw 0 and 90 deg
  const up = [-Math.SQRT1_2, 0, 0, Math.SQRT1_2];
  const rec = makeRec({ T: 4, root: [0, 1.6, 1] });
  rec.hmd_rot = [IDENT, up, up, yawQ(Math.PI / 2)];
  const { data } = buildHandV1(rec);
  // yaw filled linearly in (fx, fz): frame 0 (0, 1), frame 3 (1, 0); frames 1,2 are finite, root norm is preserved
  for (let t = 0; t < 4; t++) {
    const x = data[t * N_CHANNELS + 96];
    const z = data[t * N_CHANNELS + 98];
    assert.ok(Number.isFinite(x) && Number.isFinite(z));
    close(Math.hypot(x, z), 1, 1e-9);
  }
  close(data[98], 1); // frame 0: yaw 0, hand straight ahead
});

test("resampling is linear over the normalised index; a single frame is repeated", () => {
  const r = resampleLinear(Float64Array.from([0, 10]), 2, 1, 5);
  assert.deepEqual(Array.from(r), [0, 2.5, 5, 7.5, 10]);
  const one = resampleLinear(Float64Array.from([3]), 1, 1, 4);
  assert.deepEqual(Array.from(one), [3, 3, 3, 3]);
});

test("used quaternions are unit length after resampling, constants hold", () => {
  const { features } = extractHandV1(makeRec({ T: 37, jointRot: (t, j) => yawQ(0.01 * t + 0.1 * j) }));
  for (let t = 0; t < N_STEPS; t++) {
    for (let j = 0; j < 24; j++) {
      const o = t * N_CHANNELS + j * 4;
      close(Math.hypot(features[o], features[o + 1], features[o + 2], features[o + 3]), 1, 1e-6);
    }
  }
});
