import assert from "node:assert/strict";
import { test } from "node:test";
import { readFileSync } from "node:fs";
import * as THREE from "three";
import { GLTFLoader } from "three/examples/jsm/loaders/GLTFLoader.js";
import { formatFaceShare, readAnatomy, summarizePrior } from "../src/core/anatomy.ts";
import { BODY_SPEC, buildSkin } from "../src/core/body.ts";
import { bindArtwork, MAX_REPLAY_BYTES, parseReplay, poseArtwork, replayTissuePrior } from "../src/core/pose-replay.ts";
import { buildDecal } from "../src/core/decal.ts";

const file = JSON.parse(readFileSync(new URL("../../../config/inkmap/examples/forearm-placement-v7.json", import.meta.url), "utf8"));
const gap = { time_ms: 0, state: "gap" };
function read(frames: unknown[], body = file.body) {
  return parseReplay(JSON.stringify({ schema: "inkmap-pose-replay/1", body, frames }));
}
const encode = (a: Uint16Array | Float32Array) => Buffer.from(a.buffer).toString("base64");

test("the replay uses the same clipped artwork corners at corresponding catalogue face addresses", async () => {
  const glb = readFileSync(new URL(`../public/${BODY_SPEC.path}`, import.meta.url));
  const rest = buildSkin((await new GLTFLoader().parseAsync(Uint8Array.from(glb).buffer, "")).scene).geometry;
  const placement = file.placements[0];
  const params = { anchor: placement.anchor, rotationRad: placement.rotation_rad, sizeMm: placement.size_mm };
  const patch = bindArtwork(rest, params);
  const pose = rest.clone().applyMatrix4(new THREE.Matrix4().makeRotationX(1.2)).translate(0.4, -0.1, 0.2);
  const expected = buildDecal(rest, pose, params);
  const xyz = pose.getAttribute("position").array;
  const replay = (ids: number[]) => read([{ state: "measured", time_ms: 0, lost_joints: [], roll: { LeftForeArm: "model-start" },
    faces: encode(Uint16Array.from(ids)), xyz: encode(Float32Array.from(ids.flatMap(id => Array.from(xyz.slice(id * 9, id * 9 + 9))))) }])[0];
  const ids = [...patch.chartFaces].sort((a, b) => a - b);
  const art = poseArtwork(patch, replay(ids));
  assert.equal(art.missingPath, "");
  assert.deepEqual(art.uvs, [...expected.geometry.getAttribute("uv").array]);
  const positions = expected.geometry.getAttribute("position").array;
  assert.equal(art.positions.length, positions.length);
  assert.ok(art.positions.every((value, i) => Math.abs(value - positions[i]) < 2e-7));
  const partial = poseArtwork(patch, replay([placement.anchor.face]));
  assert.deepEqual(partial.supportedFaces, [placement.anchor.face]);
  assert.ok(partial.positions.length > 0 && partial.positions.length < positions.length && partial.missingPath.length > 0);
  const missing = poseArtwork(patch, read([gap])[0]);
  assert.deepEqual(missing.positions, []);
  assert.equal(missing.missingPath.split("M").length - 1, patch.triangleFaces.length);
});

test("damaged or mixed-address tracks refuse before playback", () => {
  assert.throws(() => read([gap], { ...file.body, topology_sha256: "other" }), /canonical/);
  assert.throws(() => read([gap, gap]), /time order/);
  assert.throws(() => parseReplay(" ".repeat(MAX_REPLAY_BYTES + 1)), /64 MiB/);
  assert.throws(() => read([null]), /^Error: Invalid pose frame\.$/);
  assert.throws(() => read([{ ...gap, faces: encode(new Uint16Array([5])) }]), /Gap frame/);
  assert.throws(() => read([{ time_ms: 0, state: "lost", faces: "", xyz: "", lost_joints: [],
    roll: { LeftForeArm: "model-start" } }]), /Lost frame/);
  const msg = { time_ms: 0, state: "measured", faces: encode(new Uint16Array([5, 9])),
    xyz: encode(new Float32Array(18)), lost_joints: [], roll: {} };
  for (const extra of [{ faces: encode(new Uint16Array([5, 5])) }, { xyz: "" },
    { state: "lost" }, { xyz: encode(new Float32Array(18).fill(Infinity)) },
    { xyz: encode(new Float32Array(18).fill(NaN)) },
    { faces: Buffer.from([1, 2, 3]).toString("base64") },
    { xyz: Buffer.from([1, 2, 3, 4, 5]).toString("base64") }])
    assert.throws(() => read([{ ...msg, ...extra }]), /^Error: Invalid sparse SOMA triangles\.$/);
});

test("corner reorder and 180-degree rotated stretched placements preserve barycentric addressing", async () => {
  const glb = readFileSync(new URL(`../public/${BODY_SPEC.path}`, import.meta.url));
  const rest = buildSkin((await new GLTFLoader().parseAsync(Uint8Array.from(glb).buffer, "")).scene).geometry;
  const placement = file.placements[0];
  const permute = (geom: THREE.BufferGeometry, order: [number, number, number]) => {
    const g = geom.clone();
    for (const name of ["position", "normal"] as const) {
      const src = g.getAttribute(name).array;
      const dst = new Float32Array(src.length);
      for (let f = 0; f < src.length / 9; f++) {
        for (let c = 0; c < 3; c++) {
          const s = 9 * f + 3 * order[c], d = 9 * f + 3 * c;
          dst[d] = src[s]; dst[d + 1] = src[s + 1]; dst[d + 2] = src[s + 2];
        }
      }
      g.setAttribute(name, new THREE.BufferAttribute(dst, 3));
    }
    return g;
  };
  for (const order of [[1, 2, 0], [0, 2, 1]] as [number, number, number][]) {
    const r = permute(rest, order);
    const b = placement.anchor.barycentric;
    const params = {
      anchor: { face: placement.anchor.face, barycentric: [b[order[0]], b[order[1]], b[order[2]]] as [number, number, number] },
      rotationRad: placement.rotation_rad + Math.PI,
      sizeMm: placement.size_mm as [number, number],
    };
    const pose = r.clone().applyMatrix4(new THREE.Matrix4().makeScale(1.12, 0.96, 1.04))
      .applyMatrix4(new THREE.Matrix4().makeRotationZ(1.1)).translate(0.3, -0.2, 0.5);
    const patch = bindArtwork(r, params);
    const expected = buildDecal(r, pose, params);
    const ids = [...patch.chartFaces].sort((a, b) => a - b);
    const xyz = pose.getAttribute("position").array;
    const frame = read([{ state: "measured", time_ms: 0, lost_joints: [], roll: { LeftForeArm: "model-start" },
      faces: encode(Uint16Array.from(ids)),
      xyz: encode(Float32Array.from(ids.flatMap(id => Array.from(xyz.slice(id * 9, id * 9 + 9))))) }])[0];
    const art = poseArtwork(patch, frame);
    const expPos = expected.geometry.getAttribute("position").array;
    assert.equal(art.positions.length, expPos.length);
    assert.ok(art.positions.every((v, i) => Math.abs(v - expPos[i]) < 2e-7));
    expected.geometry.dispose(); r.dispose(); pose.dispose();
  }
});

test("replay tissue prior stays on rest faces, excludes unsupported faces from shares, and clears on loss", async () => {
  const glb = readFileSync(new URL(`../public/${BODY_SPEC.path}`, import.meta.url));
  const rest = buildSkin((await new GLTFLoader().parseAsync(Uint8Array.from(glb).buffer, "")).scene).geometry;
  const asset = new URL("../public/bodies/anatomy/mhr-soma-v1.anatomy.", import.meta.url);
  const { payload } = JSON.parse(readFileSync(new URL(asset.href + "json"), "utf8"));
  const field = await readAnatomy(Uint8Array.from(readFileSync(new URL(asset.href + "bin"))).buffer, payload.sha256);
  const placement = file.placements[0];
  const patch = bindArtwork(rest, { anchor: placement.anchor, rotationRad: placement.rotation_rad, sizeMm: placement.size_mm });
  const ids = [...patch.chartFaces].sort((a, b) => a - b);
  const makeFrame = (geom: THREE.BufferGeometry, faces: number[]) => {
    const xyz = geom.getAttribute("position").array;
    return read([{ state: "measured", time_ms: 0, lost_joints: [], roll: { LeftForeArm: "model-start" },
      faces: encode(Uint16Array.from(faces)),
      xyz: encode(Float32Array.from(faces.flatMap(id => Array.from(xyz.slice(id * 9, id * 9 + 9))))) }])[0];
  };
  const turned = rest.clone().applyMatrix4(new THREE.Matrix4().makeRotationX(1.3)).translate(0.3, -0.2, 0.1);
  const atRest = poseArtwork(patch, makeFrame(rest, ids));
  const atTurned = poseArtwork(patch, makeFrame(turned, ids));
  const fullRest = replayTissuePrior(field, { state: "measured" }, atRest.supportedFaces, patch.chartFaces.length);
  const fullTurned = replayTissuePrior(field, { state: "measured" }, atTurned.supportedFaces, patch.chartFaces.length);
  assert.deepEqual(fullTurned, fullRest);
  assert.deepEqual(fullRest?.prior, summarizePrior(field, patch.chartFaces));
  assert.equal(fullRest?.unknownFaces, 0);

  // Partly supported mixed-tissue patch: shares sum over supported faces only; unsupported count as unknown only.
  const mixed = replayTissuePrior(field, { state: "measured" }, [7536, 11510], 4);
  assert.equal(mixed?.patchFaces, 4);
  assert.equal(mixed?.supportedFaces, 2);
  assert.equal(mixed?.unknownFaces, 2);
  assert.equal(formatFaceShare(mixed!.unknownFaces, mixed!.patchFaces), "2/4 (50%)");
  assert.equal(mixed?.prior?.total, 2);
  assert.equal(Object.values(mixed!.prior!.backing).reduce((a, b) => a + b, 0), 2);
  assert.equal(mixed?.prior?.backing.muscle, 1);
  assert.equal(mixed?.prior?.backing.tendon, 1);
  assert.equal(mixed?.prior?.backing.unmapped, 0);
  assert.equal(mixed?.prior?.unmapped, 0);

  // Measured frame with zero supported patch faces reports 100% unknown and no tissue shares.
  const none = replayTissuePrior(field, { state: "measured" }, [], patch.chartFaces.length);
  assert.deepEqual(none, { patchFaces: patch.chartFaces.length, supportedFaces: 0, unknownFaces: patch.chartFaces.length, prior: null });

  // Gap and lost frames always clear the readout, even if passed non-empty faces.
  const lost = read([{ time_ms: 0, state: "lost", faces: "", xyz: "", lost_joints: ["LeftForeArm"], roll: { LeftForeArm: "lost" } }])[0];
  assert.equal(replayTissuePrior(field, lost, poseArtwork(patch, lost).supportedFaces, patch.chartFaces.length), null);
  assert.equal(replayTissuePrior(field, read([gap])[0], atRest.supportedFaces, patch.chartFaces.length), null);
  assert.throws(() => replayTissuePrior(field, { state: "measured" }, [1, 2, 3], 2), /exceeds/);
  rest.dispose(); turned.dispose();
});
