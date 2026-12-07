import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import { test } from "node:test";
import { BufferAttribute, BufferGeometry } from "three";
import {
  fieldSize, formatFaceShare, placementAnatomy, readAnatomy, summarizePrior, validateAnatomyManifest,
  type AnatomyField,
} from "../src/core/anatomy.ts";
import { sha256Hex } from "../src/core/sha256.ts";
import { buildSkinOverlay, disposeSkinOverlay } from "../src/core/body.ts";
import { buildTissueLayers, disposeTissueLayers } from "../src/core/tissue-overlay.ts";

test("bone and cutaneous nerve confidence stay independent, including where both are flagged", async () => {
  const asset = new URL("../public/bodies/anatomy/mhr-soma-v1.anatomy.", import.meta.url);
  const { payload } = JSON.parse(await readFile(new URL(asset.href + "json"), "utf8"));
  const bytes = Uint8Array.from(await readFile(new URL(asset.href + "bin"))).buffer;
  const field = await readAnatomy(bytes, payload.sha256);
  assert.deepEqual(field(7536), { mapped: true, backing: "muscle", rayMm: null, nearestMm: 23.4,
    boneLowConfidence: true, nerveDistanceMm: 14.4, insideCorridor: true });
  const report = summarizePrior(field, [7536, 11510, 31179, 24745]);
  assert.equal(report.boneLow, 2);
  assert.equal(report.corridor, 2);
  assert.equal(report.eitherLow, 3);
  assert.equal(report.unmapped, 1);
  assert.equal(report.nerveMapped, 3);
  assert.deepEqual(report.ray, { min: 2, median: 2, count: 1 });
  assert.deepEqual(report.nearest, { min: 1.9, median: 23.4, count: 3 });
});

test("a minority of unmapped or low-confidence faces cannot round away", () => {
  assert.equal(formatFaceShare(1, 500), "1/500 (<1%)");
  assert.equal(formatFaceShare(499, 500), "499/500 (>99%)");
  assert.equal(formatFaceShare(0, 500), "0/500 (0%)");
  assert.equal(formatFaceShare(500, 500), "500/500 (100%)");
  assert.equal(formatFaceShare(0, 0), "0/0 (0%)");
});

test("unmapped faces and reserved nerve sentinels never read as zero or valid numbers", async () => {
  const bytes = new ArrayBuffer(fieldSize);
  const view = new DataView(bytes);
  // Face 0: unmapped (bit 0 clear) even if raw words hold zeros and other flag bits.
  view.setUint16(0, 0, true);
  view.setUint16(2, 0, true);
  view.setUint8(6, 3);
  view.setUint8(7, 2 | 4 | 16 | 128);
  view.setUint16(8, 0x8000, true);
  // Face 1: mapped with VALID_NERVE set, but reserved 15-bit nerve sentinel 0x7fff.
  view.setUint16(10, 0xffff, true);
  view.setUint16(12, 120, true);
  view.setUint8(16, 3);
  view.setUint8(17, 1 | 4 | 128);
  view.setUint16(18, 0x7fff, true);
  const field = await readAnatomy(bytes, await sha256Hex(bytes));
  assert.deepEqual(field(0), {
    mapped: false, backing: "unmapped", rayMm: null, nearestMm: null,
    boneLowConfidence: false, nerveDistanceMm: null, insideCorridor: false,
  });
  assert.deepEqual(field(1), {
    mapped: true, backing: "muscle", rayMm: null, nearestMm: 12,
    boneLowConfidence: false, nerveDistanceMm: null, insideCorridor: false,
  });
});

test("anatomy manifest validation checks all body bindings and payload format invariants", async () => {
  const asset = new URL("../public/bodies/anatomy/mhr-soma-v1.anatomy.json", import.meta.url);
  const base = JSON.parse(await readFile(asset, "utf8"));
  assert.equal(validateAnatomyManifest(base), base.payload.sha256);
  for (const mutate of [
    (m: any) => { m.body.model_spec_id = "other-body"; },
    (m: any) => { m.body.model_spec_sha256 = "0".repeat(64); },
    (m: any) => { m.body.asset_sha256 = "0".repeat(64); },
    (m: any) => { m.payload.endian = "big"; },
    (m: any) => { m.payload.face_count = 1; },
    (m: any) => { m.payload.sentinel = 0; },
    (m: any) => { m.payload.sha256 = "not-a-digest"; },
  ]) {
    const copy = structuredClone(base);
    mutate(copy);
    assert.throws(() => validateAnatomyManifest(copy), /does not match the reference body/);
  }
});

test("hung anatomy fetches cancel on close, time out if left open, and retry cleanly", async () => {
  const asset = new URL("../public/bodies/anatomy/mhr-soma-v1.anatomy.", import.meta.url);
  const manifestText = await readFile(new URL(asset.href + "json"), "utf8");
  const binBuf = Uint8Array.from(await readFile(new URL(asset.href + "bin"))).buffer;
  const origFetch = globalThis.fetch;
  let calls = 0;
  try {
    globalThis.fetch = (() => { calls++; return new Promise(() => {}); }) as typeof fetch;
    // Abort on panel close cancels the hung load and clears pending state.
    const ac = new AbortController();
    const cancelled = placementAnatomy(ac.signal, 5_000);
    ac.abort();
    await assert.rejects(cancelled, /cancelled/);
    // Leaving a hung load open rejects once timeout elapses.
    await assert.rejects(placementAnatomy(undefined, 25), /timed out/);
    // Subsequent open after recovery loads and caches the field.
    calls = 0;
    globalThis.fetch = (async (input: string | URL | Request) => {
      calls++;
      const url = String(input);
      if (url.endsWith(".json")) return new Response(manifestText, { status: 200 });
      return new Response(binBuf, { status: 200 });
    }) as typeof fetch;
    const field = await placementAnatomy();
    assert.equal(calls, 2);
    assert.equal(field(7536).backing, "muscle");
    assert.equal(await placementAnatomy(), field);
    assert.equal(calls, 2);
  } finally {
    globalThis.fetch = origFetch;
  }
});

test("disposing tissue overlay releases only overlay attributes, not borrowed skin buffers", () => {
  const skin = new BufferGeometry();
  const position = new BufferAttribute(new Float32Array([
    0, 0, 0, 1, 0, 0, 0, 1, 0,
    1, 0, 0, 1, 1, 0, 0, 1, 0,
  ]), 3);
  const normal = new BufferAttribute(new Float32Array([
    0, 0, 1, 0, 0, 1, 0, 0, 1,
    0, 0, 1, 0, 0, 1, 0, 0, 1,
  ]), 3);
  const somaVertex = new BufferAttribute(new Uint32Array([0, 1, 2, 1, 3, 2]), 1);
  skin.setAttribute("position", position);
  skin.setAttribute("normal", normal);
  skin.setAttribute("_soma_vertex", somaVertex);
  const field: AnatomyField = () => ({
    mapped: true, backing: "muscle", rayMm: 20, nearestMm: 18,
    boneLowConfidence: false, nerveDistanceMm: 5, insideCorridor: true,
  });
  const layers = buildTissueLayers(skin, field);
  // Two triangles sharing diagonal (1,2) have 4 outer boundary edges -> 8 vertices.
  assert.equal(layers.outline.getAttribute("position").count, 8);
  const disposedSurfaceAttributes: unknown[] = [];
  let outlineDisposed = false;
  layers.surface.addEventListener("dispose", () => {
    disposedSurfaceAttributes.push(...Object.values(layers.surface.attributes));
  });
  layers.outline.addEventListener("dispose", () => { outlineDisposed = true; });
  disposeTissueLayers(layers);
  assert.equal(outlineDisposed, true);
  assert.equal(disposedSurfaceAttributes.length, 1);
  assert.ok(!disposedSurfaceAttributes.includes(position));
  assert.ok(!disposedSurfaceAttributes.includes(normal));
  assert.equal(skin.getAttribute("position"), position);
  assert.equal(skin.getAttribute("normal"), normal);
});

test("disposeSkinOverlay detaches borrowed skin attributes before releasing overlay color", () => {
  const skin = new BufferGeometry();
  const position = new BufferAttribute(new Float32Array([0, 0, 0, 1, 0, 0, 0, 1, 0]), 3);
  const normal = new BufferAttribute(new Float32Array([0, 0, 1, 0, 0, 1, 0, 0, 1]), 3);
  skin.setAttribute("position", position);
  skin.setAttribute("normal", normal);
  const overlay = buildSkinOverlay(skin, new Float32Array([1, 0, 0, 1, 0, 0, 1, 0, 0]));
  assert.equal(overlay.getAttribute("position"), position);
  assert.equal(overlay.getAttribute("normal"), normal);
  const disposedAttributes: unknown[] = [];
  overlay.addEventListener("dispose", () => {
    disposedAttributes.push(...Object.values(overlay.attributes));
  });
  disposeSkinOverlay(overlay);
  assert.equal(disposedAttributes.length, 1);
  assert.ok(!disposedAttributes.includes(position));
  assert.ok(!disposedAttributes.includes(normal));
  assert.equal(skin.getAttribute("position"), position);
  assert.equal(skin.getAttribute("normal"), normal);
});
