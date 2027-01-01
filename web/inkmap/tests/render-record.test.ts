import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";
import Ajv2020 from "ajv/dist/2020.js";
import { canonicalDigest } from "../src/core/human-representation/schema.ts";
import { validateRender, type InkmapRender } from "../src/core/render-record.ts";

const read = (path: string) => JSON.parse(readFileSync(new URL(path, import.meta.url), "utf8"));
// Written by tatbot_contracts.art.make_render, which scripts/tests/test_art_brief.py reads back: the two readers agree.
const fixture = read("fixtures/render.json") as InkmapRender;
const resealed = async (change: (render: InkmapRender) => void) => {
  const render = structuredClone(fixture);
  change(render);
  render.content_sha256 = await canonicalDigest(render);
  return render;
};

test("a render from the pipeline holds together, against its schema too", async () => {
  assert.deepEqual(await validateRender(fixture), fixture);
  assert.ok(new Ajv2020({ strict: false }).compile(read("../../../config/inkmap/render.schema.json"))(fixture));
});

test("a changed, short or foreign record is refused", async () => {
  await assert.rejects(validateRender({ ...fixture, width_mm: 7 }), /content digest differs/);
  await assert.rejects(validateRender({ schema: "tatbot.inkmap-brief/1" }), /not a robot render/);
  await assert.rejects(validateRender(await resealed((r) => { r.image.sha256 = "0".repeat(64); })), /differ from their digest/);
  await assert.rejects(validateRender(await resealed((r) => { r.image.width_px = 61; })), /size differs/);
  await assert.rejects(validateRender(await resealed((r) => { (r as unknown as { strokes: [] }).strokes = []; })), /unknown fields/);
});
