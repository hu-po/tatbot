import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import {
  BODY_SPEC,
  MODEL_SPEC_ID,
  MODEL_SPEC_SHA256,
  REFERENCE_IDENTITY_SHA256,
  REST_ASSET_SHA256,
  REST_SURFACE_SHA256,
  TOPOLOGY_SHA256,
} from "../src/core/body.ts";
import { validatePlacementFile, SCHEMA_VERSION } from "../src/core/schema.ts";

const schema = JSON.parse(readFileSync(new URL("../../../config/inkmap/placement.schema.json", import.meta.url), "utf8"));

const good = {
  schema_version: 7,
  units: { length: "m", tattoo_size: "mm", up: "+z" },
  body: {
    model_spec_id: MODEL_SPEC_ID,
    model_spec_sha256: MODEL_SPEC_SHA256,
    identity_sha256: REFERENCE_IDENTITY_SHA256,
    topology_sha256: TOPOLOGY_SHA256,
    rest_surface_sha256: REST_SURFACE_SHA256,
    asset_path: BODY_SPEC.path,
    asset_sha256: REST_ASSET_SHA256,
  },
  placements: [
    { id: "p-1", design_id: "anchor", anchor: { face: 12, barycentric: [0.2, 0.5, 0.3] }, rotation_rad: 0.1, size_mm: [50, 60], mirror: false },
  ],
};

test("the in-app validator and JSON Schema agree on placement v7", () => {
  assert.equal(schema.properties.schema_version.const, SCHEMA_VERSION);
  assert.equal(schema.properties.body.properties.model_spec_id.const, MODEL_SPEC_ID);
});

test("a well-formed v7 file validates", () => {
  assert.doesNotThrow(() => validatePlacementFile(structuredClone(good)));
});

test("two copies of the same art need distinct placement IDs to edit them independently", () => {
  const first = good.placements[0];
  const second = { ...first, mirror: true };
  assert.throws(() => validatePlacementFile({ ...good, placements: [first, second] }), /duplicate placement id/i);
  assert.doesNotThrow(() => validatePlacementFile({ ...good, placements: [first, { ...second, id: "p-2" }] }));
});

test("a placement with an empty ID cannot be selected or saved", () => {
  const placement = { ...good.placements[0], id: "" };
  assert.throws(() => validatePlacementFile({ ...good, placements: [placement] }), /id/i);
});

test("placement imports respect the same 100-placement limit as project recovery", () => {
  const placements = Array.from({ length: 101 }, (_, i) => ({ ...good.placements[0], id: `p-${i}` }));
  assert.doesNotThrow(() => validatePlacementFile({ ...good, placements: placements.slice(0, 100) }));
  assert.throws(() => validatePlacementFile({ ...good, placements }), /100 placements/);
});

test("old schemas, old models, and malformed geometry fail closed", () => {
  const bad = (mutate: (file: any) => void, pattern: RegExp) => {
    const file = structuredClone(good) as any;
    mutate(file);
    assert.throws(() => validatePlacementFile(file), pattern);
  };
  bad((file) => { file.schema_version = 6; }, /unsupported schema\/model/);
  bad((file) => { file.body.model_spec_id = "legacy-body"; }, /unsupported schema\/model/);
  bad((file) => { file.body.identity_sha256 = "0".repeat(64); }, /unsupported schema\/model/);
  bad((file) => { file.body.rest_surface_sha256 = "0".repeat(64); }, /unsupported schema\/model/);
  bad((file) => { delete file.body.topology_sha256; }, /body binding fields/);
  bad((file) => { file.body.asset_sha256 = "nope"; }, /unsupported schema\/model/);
  bad((file) => { file.placements[0].anchor.barycentric = [0.5, 0.5, 0.5]; }, /sum to 1/);
  bad((file) => { file.placements[0].anchor.face = -1; }, /face/);
  bad((file) => { file.placements[0].size_mm = [0, 10]; }, /size_mm/);
  bad((file) => { file.placements[0].size_mm = [Infinity, 10]; }, /size_mm/);
  bad((file) => { file.placements[0].design_id = ""; }, /design_id/);
  bad((file) => { file.placements = [null]; }, /placement file:/);
  bad((file) => { file.placements[0].site = null; }, /placement file:.*site/);
  bad((file) => { file.placements[0].language = null; }, /placement file:.*language/);
  bad((file) => { delete file.placements[0].mirror; }, /mirror/);
});

test("embedded designs are source art, not stroke artwork", () => {
  const file = JSON.parse(readFileSync(new URL("../../../config/inkmap/examples/forearm-placement-v7.json", import.meta.url), "utf8"));
  assert.doesNotThrow(() => validatePlacementFile(file));
  file.designs.ring.program = {};
  assert.throws(() => validatePlacementFile(file), /missing or unknown fields/);
  delete file.designs.ring.program;
  file.designs.ring.schema = "tatbot.inkmap-artwork/2";
  assert.throws(() => validatePlacementFile(file), /source art/);
});

test("every top-level and placement field required by JSON Schema is emitted", () => {
  const required = (value: any) => value.required as string[];
  assert.deepEqual(required(schema).sort(), Object.keys(good).sort());
  assert.deepEqual(required(schema.properties.placements.items).sort(), Object.keys(good.placements[0]).sort());
});
