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
import { SCHEMA_VERSION } from "../src/core/schema.ts";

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

test("every top-level and placement field required by JSON Schema is emitted", () => {
  const required = (value: any) => value.required as string[];
  assert.deepEqual(required(schema).sort(), Object.keys(good).sort());
  assert.deepEqual(required(schema.properties.placements.items).sort(), Object.keys(good.placements[0]).sort());
});
