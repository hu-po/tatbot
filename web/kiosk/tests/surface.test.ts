import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import test from "node:test";
import { decodeAnatomyBinary } from "../src/core/anatomy.ts";
import { buildCutawayBundle, disposeCutawayBundle, evalPatchHeight, evalPatchNormal } from "../src/core/surface.ts";
import type { PageGrid, SitePreset } from "../src/types.ts";

function makeCylindricalPage(radiusM: number): PageGrid {
  const width_m = 0.092;
  const height_m = 0.092;
  const grid_nx = 11;
  const grid_ny = 11;
  const heights_m: number[] = [];
  for (let iy = 0; iy < grid_ny; iy++) {
    for (let ix = 0; ix < grid_nx; ix++) {
      const x = -width_m / 2 + (width_m * ix) / (grid_nx - 1);
      const z = radiusM > 0 ? Math.sqrt(radiusM * radiusM - x * x) - radiusM : 0;
      heights_m.push(z);
    }
  }
  return {
    width_m,
    height_m,
    clear_width_m: 0.064,
    clear_height_m: 0.064,
    radius_m: radiusM,
    grid_nx,
    grid_ny,
    heights_m,
  };
}

test("evalPatchHeight and evalPatchNormal follow cylindrical curvature", () => {
  const page = makeCylindricalPage(0.05);
  assert.ok(Math.abs(evalPatchHeight(page, 0, 0)) < 1e-6);
  assert.ok(evalPatchHeight(page, 0.03, 0) < -0.008);
  const centerN = evalPatchNormal(page, 0, 0);
  assert.ok(centerN.z > 0.99);
  const sideN = evalPatchNormal(page, 0.03, 0);
  assert.ok(sideN.x > 0.45 && sideN.z > 0.5);
});

test("buildCutawayBundle creates histological bands, bone, and nerve for anatomical site", () => {
  const page = makeCylindricalPage(0.048);
  const site: SitePreset = {
    id: "wrist:left",
    label: "Left Wrist",
    authority: "prior_only",
    radius_m: 0.034,
    pose_id: "reclined-left-arm-supported",
    anchor: { face: 8729, barycentric: [1 / 3, 1 / 3, 1 / 3], rotation_rad: 0 },
    prior: {
      backing: "tendon",
      bone_depth_mm: 9.8,
      dermis_mm: 1.4,
      fat_mm: 2.1,
      nerve_corridor: true,
      nerve_offset_x_mm: -6.0,
      nerve_depth_mm: 3.1,
    },
  };
  const bundle = buildCutawayBundle(page, site);
  assert.equal(bundle.bands.length, 5);
  assert.ok(bundle.boneGeometry !== null);
  assert.ok(bundle.nerveGeometry !== null);
  assert.ok(bundle.topSkin.getAttribute("position").count > 100);
  disposeCutawayBundle(bundle);
});

test("buildCutawayBundle builds flat silicone practice pad without bone or nerve", () => {
  const page = makeCylindricalPage(0);
  const site: SitePreset = {
    id: "silicone",
    label: "Silicone Practice Skin",
    authority: "practice_pad",
    radius_m: 0,
    pose_id: null,
    anchor: null,
    prior: {
      backing: "unmapped",
      bone_depth_mm: null,
      dermis_mm: 1.8,
      fat_mm: 3.2,
      nerve_corridor: false,
      nerve_offset_x_mm: 0,
      nerve_depth_mm: null,
    },
  };
  const bundle = buildCutawayBundle(page, site);
  assert.equal(bundle.bands.length, 2);
  assert.equal(bundle.boneGeometry, null);
  assert.equal(bundle.nerveGeometry, null);
  disposeCutawayBundle(bundle);
});

test("decodeAnatomyBinary reads real mhr-soma-v1.anatomy.bin anchor records", () => {
  const binPath = path.resolve(import.meta.dirname, "../../inkmap/public/bodies/anatomy/mhr-soma-v1.anatomy.bin");
  const bytes = fs.readFileSync(binPath);
  const arrayBuf = bytes.buffer.slice(bytes.byteOffset, bytes.byteOffset + bytes.byteLength);
  const field = decodeAnatomyBinary(arrayBuf);
  const wrist = field(8729);
  assert.equal(wrist.mapped, true);
  assert.equal(wrist.backing, "tendon");
  assert.equal(wrist.insideCorridor, true);
  assert.ok(wrist.rayMm !== null && wrist.rayMm > 10 && wrist.rayMm < 30);

  const forearm = field(7753);
  assert.equal(forearm.mapped, true);
  assert.equal(forearm.backing, "muscle");
});
