import assert from "node:assert/strict";
import test from "node:test";
import { TOOL_FOOTPRINT_PRESETS } from "../../shared/studio-scene/surface-task.ts";
import type { Placement } from "../src/core/schema.ts";
import { evaluateStudioSurfaceTask } from "../src/core/surface-task-hud.ts";

const placement: Placement = {
  id: "placement-1", design_id: "swallow",
  site: { id: "forearm", laterality: "left", aspect: "inner", lexicon: "test" },
  anchor: { face: 1, barycentric: [1, 0, 0] },
  size_mm: [38, 54], rotation_rad: Math.PI / 3, mirror: true,
};

for (const mode of ["line_draw", "fill_cover"] as const) {
  test(`${mode} previews a point needle on the inner right forearm before placement`, () => {
    const result = evaluateStudioSurfaceTask(mode, null, "standing-neutral");
    assert.ok(result);
    assert.deepEqual(result.task.tool, TOOL_FOOTPRINT_PRESETS.needle_point);
    assert.equal(result.task.task_mode, mode);
    assert.equal(result.site_id, "forearm.inner");
    assert.deepEqual([result.task.width_mm, result.task.height_mm], [32, 40]);
    assert.equal(result.task.rotation_rad, 0);
    assert.equal(result.task.pose_override, "standing-neutral");
    assert.equal(result.clear_zone.fits, true);
    assert.equal(result.curvature.applicable, false);
    assert.equal(result.coverage, null);
  });
}

test("20×5 scan reports the aligned rim, tilt, gap limit and swath for the preview", () => {
  const result = evaluateStudioSurfaceTask("ultrasound_scan", null, "standing-neutral");
  assert.ok(result);
  assert.equal(result.task.task_mode, "ultrasound_scan");
  assert.deepEqual(result.task.tool, TOOL_FOOTPRINT_PRESETS.ultrasound_linear_20x5);
  assert.deepEqual(result.clear_zone, {
    clear_width_mm: 44, clear_height_mm: 64, effective_width_mm: 37, effective_height_mm: 60,
    margin_width_mm: 7, margin_height_mm: 4, fits: true,
  });
  assert.equal(result.curvature.applicable, true);
  assert.equal(result.curvature.within_max_gap, true);
  assert.equal(result.curvature.max_gap_mm, 1);
  assert.ok(result.curvature.aligned_gap_mm > 0 && result.curvature.aligned_gap_mm < 0.1);
  assert.ok(result.curvature.aligned_tilt_deg > 0);
  assert.ok(result.curvature.alignment_gain_mm > 0.8);
  assert.equal(result.coverage?.swath_mm, 5);
  assert.equal(result.coverage.estimated_passes, 8);
});

test("placement site, pose, orientation and size override preview; tool padding can exceed just one axis", () => {
  const pose = "reclined-seated";
  const draw = evaluateStudioSurfaceTask("line_draw", placement, pose);
  const scan = evaluateStudioSurfaceTask("ultrasound_scan", placement, pose);
  assert.ok(draw && scan);
  assert.equal(scan.site_id, "forearm.inner.left");
  assert.equal(scan.task.task_id, placement.id);
  assert.equal(scan.task.pose_override, pose);
  assert.equal(scan.task.mirror, true);
  assert.equal(scan.task.rotation_rad, placement.rotation_rad);
  assert.deepEqual([scan.task.width_mm, scan.task.height_mm], placement.size_mm);
  assert.equal(draw.clear_zone.fits, true);
  assert.equal(draw.overall_grade, "feasible");
  assert.equal(scan.clear_zone.fits, false);
  assert.ok(scan.clear_zone.margin_width_mm >= 0);
  assert.ok(scan.clear_zone.margin_height_mm < 0);
  assert.ok(scan.warnings.includes("task_exceeds_clear_zone"));
  assert.equal(scan.overall_grade, "marginal");
  assert.ok(scan.composite_score < draw.composite_score);
});

test("a placement without a saved site uses its atlas anchor; missing setup cannot inherit the preview grade", () => {
  const unlabelled = { ...placement, site: undefined };
  assert.equal(evaluateStudioSurfaceTask("line_draw", unlabelled, "standing-neutral"), null);
  const result = evaluateStudioSurfaceTask("line_draw", unlabelled, "standing-neutral", {
    describe(anchor) {
      assert.deepEqual(anchor, placement.anchor);
      return { id: "ribs", laterality: "left", aspect: null, level: null };
    },
  });
  assert.equal(result?.site_id, "ribs.left");
  assert.equal(result.overall_grade, "blocked");
});
