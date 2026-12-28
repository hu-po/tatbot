import test from "node:test";
import assert from "node:assert/strict";
import { buildSiteSetupOverlay, clearCanvasAspect, formatPoseContext, lookupSiteSetup, SITE_SETUPS } from "../src/core/site-setup.ts";

test("loads all 40 sites and resolves forearm.inner clear-canvas aspect", () => {
  assert.equal(SITE_SETUPS.length, 40);
  const forearm = lookupSiteSetup("forearm.inner");
  assert.ok(forearm);
  assert.equal(forearm.recommended_pose, "supine-knee-bent");
  const cc = clearCanvasAspect(forearm);
  assert.equal(cc.aspectRatio, "3:4");
  assert.equal(cc.widthMm, 44);
  assert.equal(cc.heightMm, 64);
  assert.match(formatPoseContext(forearm), /supine knee bent/);
});

test("resolves Inkmap PlacementSite with laterality and aspect", () => {
  const left = lookupSiteSetup({ id: "forearm", laterality: "left", aspect: "inner" });
  assert.ok(left);
  assert.equal(left.site_id, "forearm.inner.left");
  const right = lookupSiteSetup({ id: "forearm", laterality: "right", aspect: "inner" });
  assert.ok(right);
  assert.equal(right.site_id, "forearm.inner");
});

test("camera and tag coordinates only apply to the pose used for the site fit", () => {
  for (const site of SITE_SETUPS) {
    const fit = buildSiteSetupOverlay(site, site.recommended_pose);
    assert.ok(fit, site.site_id);
    assert.equal(fit.rigGeometry, site.rig_geometry);
    const other = site.recommended_pose === "prone" ? "supine" : "prone";
    assert.equal(buildSiteSetupOverlay(site, other), null);
  }
});
