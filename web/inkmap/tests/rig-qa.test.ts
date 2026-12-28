import assert from "node:assert/strict";
import test from "node:test";
import { rigQaForSite, rigQaLabel, rigQaReasons } from "../../shared/studio-scene/rig-qa.ts";

const summary = {
  schema: "tatbot.body-site-empirical/2",
  evidence_id: "a".repeat(64),
  sites: {
    "forearm.inner": {
      site_id: "forearm.inner",
      status: "real_regression" as const,
      ok_count: 1,
      run_count: 3,
      fail_count: 1,
      refused_count: 1,
      incomplete_count: 0,
      reasons: ["failed_draws=1", "clear_zone_refusals=1"],
    },
  },
};

test("Rig QA reports attempts and retains the link to the exact evidence", () => {
  const entry = rigQaForSite("forearm.inner", summary);
  assert.ok(entry);
  assert.equal(entry.evidence_id, summary.evidence_id);
  assert.equal(rigQaLabel(entry), "Rig QA flagged · 1/3 practice-skin draws complete");
  assert.deepEqual(rigQaReasons(entry), ["Sticker clearance refusal"]);
});

test("Rig QA requires an evidence ID for the selected site", () => {
  assert.equal(rigQaForSite("forearm.inner.left", summary), null);
  assert.equal(rigQaForSite("forearm.inner", { ...summary, evidence_id: null }), null);
  assert.equal(rigQaForSite("forearm.inner", { ...summary, evidence_id: "a-run-name" }), null);
  assert.equal(rigQaForSite("forearm.inner", { ...summary, schema: "legacy" }), null);
});
