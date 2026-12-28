// Drive the same Studio controls against the Node receipt fixture and the mock station.
import assert from "node:assert/strict";

export async function sendToKiosk(page, kioskUrl) {
  const endpoint = new URL(kioskUrl.replace(/\/+$/, "") + "/api/surface-task/load").href;
  const [response] = await Promise.all([
    page.waitForResponse(r => r.url() === endpoint && r.request().method() === "POST"),
    page.getByRole("button", { name: "Send to Kiosk", exact: true }).click(),
  ]);
  assert.equal(response.status(), 200, endpoint);
  const { ok, active } = await response.json();
  assert.equal(ok, true);
  const receipt = `Loaded ${active.site_id} on Kiosk · ${active.overall_grade} · ${active.composite_score}/100`;
  await page.getByText(receipt, { exact: true }).waitFor();
  return { task: response.request().postDataJSON(), active, receipt };
}
