import assert from "node:assert/strict";
import { createServer } from "node:http";
import { once } from "node:events";
import { evaluateStudioSurfaceTask } from "../../src/core/surface-task-hud.ts";
import { sendToKiosk } from "./handoff.mjs";
import { launchBrowser } from "./browser.mjs";

const url = process.argv[2] ?? "http://127.0.0.1:4180/";
// Use distinct server scores to catch a stale toast or a locally inferred receipt.
const received = [];
const mock = createServer(async (req, res) => {
  res.setHeader("Access-Control-Allow-Origin", new URL(url).origin);
  res.setHeader("Access-Control-Allow-Methods", "POST");
  res.setHeader("Access-Control-Allow-Headers", "Content-Type");
  if (req.url !== "/api/surface-task/load") return res.writeHead(404).end();
  if (req.method === "OPTIONS") return res.writeHead(204).end();
  if (req.method !== "POST") return res.writeHead(405).end();
  if (req.headers["content-type"] !== "application/json") return res.writeHead(415).end();
  try {
    let body = "";
    for await (const chunk of req) body += chunk;
    const task = JSON.parse(body);
    received.push(task);
    const active = { site_id: task.site_id, overall_grade: "marginal", composite_score: 60 + received.length };
    res.writeHead(200, { "Content-Type": "application/json" }).end(JSON.stringify({ ok: true, active }));
  } catch {
    res.writeHead(400).end();
  }
});

async function checkHud(page, kioskUrl) {
  const hud = page.getByRole("region", { name: "Surface task and tool" });
  const measure = label => hud.locator("dl > div").filter({ has: page.getByText(label, { exact: true }) }).locator("dd");
  for (const mode of ["fill_cover", "ultrasound_scan", "line_draw"]) {
    const expected = evaluateStudioSurfaceTask(mode, null, "standing-neutral");
    const control = hud.getByRole("button", { name: expected.task.name, exact: true });
    await control.click();
    assert.equal(await control.getAttribute("aria-pressed"), "true");
    assert.equal(await measure("Clear zone").textContent(), "44 × 64 mm");
    assert.equal(await measure("Fit").textContent(), "Within clear zone");
    const scan = mode === "ultrasound_scan";
    await hud.getByText(scan ? /Linear probe/ : /Needle point/).waitFor();
    assert.equal(await measure("Effective size").textContent(), scan ? "37 × 60 mm" : "32 × 40 mm");
    assert.deepEqual(await measure("Aligned rim gap").allTextContents(),
      scan ? [`${expected.curvature.aligned_gap_mm} mm / 1 mm max`] : []);
    assert.deepEqual(await measure("Coverage").allTextContents(), scan ? ["8 passes · 5 mm swath"] : []);
    await sendToKiosk(page, kioskUrl);
    assert.deepEqual(received.at(-1), expected.task, `posted ${mode} preview`);
  }
  assert.equal(received.length, 3);
}

const browser = await launchBrowser();

try {
  mock.listen(0, "127.0.0.1");
  await once(mock, "listening");
  const kioskUrl = `http://127.0.0.1:${mock.address().port}/`;
  const page = await browser.newPage({ viewport: { width: 1400, height: 960 } });
  const errors = [];
  page.on("pageerror", (e) => errors.push(e.message));

  page.on("console", msg => { if (msg.type() === "error") errors.push(msg.text()); });

  // 1. Default `/` loads Chat Studio directly (no legacy classic editor).
  await page.goto(url);
  await page.locator("canvas").waitFor({ timeout: 30_000 });
  await page.getByRole("complementary", { name: "Tattoo studio chat" }).waitFor({ timeout: 30_000 });
  await page.getByRole("button", { name: "Open Inkmap settings" }).click();
  await page.getByRole("dialog", { name: "Inkmap configuration" }).waitFor({ timeout: 10_000 });
  await page.getByLabel("Kiosk URL", { exact: true }).fill(kioskUrl);
  const qaBtn = page.getByRole("button", { name: /Rig QA overlay:/ });
  assert.equal(await qaBtn.innerText(), "Rig QA overlay: Off");
  await qaBtn.click();
  assert.equal(await qaBtn.innerText(), "Rig QA overlay: On");
  await page.keyboard.press("Escape");
  await page.getByRole("dialog", { name: "Inkmap configuration" }).waitFor({ state: "hidden", timeout: 10_000 });

  await checkHud(page, kioskUrl);

  // 2. `/?qa=1` opens Chat Studio with Rig QA overlay enabled by default.
  await page.goto(`${url}?qa=1`);
  await page.getByRole("button", { name: "Open Inkmap settings" }).click();
  assert.equal(await page.getByRole("button", { name: /Rig QA overlay:/ }).innerText(), "Rig QA overlay: On");

  // 3. `/?showcase=1` still renders the procedural body showcase cleanly.
  await page.goto(`${url}?showcase=1`);
  await page.locator(".app.showcase").waitFor({ timeout: 20_000 });

  assert.deepEqual(errors, []);
  console.log("chat studio e2e: ok");
} finally {
  await browser.close();
  await new Promise(resolve => mock.close(resolve));
}
