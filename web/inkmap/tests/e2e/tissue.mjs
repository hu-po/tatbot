import assert from "node:assert/strict";
import { createHash } from "node:crypto";
import { readFile } from "node:fs/promises";
import { chromium } from "playwright";

const url = process.argv[2] ?? "http://127.0.0.1:4180/";
const browser = await chromium.launch({ channel: process.env.INKMAP_CHROMIUM_CHANNEL || "chrome",
  args: ["--use-angle=swiftshader", "--enable-unsafe-swiftshader"] });
try {
  const page = await browser.newPage();
  const requests = [], errors = [];
  page.on("request", r => { if (r.url().includes("/bodies/anatomy/")) requests.push(r.url()); });
  page.on("pageerror", e => errors.push(e.message));
  const fixture = JSON.parse(await readFile(new URL("../../../../config/inkmap/examples/forearm-placement-v7.json", import.meta.url)));
  await page.goto(url);
  await page.waitForFunction(() => { const s = window.__inkmap?.getState(); return s?.atlas && s.projectReady && s.designs.length; });
  await page.evaluate(f => window.__inkmap.getState().loadFile(f), fixture);
  const select = () => page.locator(".layers button").first().click();
  async function brief() {
    const download = page.waitForEvent("download");
    await page.getByRole("button", { name: "Export brief", exact: true }).click();
    return readFile(await (await download).path());
  }
  const before = await brief();
  // Actual download bytes of the v7 ring on the editor before placement read the prior.
  assert.equal(createHash("sha256").update(before).digest("hex"), "ef29d14d0d28d30381bb6f2fe4850d8bd7bca6552e4d7213dcf8bc34c0eb1ff4");
  await select();
  assert.deepEqual(requests, []);
  const toggle = page.getByText("Tissue prior", { exact: true });
  await toggle.click();
  const panel = page.getByRole("region", { name: "Tissue prior summary" });
  const backing = panel.getByLabel("Show backing on body");
  await backing.waitFor();
  assert.equal(await backing.isChecked(), false);
  const text = await panel.innerText();
  assert.match(text, /prior_only, not a measurement of this person/);
  assert.match(text, /artwork crop box \(including transparent areas, not inked pixels only\)/);
  assert.match(text, /BodyParts3D, © The Database Center for Life Science/);
  assert.match(await panel.getByRole("link", { name: "CC BY 4.0" }).getAttribute("href"), /anatomy\/NOTICE$/);
  // Independently counted from the packed records for the clipped reference patches.
  for (const line of ["muscle · 26/26 (100%)", "28.6 / 38.2 mm · 23/26 faces",
    "22.9 / 32.3 mm · 26/26 faces", "0/26 (0%) inside", "0/26 (0%) flagged"]) assert.ok(text.includes(line), line);
  await backing.check();
  await panel.getByText("nerve corridor edge").waitFor();
  await page.getByRole("button", { name: /Accept/ }).click();
  const after = await brief();
  assert.deepEqual(after, before);

  await select();
  await toggle.click();
  await backing.waitFor();
  assert.equal(await backing.isChecked(), false);
  const move = face => page.evaluate(face => {
    const s = window.__inkmap.getState();
    s.update(s.selected, { anchor: { face, barycentric: Array(3).fill(1/3) }, size_mm: [10,10], rotation_rad: 0 });
    if (window.__inkmap.getState().error) throw Error(window.__inkmap.getState().error);
  }, face);
  await move(11510);
  await panel.getByText("2/4 (50%) inside").waitFor();
  assert.match(await panel.innerText(), /2\/4 \(50%\) flagged/);
  assert.match(await panel.innerText(), /Bone 0 · nerve corridor 2/);
  await move(31179);
  await panel.getByText("20/31 (65%) flagged").waitFor();
  assert.match(await panel.innerText(), /bone · 17\/31 \(55%\)/);
  assert.match(await panel.innerText(), /unmapped · 4\/31 \(13%\)/);
  await move(24745);
  await panel.getByText("unmapped · 2/2 (100%)").waitFor();
  assert.equal(await panel.getByText("Unavailable on all faces", { exact: true }).count(), 3);
  await panel.getByText("Unmapped on all faces", { exact: true }).waitFor();
  await page.getByRole("button", { name: /Accept/ }).click();
  assert.equal(JSON.parse(await brief()).placements[0].anchor.face, 24745);
  assert.equal(requests.length, 2, "one manifest and one binary per session");
  // A stale deployment can serve a mismatched payload or manifest, or stall. Keep the editor usable.
  await page.waitForFunction(() => { const s = window.__inkmap.getState(); return !s.selected && s.saveStatus === "saved"; });
  await page.route("**/*.anatomy.bin", route => route.fulfill({ body: "incomplete" }));
  await page.reload();
  await page.waitForFunction(() => window.__inkmap?.getState().atlas && window.__inkmap.getState().projectReady);
  await page.evaluate(f => window.__inkmap.getState().loadFile(f), fixture);
  await select();
  await toggle.click();
  await panel.getByRole("status").filter({ hasText: "size or digest differs" }).waitFor();
  assert.equal(await backing.count(), 0);
  await page.unroute("**/*.anatomy.bin");
  await page.route("**/*.anatomy.json", async route => {
    const resp = await route.fetch();
    const doc = await resp.json();
    doc.body.model_spec_sha256 = "0".repeat(64);
    await route.fulfill({ response: resp, body: JSON.stringify(doc) });
  });
  await toggle.click();
  await toggle.click();
  await panel.getByRole("status").filter({ hasText: "does not match the reference body" }).waitFor();
  assert.equal(await backing.count(), 0);
  await page.unroute("**/*.anatomy.json");
  let stalled = true;
  await page.route("**/*.anatomy.bin", route => (stalled ? new Promise(() => {}) : route.continue()));
  await toggle.click();
  await toggle.click();
  await panel.getByRole("status").filter({ hasText: "Loading tissue field" }).waitFor();
  await toggle.click();
  stalled = false;
  await toggle.click();
  await backing.waitFor();
  await page.unroute("**/*.anatomy.bin");
  await page.getByRole("button", { name: /Accept/ }).click();
  assert.deepEqual(await brief(), before);

  // On a phone viewport, collapsing the tray hides the panel's authority line and credit; never leave the overlay up.
  const phone = await browser.newContext({ viewport: { width: 390, height: 844 }, hasTouch: true });
  try {
    const mobilePage = await phone.newPage();
    mobilePage.on("pageerror", e => errors.push(e.message));
    await mobilePage.goto(url);
    await mobilePage.waitForFunction(() => { const s = window.__inkmap?.getState(); return s?.atlas && s.projectReady && s.designs.length; });
    await mobilePage.evaluate(f => window.__inkmap.getState().loadFile(f), fixture);
    await mobilePage.locator(".layers button").first().tap();
    const mobileToggle = mobilePage.getByText("Tissue prior", { exact: true });
    await mobileToggle.tap();
    const mobilePanel = mobilePage.getByRole("region", { name: "Tissue prior summary" });
    const mobileBacking = mobilePanel.getByLabel("Show backing on body");
    await mobileBacking.waitFor();
    await mobileBacking.check();
    assert.ok(await mobilePage.evaluate(() => Boolean(window.__inkmapUi.getState().tissueOverlay)));
    assert.equal(await mobilePanel.getByText("prior_only, not a measurement of this person").isVisible(), true);
    assert.equal(await mobilePanel.getByText(/BodyParts3D, © The Database Center for Life Science/).isVisible(), true);
    const trayToggle = mobilePage.locator(".tray-toggle");
    for (let step = 0; step < 3 && (await mobilePage.evaluate(() => window.__inkmapUi.getState().tray)) !== "collapsed"; step++) {
      await trayToggle.tap();
    }
    assert.equal(await mobilePage.evaluate(() => window.__inkmapUi.getState().tray), "collapsed");
    assert.equal(await mobilePanel.isVisible(), false);
    assert.equal(await mobilePage.evaluate(() => Boolean(window.__inkmapUi.getState().tissueOverlay)), false,
      "collapsing the phone tray must clear the tissue overlay while its authority and credit are hidden");
    await trayToggle.tap();
    assert.equal(await mobilePanel.isVisible(), true);
    assert.equal(await mobileBacking.isChecked(), false);
  } finally {
    await phone.close();
  }

  // AtlasOverlay borrows body.skin.geometry's position and normal buffers; disposing it must release only its color buffer.
  const atlasCtx = await browser.newContext();
  try {
    await atlasCtx.addInitScript(() => {
      const stats = (window.__glStats = { create: 0, del: 0, uploadBytes: 0 });
      const orig = HTMLCanvasElement.prototype.getContext;
      HTMLCanvasElement.prototype.getContext = function (...args) {
        const ctx = orig.apply(this, args);
        if (ctx && !ctx.__wrapped && (args[0] === "webgl2" || args[0] === "webgl")) {
          ctx.__wrapped = true;
          const create = ctx.createBuffer.bind(ctx);
          const del = ctx.deleteBuffer.bind(ctx);
          const upload = ctx.bufferData.bind(ctx);
          ctx.createBuffer = () => { stats.create++; return create(); };
          ctx.deleteBuffer = (buf) => { stats.del++; return del(buf); };
          ctx.bufferData = (target, data, usage, ...rest) => {
            stats.uploadBytes += typeof data === "number" ? data : (data?.byteLength ?? 0);
            return upload(target, data, usage, ...rest);
          };
        }
        return ctx;
      };
    });
    const atlasPage = await atlasCtx.newPage();
    atlasPage.on("pageerror", e => errors.push(e.message));
    await atlasPage.goto(url);
    await atlasPage.waitForFunction(() => { const s = window.__inkmap?.getState(); return s?.body && s?.atlas && s.projectReady; });
    await atlasPage.evaluate(() => window.__inkmap.getState().toggleAtlas());
    await atlasPage.waitForFunction(() => window.__inkmap.getState().showAtlas && window.__glStats.create >= 5);
    const { stats: beforeDispose, colorBytes } = await atlasPage.evaluate(() => ({
      stats: { ...window.__glStats },
      colorBytes: window.__inkmap.getState().body.skin.geometry.getAttribute("position").array.byteLength,
    }));
    // Trigger AtlasOverlay's geometry disposal while body.skin.geometry stays live.
    await atlasPage.evaluate(() => {
      const s = window.__inkmap.getState();
      s.setAtlas(Object.assign(Object.create(Object.getPrototypeOf(s.atlas)), s.atlas));
    });
    await atlasPage.waitForFunction((prev) => window.__glStats.del > prev, beforeDispose.del);
    await atlasPage.evaluate(() => window.__inkmap.getState().requestCamera("back"));
    await atlasPage.waitForFunction((prev) => window.__glStats.create > prev, beforeDispose.create);
    await atlasPage.waitForTimeout(100);
    const afterDispose = await atlasPage.evaluate(() => ({ ...window.__glStats }));
    assert.equal(afterDispose.del - beforeDispose.del, 1,
      `AtlasOverlay disposal deleted ${afterDispose.del - beforeDispose.del} buffers instead of 1 (borrowed body buffers deleted)`);
    assert.equal(afterDispose.uploadBytes - beforeDispose.uploadBytes, colorBytes,
      `AtlasOverlay disposal triggered ${afterDispose.uploadBytes - beforeDispose.uploadBytes} B upload instead of ${colorBytes} B`);
  } finally {
    await atlasCtx.close();
  }

  assert.deepEqual(errors, []);
  console.log("PASS placement tissue counts, uncertainty, credit, optional overlay and unchanged brief bytes");
} finally {
  await browser.close();
}
