import assert from "node:assert/strict";
import { mkdir } from "node:fs/promises";
import { join } from "node:path";
import { fileURLToPath } from "node:url";
import { chromium } from "playwright";

const url = process.argv[2] ?? "http://127.0.0.1:4180/";
const browser = await chromium.launch({ channel: process.env.INKMAP_CHROMIUM_CHANNEL || "chrome", args: ["--use-angle=swiftshader", "--enable-unsafe-swiftshader"] });
try {
  const page = await browser.newPage({ viewport: { width: 1400, height: 960 } });
  const errors = [];
  page.on("pageerror", e => errors.push(e.message));
  await page.goto(url);
  await page.getByRole("button", { name: "View", exact: true }).click();
  await page.getByRole("link", { name: "Inspect simulated stroke" }).click();
  await page.getByLabel("Open episode folder").setInputFiles(fileURLToPath(new URL("../fixtures/stroke-episode/", import.meta.url)));
  await page.getByRole("heading", { name: "Face support prior_only" }).waitFor({ timeout: 120_000 });
  assert.equal(await page.getByLabel("Inspect strike").locator("option").count(), 7);
  assert.match(await page.getByRole("row").filter({ hasText: "31179" }).innerText(), /anchor fallback/);
  await page.getByLabel("Inspect strike").selectOption("6");
  assert.match(await page.locator("dd").last().innerText(), /4.21 mm · face 31183/);
  assert.equal(await page.locator("dd").first().innerText(), "No recorded deposit");
  if (process.env.INKMAP_E2E_EVIDENCE) {
    await mkdir(process.env.INKMAP_E2E_EVIDENCE, { recursive: true });
    await page.screenshot({ path: join(process.env.INKMAP_E2E_EVIDENCE, "stroke-fixture.png") });
  }
  assert.deepEqual(errors, []);
  console.log("stroke episode: ok");
} finally { await browser.close(); }
