import assert from "node:assert/strict";
import { createHash } from "node:crypto";
import { readFile } from "node:fs/promises";
import * as THREE from "three";
import { GLTFLoader } from "three/examples/jsm/loaders/GLTFLoader.js";
import { chromium } from "playwright";
import { readAnatomy } from "../../src/core/anatomy.ts";
import { BODY_SPEC, buildSkin } from "../../src/core/body.ts";
import { bindArtwork } from "../../src/core/pose-replay.ts";

const url = process.argv[2] ?? "http://127.0.0.1:4180/";
const b64 = (a) => Buffer.from(a.buffer, a.byteOffset, a.byteLength).toString("base64");
const fixture = JSON.parse(await readFile(new URL("../../../../config/inkmap/examples/forearm-placement-v7.json", import.meta.url), "utf8"));
const glb = await readFile(new URL(`../../public/${BODY_SPEC.path}`, import.meta.url));
const rest = buildSkin((await new GLTFLoader().parseAsync(Uint8Array.from(glb).buffer, "")).scene).geometry;
const turned = rest.clone().applyMatrix4(new THREE.Matrix4().makeRotationX(1.2)).translate(0.3, -0.1, 0.2);
const asset = new URL("../../public/bodies/anatomy/mhr-soma-v1.anatomy.", import.meta.url);
const { payload } = JSON.parse(await readFile(new URL(asset.href + "json"), "utf8"));
const field = await readAnatomy(Uint8Array.from(await readFile(new URL(asset.href + "bin"))).buffer, payload.sha256);

function measured(time_ms, geom, faces) {
  const sorted = [...faces].sort((a, b) => a - b), xyz = geom.getAttribute("position").array;
  return {
    time_ms, state: "measured", lost_joints: [], roll: { LeftForeArm: "model-start" },
    faces: b64(Uint16Array.from(sorted)),
    xyz: b64(Float32Array.from(sorted.flatMap((id) => Array.from(xyz.slice(id * 9, id * 9 + 9))))),
  };
}
const trackBuf = (frames) => Buffer.from(JSON.stringify({ schema: "inkmap-pose-replay/1", body: fixture.body, frames }));
const p0 = fixture.placements[0];
const forearm = bindArtwork(rest, { anchor: p0.anchor, rotationRad: p0.rotation_rad, sizeMm: p0.size_mm }).chartFaces;
const finger = bindArtwork(rest, { anchor: { face: 31179, barycentric: [1 / 3, 1 / 3, 1 / 3] }, rotationRad: 0, sizeMm: [10, 10] }).chartFaces;
const fingerPartial = [...finger.filter((id) => field(id).backing === "bone"), ...finger.filter((id) => field(id).backing === "tendon").slice(0, 5)];
const lost = (time_ms) => ({ time_ms, state: "lost", faces: "", xyz: "", lost_joints: ["LeftForeArm"], roll: { LeftForeArm: "lost" } });
const forearmTrack = trackBuf([measured(0, rest, forearm), measured(100, turned, forearm),
  measured(200, turned, forearm.slice(0, 10)), measured(300, rest, [0]), { time_ms: 400, state: "gap" }, lost(500)]);
const fingerTrack = trackBuf([measured(0, rest, fingerPartial), lost(100)]);
rest.dispose(); turned.dispose();

const browser = await chromium.launch({ channel: process.env.INKMAP_CHROMIUM_CHANNEL || "chrome",
  args: ["--use-angle=swiftshader", "--enable-unsafe-swiftshader"] });
try {
  const page = await browser.newPage();
  const anatomyReqs = [], nonGet = [], errors = [];
  page.on("request", (r) => {
    if (r.url().includes("/bodies/anatomy/")) anatomyReqs.push(r.url());
    if (r.method() !== "GET") nonGet.push(r.method());
  });
  page.on("pageerror", (e) => errors.push(e.message));
  await page.goto(url);
  await page.waitForFunction(() => { const s = window.__inkmap?.getState(); return s?.atlas && s.projectReady && s.designs.length; });
  await page.evaluate((f) => window.__inkmap.getState().loadFile(f), fixture);
  async function exportBrief() {
    const dl = page.waitForEvent("download");
    await page.getByRole("button", { name: "Export brief", exact: true }).click();
    return readFile(await (await dl).path());
  }
  const before = await exportBrief();
  assert.equal(createHash("sha256").update(before).digest("hex"), "ef29d14d0d28d30381bb6f2fe4850d8bd7bca6552e4d7213dcf8bc34c0eb1ff4");
  assert.deepEqual(anatomyReqs, []);

  const openReplay = async (name, buffer) => {
    await page.getByRole("button", { name: "View", exact: true }).click();
    await page.getByRole("button", { name: "Replay body pose…" }).click();
    await page.getByLabel("Local pose track").setInputFiles({ name, mimeType: "application/json", buffer });
  };
  const seek = async (i) => {
    const slider = page.getByRole("slider", { name: "Replay frame" });
    await slider.focus(); await slider.press("Home");
    for (let j = 0; j < i; ++j) await slider.press("ArrowRight");
    await page.waitForFunction((idx) => document.querySelector('input[type="range"]').value === idx, String(i));
  };
  await openReplay("forearm.json", forearmTrack);
  const panel = page.getByRole("region", { name: "Replay tissue prior" });
  await panel.getByText("muscle · 26/26 (100%)").waitFor();
  const t0 = await panel.innerText();
  for (const phrase of ["prior_only, not a measurement of this person", "belongs to the rest body and does not move with the pose",
    "Skin visibility is unknown", "0/26 (0%) of patch", "28.6 / 38.2 mm · 23/26 faces", "BodyParts3D, © The Database Center for Life Science"])
    assert.ok(t0.includes(phrase), phrase);
  await seek(1); assert.equal(await panel.innerText(), t0, "rest-body prior must not change with pose");
  await seek(2);
  const t2 = await panel.innerText();
  assert.ok(t2.includes("16/26 (62%) of patch") && t2.includes("muscle · 10/10 (100%)"), t2);
  await seek(3);
  assert.match(await panel.innerText(), /No supported patch faces · 26\/26 \(100%\) unknown/);
  assert.equal(await panel.locator("dl").count(), 0);
  for (const [idx, label] of [[4, "Cleared · sample gap."], [5, "Cleared · lost frame."]]) {
    await seek(idx);
    const txt = await panel.innerText();
    assert.ok(txt.includes(label) && !/muscle|mm|%/.test(txt), txt);
    assert.equal(await panel.locator("dl").count(), 0);
  }
  await page.getByRole("button", { name: "Back to editor" }).click();
  assert.deepEqual(await exportBrief(), before, "ordinary editor brief must stay byte-identical");

  // Mixed-tissue partial support: 17 bone + 5 tendon supported; 5 tendon + 4 unmapped unsupported.
  await page.evaluate(() => {
    const s = window.__inkmap.getState();
    s.select(s.placements[0].id);
    s.update(s.placements[0].id, { anchor: { face: 31179, barycentric: [1 / 3, 1 / 3, 1 / 3] }, size_mm: [10, 10], rotation_rad: 0 });
    s.accept();
  });
  await openReplay("finger.json", fingerTrack);
  await panel.getByText("bone · 17/22 (77%)").waitFor();
  const fp = await panel.innerText();
  assert.ok(fp.includes("9/31 (29%) of patch") && fp.includes("tendon · 5/22 (23%)") && !/unmapped ·/.test(fp), fp);
  await seek(1);
  assert.match(await panel.innerText(), /Cleared · lost frame\./);
  assert.equal(await panel.locator("dl").count(), 0);
  assert.equal(anatomyReqs.length, 2, "one manifest and one binary per session");
  assert.deepEqual(nonGet, []);
  assert.deepEqual(errors, []);
  console.log("PASS replay tissue prior rest-body invariance, partial-support shares, loss clearing and identical brief");
} finally {
  await browser.close();
}
