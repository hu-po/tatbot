import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import { before, test } from "node:test";
import type { BufferGeometry } from "three";
import { GLTFLoader } from "three/examples/jsm/loaders/GLTFLoader.js";
import { BODY_SPEC, buildSkin, buildPosedSkin } from "../src/core/body.ts";
import { poseRecord } from "../src/core/pose.ts";
import { columns } from "../src/core/episode-arrays.ts";
import { episodeFiles, readStrokeEpisode, type StrokeEpisode } from "../src/core/stroke-episode.ts";
import { strokeOverlay } from "../src/core/stroke-overlay.ts";

async function bytes(relative: string) {
  return Uint8Array.from(await readFile(new URL(relative, import.meta.url))).buffer;
}
const fixture = (name: string) => bytes("fixtures/stroke-episode/" + name);
const anatomy = () => bytes("../public/bodies/anatomy/mhr-soma-v1.anatomy.bin");
let ep: StrokeEpisode;
let rest: BufferGeometry;
let posed: BufferGeometry;
before(async () => {
  ep = await readStrokeEpisode(fixture, anatomy);
  const skin = buildSkin((await new GLTFLoader().parseAsync(await bytes("../public/" + BODY_SPEC.path), "")).scene);
  rest = skin.geometry;
  const pose = poseRecord(ep.pose);
  const poses = await bytes("../public/" + BODY_SPEC.posePath);
  posed = buildPosedSkin(skin, poses.slice(pose.byte_offset, pose.byte_offset + pose.byte_length)).geometry;
});

test("recorded strike rows, SOMA addresses, support selection and posed mm", () => {
  const o = strokeOverlay(ep, 0, rest, posed);
  assert.deepEqual([...o.intended], [31173, 31179]);
  assert.deepEqual([...o.landed], [31183]);
  assert.deepEqual(ep.support(31173), { fallback: false, tissue: "bone", mm: 4.5 });
  const fallback = ep.support(31179)!;
  assert.equal(fallback.fallback, true);
  assert.equal(fallback.tissue, "bone");
  assert.equal(fallback.mm?.toFixed(1), "4.5");
  assert.deepEqual(o.strikes.map(s => s.needle), [0, 1, 2, 3, 4, 5, 6]);
  assert.ok(o.strikes.every(s => s.cycle === 694 && s.backingMm.toFixed(3) === "2.415" && s.target?.face === 31179 && !s.same));
  assert.deepEqual(o.strikes.map(s => s.nearest?.mm.toFixed(2)), ["3.99", "4.18", "3.96", "3.77", "3.81", "4.04", "4.21"]);
});

test("same-cycle deposits and overlapping faces retain separate identities", () => {
  const strike = ep.strikes[0];
  const target = strokeOverlay(ep, 0, rest, posed).strikes[0].target!;
  const deposit = { ...ep.deposits[0], ...target, cycle: strike.cycle, needle: strike.needle };
  const o = strokeOverlay({ ...ep, deposits: [deposit] }, 0, rest, posed);
  assert.equal(o.strikes[0].same?.mm, 0);
  assert.ok(o.intended.has(target.face) && o.landed.has(target.face));
  assert.ok(o.strikes.slice(1).every(s => !s.nearest && !s.same));
  assert.equal(strokeOverlay({ ...ep, deposits: [], strikes: [] }, 0, rest, posed).landed.size, 0);
});

test("anatomy and mixed episode sidecars must match the recorded digests", async () => {
  await assert.rejects(readStrokeEpisode(fixture, async () => new ArrayBuffer(0)), /matching.*anatomy/);
  await assert.rejects(readStrokeEpisode(name => fixture(name === "episode.events.npz" ? "episode.tool.npz" : name), anatomy), /digest differs/);
});

test("older support metadata is unavailable and an unbounded fallback stays unbounded", async () => {
  async function readWithBacking(backing?: object) {
    return readStrokeEpisode(async path => {
      const data = await fixture(path);
      if (path !== "episode.site-instance.json") return data;
      const site = JSON.parse(new TextDecoder().decode(data));
      site.body_backing = backing;
      return new TextEncoder().encode(JSON.stringify(site)).buffer;
    }, anatomy);
  }
  assert.equal((await readWithBacking()).support(31179), null);
  const unbounded = await readWithBacking({ authority: "prior_only", payload_sha256: null, anchor_fallback: null });
  assert.deepEqual(unbounded.support(31179), { fallback: true, tissue: "unmapped", mm: null });
});

test("CLI batch folder finds its sibling inputs and refuses ambiguous episodes", async () => {
  function file(path: string) {
    return Object.assign(new File([path], path.split("/").pop()!), { webkitRelativePath: path });
  }
  const files = ["case/batch/episode.json", "case/inputs/scenario.json", "case/inputs/program.json"].map(file);
  const { read } = episodeFiles(files);
  assert.equal(new TextDecoder().decode(await read("inputs/program.json")), "case/inputs/program.json");
  assert.equal(new TextDecoder().decode(await read("episode.json")), "case/batch/episode.json");
  assert.throws(() => episodeFiles([...files, file("case/other/episode.json")]), /Select one scenario/);
  const huge = file("case/batch/episode.json");
  Object.defineProperty(huge, "size", { value: 20_000_000 });
  await assert.rejects(episodeFiles([huge]).read("episode.json"), /inspector limit/);
});

test("malformed hashes, tool timing, negative pre-start timestamps, and bad NPZ fail cleanly", async () => {
  const editJson = (target: string, mutate: (obj: Record<string, unknown>) => void) => async (path: string) => {
    const data = await fixture(path);
    if (path !== target) return data;
    const obj = JSON.parse(new TextDecoder().decode(data)) as Record<string, unknown>;
    mutate(obj);
    return new TextEncoder().encode(JSON.stringify(obj)).buffer;
  };
  await assert.rejects(readStrokeEpisode(async path => {
    const data = await fixture(path);
    if (!path.endsWith(".json")) return data;
    const obj = JSON.parse(new TextDecoder().decode(data)) as Record<string, unknown>;
    if (path === "episode.site-instance.json") delete obj.content_sha256;
    if (path === "episode.deposition-store.json") delete obj.site_instance_sha256;
    if (path === "episode.json") delete (obj.children as Record<string, unknown>).site_instance;
    return new TextEncoder().encode(JSON.stringify(obj)).buffer;
  }, anatomy), /same episode/);
  await assert.rejects(readStrokeEpisode(editJson("episode.json", epJson => {
    (epJson.streams as { tool: { rate_hz: number } }).tool.rate_hz = 0;
  }), anatomy), /Invalid tool stream timing/);
  await assert.rejects(readStrokeEpisode(editJson("episode.json", epJson => {
    epJson.t0_s = 13.377;
  }), anatomy), /outside recorded tool stream/);
  assert.throws(() => columns(new Uint8Array(16).buffer, ["s_m"]));
});
