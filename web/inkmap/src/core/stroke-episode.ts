import { MID_FACE_COUNT, REFERENCE_IDENTITY_SHA256, TOPOLOGY_SHA256 } from "./body.ts";
import { readAnatomy, type AnatomyField } from "./anatomy.ts";
import type { Anchor } from "./anchor.ts";
import { columns } from "./episode-arrays.ts";
import { sha256Hex } from "./sha256.ts";
import { poseRecord } from "./pose.ts";
import type { Vec2 } from "./unfold.ts";

type Read = (name: string) => Promise<ArrayBuffer>;
export interface Stroke { id: string; points_m: Vec2[] }
export interface Deposit extends Anchor { needle: number; cycle: number; time: number; stroke: number }
export interface Strike { needle: number; cycle: number; time: number; stroke: number; backingMm: number; arc: number | null }
export interface FaceSupport { fallback: boolean; mm: number | null; tissue: string }

type Columns = ReturnType<typeof columns>;
type Anatomy = (hash: string) => Promise<ArrayBuffer>;
interface Backing { authority: string; payload_sha256: string | null; anchor_fallback: { value: number } | null }

const MAX_JSON_BYTES = 16_000_000;
const MAX_SIDECAR_BYTES = 128_000_000;

/** A run has one selected episode. Batch CLI records have inputs beside
 * batch/, and campaign records can have inputs beside the episode itself. */
export function episodeFiles(files: File[]) {
  const paths = new Map(files.map(f => [f.webkitRelativePath.split("/").slice(1).join("/"), f]));
  const headers = [...paths.keys()].filter(path => path.split("/").pop() === "episode.json");
  if (headers.length !== 1) throw new Error("Select one scenario folder containing an episode and its inputs.");
  const folder = headers[0].slice(0, -"episode.json".length);
  const parent = folder.slice(0, -1).split("/").slice(0, -1).join("/");
  const inputs = paths.has(folder + "inputs/scenario.json") ? folder : parent && parent + "/";
  const read: Read = async name => {
    const file = paths.get((name.startsWith("inputs/") ? inputs : folder) + name);
    if (!file) throw new Error(`Missing ${name}. Select the scenario folder containing inputs/.`);
    const limit = name.endsWith(".npz") ? MAX_SIDECAR_BYTES : MAX_JSON_BYTES;
    if (file.size > limit) throw new Error(`${name} exceeds the ${limit / 1_000_000} MB inspector limit.`);
    return file.arrayBuffer();
  };
  return { read, anatomyFile: paths.get(folder + "mhr-soma-v1.anatomy.bin") };
}

async function faceSupports(backing: Backing | undefined, anatomy: Anatomy) {
  let field: AnatomyField | null = null;
  if (backing?.payload_sha256) {
    const bytes = await anatomy(backing.payload_sha256);
    try { field = await readAnatomy(bytes, backing.payload_sha256); }
    catch { throw new Error("Add the recording’s matching mhr-soma-v1.anatomy.bin to the selected folder."); }
  }
  return (face: number): FaceSupport | null => {
    if (backing?.authority !== "prior_only") return null;
    const row = field?.(face);
    const tissue = row?.backing ?? "unmapped";
    if (row && row.rayMm !== null && !row.boneLowConfidence) return { fallback: false, tissue, mm: row.rayMm };
    const anchorM = backing.anchor_fallback?.value;
    return { fallback: true, tissue, mm: typeof anchorM === "number" && Number.isFinite(anchorM) ? anchorM * 1000 : null };
  };
}

function toolClock(tool: Columns, start: number, rate: number) {
  if (!Number.isFinite(start) || !Number.isFinite(rate) || rate <= 0) throw new Error("Invalid tool stream timing.");
  const arc = tool("s_m", "<f8");
  const stroke = tool("stroke", "<i4");
  const theta = tool("theta", "<f8");
  if (theta.length !== arc.length || stroke.length !== arc.length) throw new Error("Misaligned tool columns.");
  return (time: number) => {
    const pos = (time - start) * rate;
    const upper = Math.max(0, Math.ceil(pos - 1e-9));
    if (!Number.isFinite(pos) || pos < -1e-9 || upper >= arc.length) throw new Error("Event outside recorded tool stream.");
    const lo = Math.max(0, upper - 1), fraction = Math.min(1, Math.max(0, pos - lo));
    return { stroke: stroke[upper], arc: arc[upper], cycle: Math.floor((theta[lo] + fraction * (theta[upper] - theta[lo])) / (2 * Math.PI)) };
  };
}

function wetDeposits(ink: Columns, sample: ReturnType<typeof toolClock>, owner: (time: number) => number) {
  const faces = ink("face", "<i4");
  const bary = ink("bary", "<f8", 3);
  const volume = ink("volume_m3", "<f8");
  const depTimes = ink("t_s", "<f8"), depNeedles = ink("needle", "<u2");
  if (bary.length !== faces.length * 3 || [volume, depTimes, depNeedles].some(c => c.length !== faces.length))
    throw new Error("Misaligned deposit columns.");
  const deposits: Deposit[] = [];
  faces.forEach((face, i) => {
    const weights: [number, number, number] = [bary[i * 3], bary[i * 3 + 1], bary[i * 3 + 2]];
    if (face < 0 || face >= MID_FACE_COUNT || weights.some(w => !Number.isFinite(w) || w < -1e-7) ||
        Math.abs(weights[0] + weights[1] + weights[2] - 1) > 1e-6)
      throw new Error("Invalid deposit address.");
    if (volume[i] > 0) deposits.push({ face, barycentric: weights,
      needle: depNeedles[i], time: depTimes[i], cycle: sample(depTimes[i]).cycle, stroke: owner(depTimes[i]) });
  });
  return deposits;
}

/** Resolve ink and strikes to a dispatched stroke, including aborted attempts. */
function attempts(strokes: Stroke[], kinds: string[], times: number[], ops: string[]) {
  const windows: { stroke: number; start: number; end: number }[] = [];
  const active = new Map<string, typeof windows[number]>();
  kinds.forEach((kind, i) => {
    const id = ops[i];
    if (kind === "sent") {
      const stroke = strokes.findIndex(s => s.id === id);
      if (stroke < 0) return;
      const window = { stroke, start: times[i], end: Infinity };
      const previous = active.get(id);
      if (previous) previous.end = times[i];
      active.set(id, window);
      windows.push(window);
    } else if (kind === "done" || kind === "aborted") {
      const window = active.get(id);
      if (window) window.end = times[i];
      active.delete(id);
    }
  });
  return (time: number) => windows.find(w => time >= w.start && time <= w.end)?.stroke ?? -1;
}

export async function readStrokeEpisode(read: Read, anatomy: Anatomy) {
  async function checked(path: string, hash: string) {
    const bytes = await read(path);
    if (await sha256Hex(bytes) !== hash) throw new Error(`Recorded digest differs for ${path}.`);
    return bytes;
  }
  const json = (bytes: ArrayBuffer) => JSON.parse(new TextDecoder().decode(bytes));
  const [ep, site, store, scene] = await Promise.all([
    "episode.json", "episode.site-instance.json", "episode.deposition-store.json", "inputs/scenario.json",
  ].map(async name => json(await read(name))));
  if (ep.kind !== "episode" || ep.driver !== "batch" || scene.anchor !== "body" || scene.design?.source !== "program" ||
      scene.identity?.params?.identity_sha256 !== REFERENCE_IDENTITY_SHA256 ||
      store.topology_id !== TOPOLOGY_SHA256 || site.topology_id !== TOPOLOGY_SHA256)
    throw new Error("Choose a staged-program batch episode on the reference SOMA body.");
  if (typeof site.content_sha256 !== "string" || !site.content_sha256 ||
      typeof store.content_sha256 !== "string" || !store.content_sha256 ||
      typeof scene.content_sha256 !== "string" || !scene.content_sha256 ||
      ep.children?.site_instance !== site.content_sha256 || ep.children?.deposition_store !== store.content_sha256 ||
      store.site_instance_sha256 !== site.content_sha256 ||
      ep.scenario_sha256 !== scene.content_sha256 || store.scenario_sha256 !== scene.content_sha256)
    throw new Error("The site, scenario and deposition store must belong to the same episode.");
  poseRecord(scene.pose_id);
  const [program, events, tool, ink] = await Promise.all([
    checked("inputs/program.json", ep.program_sha256).then(json),
    checked("episode.events.npz", ep.sidecars?.events?.sha256).then(bytes => columns(bytes, ["kind", "needle", "t_s", "text", "value"])),
    checked("episode.tool.npz", ep.sidecars?.tool?.sha256).then(bytes => columns(bytes, ["stroke", "s_m", "theta"])),
    checked("episode.deposition-store.events.npz", store.sidecars?.events?.sha256)
      .then(bytes => columns(bytes, ["face", "bary", "volume_m3", "t_s", "needle"])),
  ]);
  if (!Array.isArray(program?.ops)) throw new Error("The program has no stroke.");
  const strokes: Stroke[] = program.ops.filter((op: { op?: string }) => op?.op === "stroke");
  const support = await faceSupports(site.body_backing, anatomy);
  const sample = toolClock(tool, ep.t0_s, ep.streams?.tool?.rate_hz);
  const kinds = events("kind", "<u2"), times = events("t_s", "<f8"), needles = events("needle", "<i2");
  const opCodes = events("text", "<u4"), values = events("value", "<f8");
  if ([times, needles, opCodes, values].some(c => c.length !== kinds.length)) throw new Error("Misaligned event columns.");
  if (!strokes.length || strokes.some(s => !Array.isArray(s.points_m) || s.points_m.length < 2))
    throw new Error("The program has no stroke.");
  const owner = attempts(strokes, kinds.map(k => ep.event_kinds[k]), times, opCodes.map(i => ep.strings[i]));
  const strikes: Strike[] = [];
  kinds.forEach((kind, i) => {
    if (ep.event_kinds[kind] !== "strike") return;
    const time = times[i], toolSample = sample(time), stroke = owner(time);
    strikes.push({ time, needle: needles[i], stroke, cycle: toolSample.cycle, backingMm: values[i] * 1000,
      arc: stroke === toolSample.stroke && Number.isFinite(toolSample.arc) ? toolSample.arc : null });
  });
  const deposits = wetDeposits(ink, sample, owner);
  return { name: String(scene.golden_id), seed: Number(ep.seed), pose: String(scene.pose_id),
    anchor: scene.placement.anchor as Anchor, rotation: Number(scene.placement.rotation_rad), strokes, strikes, deposits, support };
}
export type StrokeEpisode = Awaited<ReturnType<typeof readStrokeEpisode>>;
