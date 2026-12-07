import { BODY_SPEC, MID_FACE_COUNT } from "./body.ts";
import { sha256Hex } from "./sha256.ts";

export const BACKING = ["unmapped", "bone", "tendon", "muscle", "fat"] as const;
export type BackingClass = typeof BACKING[number];
export interface FacePrior {
  mapped: boolean;
  backing: BackingClass;
  rayMm: number | null;
  nearestMm: number | null;
  boneLowConfidence: boolean;
  nerveDistanceMm: number | null;
  insideCorridor: boolean;
}
export type AnatomyField = (face: number) => FacePrior;

const RECORD_BYTES = 10;
export const fieldSize = MID_FACE_COUNT * RECORD_BYTES;
const MISSING = 0xffff;
// Layout <HHHBBH. These validity bits are independent of the packed nerve confidence bit.
const MAPPED = 1, VALID_RAY = 2, VALID_BACKING = 4, LOW_CONFIDENCE = 16, VALID_NERVE = 128;
const NERVE_DISTANCE = 0x7fff, NERVE_LOW_CONFIDENCE = 0x8000;
const FETCH_TIMEOUT_MS = 15_000;
export const anatomyPath = `bodies/anatomy/${BODY_SPEC.id}.anatomy`;

/** Packed SOMA face records shared by placement and recorded-stroke inspection. */
export async function readAnatomy(bytes: ArrayBuffer, hash: string): Promise<AnatomyField> {
  if (bytes.byteLength !== fieldSize || await sha256Hex(bytes) !== hash)
    throw new Error("The tissue field size or digest differs from its record.");
  const view = new DataView(bytes);
  return face => {
    const at = face * RECORD_BYTES;
    const flags = view.getUint8(at + 7);
    const mapped = Boolean(flags & MAPPED);
    if (!mapped) {
      return {
        mapped: false, backing: "unmapped", rayMm: null, nearestMm: null,
        boneLowConfidence: false, nerveDistanceMm: null, insideCorridor: false,
      };
    }
    const ray = view.getUint16(at, true);
    const nearest = view.getUint16(at + 2, true);
    const nerve = view.getUint16(at + 8, true);
    const hasNerve = Boolean(flags & VALID_NERVE) && nerve !== MISSING && (nerve & NERVE_DISTANCE) < NERVE_DISTANCE;
    return {
      mapped: true,
      backing: flags & VALID_BACKING ? BACKING[view.getUint8(at + 6)] ?? "unmapped" : "unmapped",
      rayMm: (flags & VALID_RAY) && ray !== MISSING ? ray / 10 : null,
      nearestMm: nearest !== MISSING ? nearest / 10 : null,
      boneLowConfidence: Boolean(flags & LOW_CONFIDENCE),
      nerveDistanceMm: hasNerve ? (nerve & NERVE_DISTANCE) / 10 : null,
      insideCorridor: hasNerve && Boolean(nerve & NERVE_LOW_CONFIDENCE),
    };
  };
}

/** Verify full body and payload bindings before decoding the packed records. */
export function validateAnatomyManifest(manifest: unknown): string {
  const m = manifest as {
    schema?: unknown; authority?: unknown;
    body?: Record<string, unknown>; payload?: Record<string, unknown>;
  } | null;
  const sha = m?.payload?.sha256;
  if (!m || typeof m !== "object" || m.schema !== "tatbot.body-anatomy/1" || m.authority !== "prior_only" ||
      m.body?.model_spec_id !== BODY_SPEC.id ||
      m.body?.model_spec_sha256 !== BODY_SPEC.modelSpecSha256 ||
      m.body?.identity_sha256 !== BODY_SPEC.identitySha256 ||
      m.body?.topology_sha256 !== BODY_SPEC.topologySha256 ||
      m.body?.rest_surface_sha256 !== BODY_SPEC.restSurfaceSha256 ||
      m.body?.asset_sha256 !== BODY_SPEC.assetSha256 ||
      m.payload?.layout !== "<HHHBBH" || m.payload?.endian !== "little" || m.payload?.unit_mm !== 0.1 ||
      m.payload?.face_count !== MID_FACE_COUNT || m.payload?.record_bytes !== RECORD_BYTES ||
      m.payload?.byte_length !== fieldSize || m.payload?.sentinel !== MISSING ||
      typeof sha !== "string" || !/^[0-9a-f]{64}$/.test(sha))
    throw new Error("The tissue field does not match the reference body or face format.");
  return sha;
}

function abortReason(signal: AbortSignal): Error {
  return signal.reason instanceof Error ? signal.reason : new Error("Tissue field request aborted.");
}

function withAbort<T>(promise: Promise<T>, signal?: AbortSignal): Promise<T> {
  if (!signal) return promise;
  if (signal.aborted) return Promise.reject(abortReason(signal));
  return new Promise<T>((resolve, reject) => {
    const onAbort = () => reject(abortReason(signal));
    signal.addEventListener("abort", onAbort, { once: true });
    promise.then(
      value => { signal.removeEventListener("abort", onAbort); resolve(value); },
      error => { signal.removeEventListener("abort", onAbort); reject(signal.aborted ? abortReason(signal) : error); },
    );
  });
}

async function asset(extension: string, signal?: AbortSignal) {
  const response = await withAbort(fetch(`${anatomyPath}.${extension}`, { signal }), signal);
  if (!response.ok) throw new Error(`Tissue field unavailable (HTTP ${response.status}).`);
  return response;
}

async function loadField(signal?: AbortSignal) {
  const [manifest, bytes] = await Promise.all([
    asset("json", signal).then(r => withAbort(r.json(), signal)),
    asset("bin", signal).then(r => withAbort(r.arrayBuffer(), signal)),
  ]);
  return readAnatomy(bytes, validateAnatomyManifest(manifest));
}

let cached: AnatomyField | undefined;
let pending: { promise: Promise<AnatomyField>; controller: AbortController; callers: number } | undefined;

export function placementAnatomy(signal?: AbortSignal, timeoutMs = FETCH_TIMEOUT_MS): Promise<AnatomyField> {
  if (cached) return Promise.resolve(cached);
  if (!pending) {
    const controller = new AbortController();
    const timer = setTimeout(() => controller.abort(new Error("Tissue field request timed out.")), timeoutMs);
    const entry = {
      controller,
      callers: 0,
      promise: loadField(controller.signal).then(loaded => {
        cached = loaded;
        return loaded;
      }).finally(() => {
        clearTimeout(timer);
        if (pending === entry) pending = undefined;
      }),
    };
    pending = entry;
  }
  const current = pending;
  current.callers++;
  if (signal) {
    const release = () => {
      current.callers--;
      // Defer abort by one microtask so React StrictMode's synchronous remount shares one fetch.
      queueMicrotask(() => {
        if (pending === current && current.callers === 0)
          current.controller.abort(new Error("Tissue field request cancelled."));
      });
    };
    if (signal.aborted) release();
    else signal.addEventListener("abort", release, { once: true });
  }
  return current.promise;
}

function depths(values: (number | null)[]) {
  const known = values.filter((mm): mm is number => mm !== null).sort((a, b) => a - b);
  if (!known.length) return null;
  const lower = Math.floor((known.length - 1) / 2), upper = Math.floor(known.length / 2);
  return { min: known[0], median: (known[lower] + known[upper]) / 2, count: known.length };
}

/** Keep small nonzero minorities visible and reserve 100% for complete coverage. */
export function formatFaceShare(count: number, total: number) {
  if (total <= 0) return "0/0 (0%)";
  const rounded = Math.round(100 * count / total);
  let percent = String(rounded);
  if (count > 0 && rounded === 0) percent = "<1";
  if (count < total && rounded === 100) percent = ">99";
  return `${count}/${total} (${percent}%)`;
}

/** Each face clipped by the art rectangle counts once, independent of clipped area. */
export function summarizePrior(field: AnatomyField, faces: readonly number[]) {
  const rows = faces.map(field);
  const backing = Object.fromEntries(BACKING.map(name => [name, rows.filter(row => row.backing === name).length]));
  return {
    total: rows.length, backing,
    unmapped: rows.filter(row => !row.mapped).length,
    ray: depths(rows.map(row => row.rayMm)),
    nearest: depths(rows.map(row => row.nearestMm)),
    nerveMapped: rows.filter(row => row.nerveDistanceMm !== null).length,
    corridor: rows.filter(row => row.insideCorridor).length,
    boneLow: rows.filter(row => row.boneLowConfidence).length,
    eitherLow: rows.filter(row => row.boneLowConfidence || row.insideCorridor).length,
  };
}

export type PriorSummary = ReturnType<typeof summarizePrior>;
