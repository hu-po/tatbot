import * as THREE from "three";
import { summarizePrior, type AnatomyField, type PriorSummary } from "./anatomy.ts";
import { base64ToBytes } from "./art.ts";
import { BODY_SPEC, MID_FACE_COUNT } from "./body.ts";
import { buildDecal, type DecalParams } from "./decal.ts";
import { faceVertexIndices } from "./anchor.ts";

export const MAX_REPLAY_BYTES = 64 * 1024 ** 2;
export interface ReplayFrame {
  time: number;
  state: "measured" | "lost" | "gap";
  roll: Record<string, string>;
  lostJoints: string[];
  faces: Uint16Array;
  xyz: Float32Array;
}

function parseFrame(value: unknown): ReplayFrame {
  if (!value || typeof value !== "object" || Array.isArray(value)) throw Error("Invalid pose frame.");
  const frame = value as Record<string, unknown>;
  const { state, time_ms: time } = frame;
  if (typeof time !== "number" || !Number.isFinite(time) || time < 0) throw Error("Invalid replay timestamp.");
  if (state === "gap") {
    if (frame.faces !== undefined || frame.xyz !== undefined || frame.roll !== undefined || frame.lost_joints !== undefined)
      throw Error("Gap frame cannot carry pose data.");
    return { time, state, roll: {}, lostJoints: [], faces: new Uint16Array(), xyz: new Float32Array() };
  }
  if (state !== "lost" && state !== "measured") throw Error("Unknown replay frame state.");
  if (typeof frame.faces !== "string" || typeof frame.xyz !== "string" || !frame.roll ||
      typeof frame.roll !== "object" || Array.isArray(frame.roll) ||
      !Object.values(frame.roll).every(v => typeof v === "string")) throw Error("Invalid pose frame.");
  if (state === "lost" && Object.values(frame.roll).some(v => v !== "lost"))
    throw Error("Lost frame cannot report supported limb roll.");
  if (!Array.isArray(frame.lost_joints) || !frame.lost_joints.every(n => typeof n === "string"))
    throw Error("Missing joint visibility in replay.");
  const faceBytes = base64ToBytes(frame.faces), xyzBytes = base64ToBytes(frame.xyz);
  if (faceBytes.byteLength % 2 || xyzBytes.byteLength % 4) throw Error("Invalid sparse SOMA triangles.");
  const faces = new Uint16Array(faceBytes.buffer), xyz = new Float32Array(xyzBytes.buffer);
  if (faces.length > MID_FACE_COUNT || xyz.length !== faces.length * 9 || (state === "lost" && faces.length) ||
      faces.some((v, i) => v >= MID_FACE_COUNT || (i > 0 && v <= faces[i - 1])) || !xyz.every(Number.isFinite))
    throw Error("Invalid sparse SOMA triangles.");
  return { time, state, faces, xyz, lostJoints: frame.lost_joints, roll: frame.roll as Record<string, string> };
}

export function parseReplay(text: string): ReplayFrame[] {
  if (text.length > MAX_REPLAY_BYTES || (text.length > MAX_REPLAY_BYTES / 3 && new Blob([text]).size > MAX_REPLAY_BYTES))
    throw Error("Select a replay under 64 MiB.");
  const value = JSON.parse(text);
  const body = value?.body;
  if (value?.schema !== "inkmap-pose-replay/1" || body?.topology_sha256 !== BODY_SPEC.topologySha256 ||
      body.rest_surface_sha256 !== BODY_SPEC.restSurfaceSha256 || body.identity_sha256 !== BODY_SPEC.identitySha256 ||
      body.model_spec_id !== BODY_SPEC.id || body.model_spec_sha256 !== BODY_SPEC.modelSpecSha256 ||
      body.asset_sha256 !== BODY_SPEC.assetSha256) throw Error("Replay must address Inkmap’s canonical SOMA body.");
  if (!Array.isArray(value.frames) || !value.frames.length) throw Error("Empty replay.");
  const frames: ReplayFrame[] = value.frames.map(parseFrame);
  if (frames[0].time !== 0 || frames.some((f, i) => i > 0 && frames[i - 1].time >= f.time))
    throw Error("Replay frames must be in time order.");
  return frames;
}

/** Bind each clipped artwork corner once, using the editor's rest chart and UVs. */
export function bindArtwork(rest: THREE.BufferGeometry, params: DecalParams) {
  const { geometry, triangleFaces, chartFaces } = buildDecal(rest, rest, params);
  const position = geometry.getAttribute("position"), uv = geometry.getAttribute("uv");
  const weights = new Float32Array(position.count * 3);
  const triangle = new THREE.Triangle(), point = new THREE.Vector3(), bary = new THREE.Vector3();
  triangleFaces.forEach((face, i) => {
    const [a, b, c] = faceVertexIndices(rest, face);
    triangle.setFromAttributeAndIndices(rest.getAttribute("position"), a, b, c);
    for (let j = 3 * i; j < 3 * i + 3; ++j) {
      triangle.getBarycoord(point.fromBufferAttribute(position, j), bary);
      bary.toArray(weights, 3 * j);
    }
  });
  const uvs = Float32Array.from(uv.array);
  const paths = triangleFaces.map((_, i) => {
    const [u0, v0, u1, v1, u2, v2] = uvs.subarray(6 * i, 6 * i + 6);
    return `M${u0},${1 - v0}L${u1},${1 - v1} ${u2},${1 - v2}Z`;
  });
  geometry.dispose();
  return { triangleFaces, chartFaces, weights, uvs, paths };
}

/** Missing chart faces have only an artwork-space address, never a world position. */
export function poseArtwork(patch: ReturnType<typeof bindArtwork>, frame: ReplayFrame) {
  const rows = new Map<number, number>();
  frame.faces.forEach((face, row) => rows.set(face, row));
  const positions: number[] = [], uvs: number[] = [];
  const covered: string[] = [], missing: string[] = [];
  patch.triangleFaces.forEach((face, i) => {
    const row = rows.get(face);
    const uv = patch.uvs.subarray(6 * i, 6 * i + 6);
    if (row === undefined) {
      missing.push(patch.paths[i]);
      return;
    }
    covered.push(patch.paths[i]);
    for (let j = 0; j < 3; ++j) {
      const w = 9 * i + 3 * j;
      for (let axis = 0; axis < 3; ++axis) {
        const a = 9 * row + axis;
        positions.push(patch.weights[w] * frame.xyz[a] + patch.weights[w + 1] * frame.xyz[a + 3] +
          patch.weights[w + 2] * frame.xyz[a + 6]);
      }
    }
    uvs.push(...uv);
  });
  // Tissue readouts consume these canonical IDs, also when the patch is partial.
  const supportedFaces = patch.chartFaces.filter(id => rows.has(id));
  return { positions, uvs, supportedFaces, supportedPath: covered.join(""), missingPath: missing.join("") };
}

export interface ReplayPrior {
  patchFaces: number;
  supportedFaces: number;
  unknownFaces: number;
  prior: PriorSummary | null;
}

/**
 * Rest-body tissue prior on the canonical SOMA faces supported in this exposure.
 * Clears (returns null) on gap or lost frames; unsupported patch faces count as
 * unknown and never enter any tissue-share denominator.
 */
export function replayTissuePrior(
  field: AnatomyField,
  frame: Pick<ReplayFrame, "state">,
  supportedFaces: readonly number[],
  patchFaceCount: number,
): ReplayPrior | null {
  if (frame.state !== "measured" || patchFaceCount <= 0) return null;
  if (supportedFaces.length > patchFaceCount) throw Error("Supported face count exceeds patch faces.");
  const unknownFaces = patchFaceCount - supportedFaces.length;
  return {
    patchFaces: patchFaceCount,
    supportedFaces: supportedFaces.length,
    unknownFaces,
    prior: supportedFaces.length ? summarizePrior(field, supportedFaces) : null,
  };
}
