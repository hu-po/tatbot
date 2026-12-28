// Build the inklang region atlas for a body: label every skin face with a
// leaf site id + laterality, deterministically, from geometry alone.
//
//   node --experimental-strip-types tools/build_atlas.ts
//
// Writes public/bodies/<body-id>.regions.json and prints a per-region audit.
// The atlas is data, not code: this tool is one way to author it (geometric
// rules on the exported GLB); a Blender vertex-group pass can replace any
// region later by writing the same file. Frame facts (checked at runtime):
// app frame is Z-up, the body faces -Y, anatomical LEFT is +X (EyeL is at
// +x). Face order matches src/core/body.ts exactly because this tool calls
// the same buildSkin on the same GLB.
import { readFileSync, writeFileSync } from "node:fs";
import * as THREE from "three";
import { GLTFLoader } from "three/examples/jsm/loaders/GLTFLoader.js";
import { buildRegionRecords } from "../src/core/atlas.ts";
import {
  BODY_SPEC,
  buildSkin,
  canonicalSurfaceBytes,
  canonicalTopologyBytes,
} from "../src/core/body.ts";
import { sha256Hex } from "../src/core/sha256.ts";
import { INKLANG_VERSION, SITES } from "../src/core/inklang/lexicon.ts";
import { ATLAS_SCHEMA_VERSION } from "../src/core/inklang/types.ts";

const POSE_CATALOG = JSON.parse(
  readFileSync(new URL("../../../config/inkmap/body-poses.json", import.meta.url), "utf8"),
);
const ELIGIBILITY = JSON.parse(
  readFileSync(new URL("../../../config/body-models/mhr-soma-v1/eligibility.json", import.meta.url), "utf8"),
);
const SUPPORTED_SITES = new Set<string>(ELIGIBILITY.initial_supported_domain.sites);

const spec = BODY_SPEC;
const bytes = readFileSync(new URL(`../public/${spec.path}`, import.meta.url));
const buf = bytes.buffer.slice(bytes.byteOffset, bytes.byteOffset + bytes.byteLength);
const gltf = await new GLTFLoader().parseAsync(buf, "");
const skin = buildSkin(gltf.scene);
const pos = skin.geometry.getAttribute("position") as THREE.BufferAttribute;
const nFaces = pos.count / 3;
const bodyFaces = nFaces;

// Per-face centroid and flat normal, in the app (Z-up) frame.
const C = new Float32Array(nFaces * 3);
const N = new Float32Array(nFaces * 3);
{
  const a = new THREE.Vector3(), b = new THREE.Vector3(), c = new THREE.Vector3();
  const ab = new THREE.Vector3(), ac = new THREE.Vector3(), n = new THREE.Vector3();
  for (let f = 0; f < nFaces; f++) {
    a.fromBufferAttribute(pos, 3 * f); b.fromBufferAttribute(pos, 3 * f + 1); c.fromBufferAttribute(pos, 3 * f + 2);
    C[3 * f] = (a.x + b.x + c.x) / 3; C[3 * f + 1] = (a.y + b.y + c.y) / 3; C[3 * f + 2] = (a.z + b.z + c.z) / 3;
    n.copy(ab.subVectors(b, a)).cross(ac.subVectors(c, a)).normalize();
    N[3 * f] = n.x; N[3 * f + 1] = n.y; N[3 * f + 2] = n.z;
  }
}
const minZ = skin.bbox.min.z;
const cx = (f: number) => C[3 * f], cy = (f: number) => C[3 * f + 1], cz = (f: number) => C[3 * f + 2] - minZ;
const nx = (f: number) => N[3 * f], ny = (f: number) => N[3 * f + 1], nz = (f: number) => N[3 * f + 2];

// Frame sanity for the reviewed Tatbot axes: left is +X, front is -Y, up is +Z.
{
  if (!(skin.bbox.max.x > 0 && skin.bbox.min.x < 0 && skin.bbox.max.z > skin.bbox.min.z)) {
    throw new Error("frame check: left/right or up sentinel failed");
  }
  const topFaces = Array.from({ length: nFaces }, (_, face) => face).filter((face) => cz(face) > 0.82 * (skin.bbox.max.z - minZ));
  if (Math.min(...topFaces.map(cy)) >= 0) throw new Error("frame check: facial surface is not toward -y");
}

const H = skin.bbox.max.z - minZ;
// SOMA reference rest joints in metres (tatbot_surface/_rest_joints.py).
// Refer to the head's midline for facial landmarks and to shoulder joints
// for torso width. The bounding box extends out to both fingertips.
const eyeZ = 0.61831, headX = -0.00178, jawZ = 0.56657;
const shoulderHalf = 0.17935, shoulderZ = 0.4166;

// Stable semantic landmarks for the reviewed reference identity. Fractions
// are checked against the generated joint audit, not inherited mesh vertices.
const crotchZ = 0.55 * H;
const shoulderLineZ = 0.82 * H;
const neckZ = 0.85 * H;
const chinZ = 0.491 - minZ;
const isArm = (f: number): "left" | "right" | null => {
  if (cz(f) < 0.74 * H || cz(f) > 0.87 * H || Math.abs(cx(f)) < 0.09 * H) return null;
  if (cx(f) > 0) return "left";
  if (cx(f) < 0) return "right";
  return null;
};

// Face adjacency (shared edge, keyed by rounded vertex positions): the arm
// bends at the elbow, so a straight-chord parameter under-measures the distal
// end — the arm coordinate must be geodesic along the surface.
const adj: number[][] = Array.from({ length: nFaces }, () => []);
{
  const edgeOwner = new Map<string, number>();
  const vkey = (i: number) => `${Math.round(pos.getX(i) * 1e5)},${Math.round(pos.getY(i) * 1e5)},${Math.round(pos.getZ(i) * 1e5)}`;
  for (let f = 0; f < nFaces; f++) {
    const k = [vkey(3 * f), vkey(3 * f + 1), vkey(3 * f + 2)];
    for (let e = 0; e < 3; e++) {
      const ek = [k[e], k[(e + 1) % 3]].sort().join("|");
      const other = edgeOwner.get(ek);
      if (other === undefined) edgeOwner.set(ek, f);
      else if (other !== f) { adj[f].push(other); adj[other].push(f); }
    }
  }
}

/** Multi-source Dijkstra over face centroids within an allowed face set. */
function geodesic(sources: number[], allowed: Set<number>): Map<number, number> {
  const dist = new Map<number, number>();
  // Binary min-heap of [d, face].
  const heap: [number, number][] = [];
  const push = (d: number, f: number) => {
    heap.push([d, f]);
    let i = heap.length - 1;
    while (i > 0) {
      const p = (i - 1) >> 1;
      if (heap[p][0] <= heap[i][0]) break;
      [heap[p], heap[i]] = [heap[i], heap[p]]; i = p;
    }
  };
  const pop = (): [number, number] => {
    const top = heap[0], last = heap.pop()!;
    if (heap.length) {
      heap[0] = last;
      let i = 0;
      for (;;) {
        const l = 2 * i + 1, r = l + 1;
        let m = i;
        if (l < heap.length && heap[l][0] < heap[m][0]) m = l;
        if (r < heap.length && heap[r][0] < heap[m][0]) m = r;
        if (m === i) break;
        [heap[m], heap[i]] = [heap[i], heap[m]]; i = m;
      }
    }
    return top;
  };
  for (const s of sources) { dist.set(s, 0); push(0, s); }
  while (heap.length) {
    const [d, f] = pop();
    if (d > (dist.get(f) ?? Infinity)) continue;
    for (const g of adj[f]) {
      if (!allowed.has(g)) continue;
      const w = Math.hypot(cx(g) - cx(f), cy(g) - cy(f), cz(g) - cz(f));
      const nd = d + w;
      if (nd < (dist.get(g) ?? Infinity)) { dist.set(g, nd); push(nd, g); }
    }
  }
  return dist;
}

// Arm coordinate per side: t = geodesic distance from the shoulder end,
// normalized by the arm's own maximum (the fingertip).
function armParam(side: "left" | "right") {
  const faces: number[] = [];
  for (let f = 0; f < bodyFaces; f++) if (isArm(f) === side) faces.push(f);
  const allowed = new Set(faces);
  // The band-cut arm set can carry disconnected slivers near the armpit; the
  // shoulder seed must come from the arm's LARGEST connected component, or
  // the geodesic never leaves the sliver.
  const compOf = new Map<number, number>();
  let nComps = 0;
  for (const f of faces) {
    if (compOf.has(f)) continue;
    const id = nComps++;
    const stack = [f];
    compOf.set(f, id);
    while (stack.length) {
      const g = stack.pop()!;
      for (const h of adj[g]) if (allowed.has(h) && !compOf.has(h)) { compOf.set(h, id); stack.push(h); }
    }
  }
  const sizes = new Array(nComps).fill(0);
  for (const id of compOf.values()) sizes[id]++;
  const mainId = sizes.indexOf(Math.max(...sizes));
  const main = faces.filter((f) => compOf.get(f) === mainId);
  const shoulderX = Math.min(...main.map((f) => Math.abs(cx(f))));
  const sources = main.filter((f) => Math.abs(cx(f)) < shoulderX + 0.02 * H);
  const dist = geodesic(sources, allowed);
  let max = 0;
  for (const d of dist.values()) max = Math.max(max, d);
  if (!(max > 0)) throw new Error(`arm ${side}: geodesic collapsed (0 reach)`);
  const t = new Map<number, number>();
  for (const f of main) t.set(f, dist.get(f)! / max);
  // Stray-sliver faces borrow the parameter of the euclidean-nearest main face.
  for (const f of faces) {
    if (t.has(f)) continue;
    let best = main[0], bd = Infinity;
    for (const g of main) {
      const d = (cx(f) - cx(g)) ** 2 + (cy(f) - cy(g)) ** 2 + (cz(f) - cz(g)) ** 2;
      if (d < bd) { bd = d; best = g; }
    }
    t.set(f, t.get(best)!);
  }
  return { faces, t };
}
const arms = { left: armParam("left"), right: armParam("right") };

// ---------------------------------------------------------------------------
// Joint calibration (inklang v0.3): joints are GIRTH MINIMA, not guessed
// fractions — the arm narrows at the elbow between the bicep and forearm
// bulges and bottoms out at the wrist; the leg at the knee and ankle. The
// v0.2 guessed bands put "elbow" ~14 cm distal of the real elbow.
function faceArea(f: number): number {
  const ax = pos.getX(3 * f), ay = pos.getY(3 * f), az = pos.getZ(3 * f);
  const bx1 = pos.getX(3 * f + 1) - ax, by1 = pos.getY(3 * f + 1) - ay, bz1 = pos.getZ(3 * f + 1) - az;
  const cx1 = pos.getX(3 * f + 2) - ax, cy1 = pos.getY(3 * f + 2) - ay, cz1 = pos.getZ(3 * f + 2) - az;
  const ix = by1 * cz1 - bz1 * cy1, iy = bz1 * cx1 - bx1 * cz1, iz = bx1 * cy1 - by1 * cx1;
  return 0.5 * Math.hypot(ix, iy, iz);
}

/** Area-per-bin girth profile over `coord(f)` ∈ [lo,hi]; returns the coord of
 *  the most PROMINENT local minimum inside the window — overall limb taper
 *  makes the plain minimum useless (it just finds a window edge). */
function girthMin(faces: number[], coord: (f: number) => number, lo: number, hi: number, winLo: number, winHi: number): number | null {
  const BINS = 60;
  const area = new Array(BINS).fill(0);
  for (const f of faces) {
    const t = (coord(f) - lo) / (hi - lo);
    if (t < 0 || t >= 1) continue;
    area[Math.floor(t * BINS)] += faceArea(f);
  }
  const sm = area.map((_, i) => (area[Math.max(0, i - 1)] + area[i] + area[Math.min(BINS - 1, i + 1)]) / 3);
  const meanA = sm.reduce((s, v) => s + v, 0) / BINS;
  let best = -1, bScore = 0;
  for (let i = 2; i < BINS - 2; i++) {
    const c = lo + ((i + 0.5) / BINS) * (hi - lo);
    if (c < winLo || c > winHi || sm[i] <= 0) continue;
    if (sm[i] > sm[i - 1] || sm[i] > sm[i + 1]) continue;
    let maxL = 0, maxR = 0;
    for (let k = Math.max(0, i - 8); k < i; k++) maxL = Math.max(maxL, sm[k]);
    for (let k = i + 1; k <= Math.min(BINS - 1, i + 8); k++) maxR = Math.max(maxR, sm[k]);
    const score = Math.min(maxL, maxR) - sm[i];
    if (score > bScore) { bScore = score; best = i; }
  }
  if (best < 0 || bScore < 0.04 * meanA) return null;
  // A limb's narrow point is a flat floor several bins wide, and which bin is lowest is noise that differs
  // between the left and right limb. The joint is the middle of the floor: the bins within 5% of the minimum.
  let first = best, last = best;
  while (first > 0 && sm[first - 1] <= 1.05 * sm[best]) first--;
  while (last < BINS - 1 && sm[last + 1] <= 1.05 * sm[best]) last++;
  return lo + (((first + last) / 2 + 0.5) / BINS) * (hi - lo);
}

/** Where a joint actually is: its sculpted CREASE. Concave dihedral edges
 *  (a neighbour's centroid in front of this face's plane) concentrate in the
 *  elbow ditch and the back of the knee on any humanoid mesh, even a smooth
 *  stylized one where girth and centreline bends are ambiguous. Returns the
 *  coord of the most concave bin in the window. */
function creasePoint(faces: number[], coord: (f: number) => number, lo: number, hi: number, winLo: number, winHi: number): number | null {
  const BINS = 48;
  const conc = new Array(BINS).fill(0);
  const inSet = new Set(faces);
  for (const f of faces) {
    const t = (coord(f) - lo) / (hi - lo);
    if (t < 0 || t >= 1) continue;
    let c = 0;
    for (const g of adj[f]) {
      if (!inSet.has(g)) continue;
      const d = (cx(g) - cx(f)) * nx(f) + (cy(g) - cy(f)) * ny(f) + (cz(g) - cz(f)) * nz(f);
      if (d > 0) c += d; // concave: the neighbour sits in front of this face
    }
    conc[Math.floor(t * BINS)] += c;
  }
  const sm = conc.map((_, i) => (conc[Math.max(0, i - 1)] + conc[i] + conc[Math.min(BINS - 1, i + 1)]) / 3);
  let best = -1, bv = 0;
  for (let i = 0; i < BINS; i++) {
    const c = lo + ((i + 0.5) / BINS) * (hi - lo);
    if (c < winLo || c > winHi) continue;
    if (sm[i] > bv) { bv = sm[i]; best = i; }
  }
  return best < 0 || bv <= 0 ? null : lo + ((best + 0.5) / BINS) * (hi - lo);
}

const armJoints = { left: { elbowT: 0.45, wristT: 0.80 }, right: { elbowT: 0.45, wristT: 0.80 } };
for (const side of ["left", "right"] as const) {
  const a = arms[side];
  const tOf = (f: number) => a.t.get(f)!;
  // Anatomical prior fractions of the shoulder→fingertip path bound the
  // search tightly; the crease decides inside them. (A loose window latches
  // onto the forearm muscle concavity — verified against a render: the
  // visible elbow sits at t≈0.43 of this mesh's arm path.)
  const elbowT = creasePoint(a.faces, tOf, 0, 1, 0.38, 0.50);
  if (elbowT !== null) armJoints[side].elbowT = elbowT;
  const e = armJoints[side].elbowT;
  // The wrist is the arm's narrowest point between the forearm and the hand. It has no crease on this mesh:
  // the most concave band past the elbow is the web between the thumb and the palm, about 10 cm further out,
  // and taking that for the wrist moved every hand site toward the fingertips.
  const wristT = girthMin(a.faces, tOf, 0, 1, e + 0.18, 0.90);
  armJoints[side].wristT = wristT ?? e + 0.62 * (1 - e);
}

const legFaces: number[] = [];
for (let f = 0; f < bodyFaces; f++) if (cz(f) < crotchZ && isArm(f) === null) legFaces.push(f);
// Anatomical priors bound the search: knee ~0.285·H, ankle ~0.055·H.
const kneeZ = creasePoint(legFaces, cz, 0, crotchZ, 0.22 * H, 0.35 * H) ?? girthMin(legFaces, cz, 0, crotchZ, 0.24 * H, 0.33 * H) ?? 0.285 * H;
const ankleZ = creasePoint(legFaces, cz, 0, crotchZ, 0.03 * H, 0.11 * H) ?? girthMin(legFaces, cz, 0, crotchZ, 0.03 * H, 0.10 * H) ?? 0.055 * H;
console.log(`joints: elbowT L=${armJoints.left.elbowT.toFixed(3)} R=${armJoints.right.elbowT.toFixed(3)}, wristT L=${armJoints.left.wristT.toFixed(3)} R=${armJoints.right.wristT.toFixed(3)}, kneeZ=${kneeZ.toFixed(3)}, ankleZ=${ankleZ.toFixed(3)}`);

// Torso half-width just below the armpit, measured directly on non-arm faces
// — the shoulder span includes the arms and over-shoots side-of-torso
// thresholds, and cluster picking is too brittle for this number.
const torsoHalf = (() => {
  let m = 0;
  for (let f = 0; f < bodyFaces; f++) {
    const z = cz(f);
    if (z > shoulderLineZ - 0.06 * H && z < shoulderLineZ - 0.03 * H && isArm(f) === null) m = Math.max(m, Math.abs(cx(f)));
  }
  return m;
})();

// Approximate visible landmarks on this fixed rest surface. Pinna and
// lobule are a tapered lateral protrusion that rises posteriorly. A lateral
// normal alone also selects the entire cheek and loses the ear folds.
// Head offsets below are in mm relative to the eye plane and head midline.
// The mesh has no hairline or eyebrow hair: these are proxy boundaries.
function headSite(f: number): string {
  const x = Math.abs(cx(f) - headX) * 1000, y = cy(f) * 1000;
  const h = (C[3 * f + 2] - eyeZ) * 1000;
  const earAxis = -15 + 0.26 * (h + 24);
  const radius = Math.hypot((y - earAxis) / 18, (h + 26) / 31);
  if (radius < 1 && (x > 66 + 0.21 * (h + 56) - 0.16 * (y - earAxis) || radius < 0.78)) {
    return h < -43 ? "ear_lobe" : "ear";
  }
  if (x > 53 && h > -61 && h < 2 && y > earAxis + 4 && y < earAxis + 36) return "behind_ear";
  if (h < -58 && y > -29) return y > 26 ? "nape" : "neck";
  if (y < -81 && x < 24 && h < -86) return "chin";
  // A rising jaw line from the underside of the chin to the jaw hinge.
  const jawHeight = (C[3 * f + 2] - jawZ) * 1000;
  if (y < -29 && x >= 22 && jawHeight < -39 + 0.42 * (y + 120)) {
    if (jawHeight > -81 + 0.56 * (y + 120)) return "jaw";
    return y < -61 ? "throat" : "neck";
  }
  if (h < -90) return "throat";
  if (y > -26 || h > 65) return "scalp";
  if (x > 54 && h > -16 && h < 46) return "temple";
  if (h > 22) return y < -76 && x < 57 ? "forehead" : "scalp";
  if (h > 8 && x > 9 && x < 53 && y < -89) return "eyebrow";
  if (h > -48 && h < 2 && x < 10 - 0.19 * h && y < -119) return "nose";
  if (x > 21 && h < -12 && y <= -29 && (y > -111 || h > -49 || x > 30)) return "cheek";
  return "face";
}

// The T-pose axillary fold is on the arm side of the arm/torso split.
// Follow the concave turn from lateral ribs to the downward upper arm.
function axillaryFold(f: number): boolean {
  const dr = (Math.abs(cx(f)) - shoulderHalf - 0.021) / 0.041;
  const dz = (C[3 * f + 2] - shoulderZ + 0.096) / 0.036;
  const dy = (cy(f) - 0.006) / 0.050;
  return dr * dr + dz * dz + dy * dy <= 1 && nz(f) < -0.2;
}

// ---------------------------------------------------------------------------
// Per-face labels. Empty = unlabeled (eyes stay unlabeled).
const label: (string | null)[] = new Array(nFaces).fill(null);
const lat: ("left" | "right" | null)[] = new Array(nFaces).fill(null);
const sideOf = (f: number): "left" | "right" => (cx(f) >= 0 ? "left" : "right");
const torsoT = (z: number) => (z - crotchZ) / (neckZ - crotchZ);

// BodyParts3D registration on this rest mesh, in metres. Across the hand
// (y, |x|), each MCP is midway between the metacarpal head and phalanx base.
const mcpLine = {
  left: [[-0.0085, 0.7836], [0.0121, 0.7820], [0.0321, 0.7755], [0.0494, 0.7663]],
  right: [[-0.0113, 0.7815], [0.0096, 0.7796], [0.0306, 0.7732], [0.0474, 0.7643]],
} as const;

function mcpXAt(side: "left" | "right", y: number): number {
  const joints = mcpLine[side];
  for (let i = 1; i < joints.length; i++) {
    const [y0, x0] = joints[i - 1], [y1, x1] = joints[i];
    if (y <= y1) return THREE.MathUtils.lerp(x0, x1, Math.max(0, (y - y0) / (y1 - y0)));
  }
  return joints[joints.length - 1][1];
}

function handSite(f: number, side: "left" | "right"): string {
  const offset = Math.abs(cx(f)) - mcpXAt(side, cy(f));
  // The metacarpal heads extend proximally from the joint. On the palmar
  // side the skin over the joint is the distal edge of the palm.
  if (nz(f) > 0.35 && offset >= -0.016 && offset <= 0.006) return "knuckles";
  if (offset > 0.003) return "fingers";
  return nz(f) < -0.35 ? "palm" : "hand";
}

// Closest skin point to the distal attachment of the registered deltoid
// (|x|, y, z). The cap narrows toward this point on the outer upper arm.
const deltoidInsertion = {
  left: [0.3138, 0.0375, 0.4548],
  right: [0.3105, 0.0468, 0.4506],
} as const;
function overDeltoid(f: number, side: "left" | "right"): boolean {
  const [x, y, z] = deltoidInsertion[side];
  const across = Math.hypot(cy(f) - y, C[3 * f + 2] - z);
  return Math.abs(cx(f)) <= x - across;
}

// Approximate posterior silhouettes in rest mm. Sampled from BodyParts3D
// in register_torso's frame (see anatomy/NOTICE). Both sides share a
// smoothed envelope. Rows give height, medial and lateral |x|.
const scapula = [
  [332, 105, 108], [340, 89, 119], [360, 76, 126], [380, 67, 137],
  [400, 64, 147], [420, 62, 165], [440, 64, 161], [450, 72, 180], [460, 149, 182],
];
// L5 begins near +82 mm. Assign the overlapping projection to the lumbar strip.
const sacrum = [
  [-50, 0, 10], [-30, 0, 18], [-10, 0, 22], [0, 0, 36],
  [20, 0, 42], [40, 0, 60], [60, 0, 66], [82, 0, 65],
];
function inPosteriorEnvelope(f: number, rows: number[][]): boolean {
  const z = C[3 * f + 2] * 1000;
  const x = Math.abs(cx(f)) * 1000;
  for (let i = 1; i < rows.length; i++) {
    const [z0, a, b] = rows[i - 1];
    const [z1, c, d] = rows[i];
    if (z < z0 || z > z1) continue;
    const t = (z - z0) / (z1 - z0);
    return x >= a + t * (c - a) && x <= b + t * (d - b);
  }
  return false;
}

for (let f = 0; f < bodyFaces; f++) {
  const z = cz(f);
  const arm = isArm(f);

  if (arm) {
    const t = arms[arm].t.get(f)!;
    const { elbowT, wristT } = armJoints[arm];
    const front = ny(f) < 0 || cy(f) < -0.02 * H; // anterior of a hanging arm
    let s: string;
    if (t < 0.06 || overDeltoid(f, arm)) s = "shoulder_cap";
    else if (t < elbowT - 0.05) s = front ? "bicep" : "tricep";
    else if (t < elbowT + 0.05) s = front ? "elbow_ditch" : "elbow";
    else if (t < wristT - 0.035) s = "forearm";
    else if (t < wristT + 0.035) s = "wrist";
    else s = handSite(f, arm);
    label[f] = s; lat[f] = arm;
    continue;
  }

  if (z < crotchZ) {
    // Legs (anything not an arm below the crotch).
    const side = sideOf(f);
    let s: string;
    const inward = side === "left" ? nx(f) < -0.45 : nx(f) > 0.45;
    if (z < ankleZ - 0.02 * H) {
      // Foot: toes forward (-y), heel back, sole down, top up, arch inboard.
      if (nz(f) < -0.4) s = "sole";
      else if (cy(f) < -0.055 * H) s = "toes";
      else if (ny(f) > 0.35 && nz(f) < 0.35) s = "heel";
      else if (inward && nz(f) < 0.35) s = "instep";
      else s = "foot_top";
    } else if (z < ankleZ + 0.06 * H && ny(f) > 0.4 && z > ankleZ - 0.02 * H) s = "achilles";
    else if (z < ankleZ + 0.022 * H) s = "ankle";
    else if (z < kneeZ - 0.032 * H) s = ny(f) > 0.15 ? "calf" : "shin";
    else if (z < kneeZ + 0.032 * H) s = ny(f) > 0.15 ? "knee_ditch" : "knee";
    else s = "thigh";
    label[f] = s; lat[f] = side;
    continue;
  }

  // Upper trapezius slopes upward from the acromion to the nape.
  // Its upper boundary crosses the nominal neck height in the T-pose.
  if (z > shoulderLineZ && z < chinZ && Math.abs(cx(f)) > 0.050 && cy(f) > -0.032 && nz(f) > 0.48) {
    label[f] = "traps"; lat[f] = sideOf(f);
    continue;
  }

  if (z < neckZ) {
    // Torso. front = -y normals, back = +y, side = dominant |nx|.
    const tt = torsoT(z);
    const side = sideOf(f);
    const front = ny(f) < -0.25;
    const back = ny(f) > 0.25;
    const lateral = Math.abs(nx(f)) > 0.75 && !front && !back;
    const nearMid = Math.abs(cx(f)) < 0.022;
    let s: string; let sd: "left" | "right" | null = null;
    if (back && inPosteriorEnvelope(f, scapula)) {
      s = "shoulder_blade"; sd = side;
    } else if (z >= shoulderLineZ) {
      if (ny(f) < 0) { s = "collarbone"; sd = side; }
      else s = "upper_back";
    } else if (back || (!front && !lateral && cy(f) > 0)) {
      if (inPosteriorEnvelope(f, sacrum)) s = "sacrum";
      else if (nearMid && C[3 * f + 2] >= 0.082) s = "spine";
      else if (tt < 0.22) { s = "buttock"; sd = side; }
      else if (tt < 0.45) s = "lower_back";
      else if (tt < 0.62) s = "mid_back";
      else s = "upper_back";
    } else if (lateral && tt > 0.3 && tt < 0.85) {
      // Side of the torso: obliques low, ribs high.
      s = tt < 0.5 ? "obliques" : "ribs"; sd = side;
    } else {
      // Front column.
      if (tt < 0.14) { s = Math.abs(cx(f)) < 0.44 * shoulderHalf ? "groin" : "hip"; sd = s === "hip" ? side : null; }
      else if (tt < 0.30) { s = Math.abs(cx(f)) > 0.72 * shoulderHalf ? "hip" : "stomach"; sd = s === "hip" ? side : null; }
      else if (tt < 0.52) {
        s = tt >= 0.30 && tt < 0.40 && Math.abs(cx(f)) < 0.14 * torsoHalf ? "navel" : "stomach";
      }
      else if (tt < 0.60) { s = Math.abs(cx(f)) < 0.3 * torsoHalf ? "sternum" : "underboob"; }
      else if (tt < 0.88) {
        // "Chest" is the panel people point at: keep the sternum a narrow
        // midline strip and the pecs the outer plates, chest the bulk between.
        const ax = Math.abs(cx(f));
        s = ax < 0.18 * torsoHalf ? "sternum" : ax > 0.62 * torsoHalf ? "pec" : "chest";
        sd = s === "pec" ? side : null;
      }
      else { s = "collarbone"; sd = side; }
    }
    label[f] = s; lat[f] = sd;
    continue;
  }

  if (z < chinZ) {
    // Neck: throat in front, nape behind, "neck" the sides.
    label[f] = ny(f) < -0.35 ? "throat" : ny(f) > 0.35 ? "nape" : "neck";
    continue;
  }

  const site = headSite(f);
  label[f] = site;
  if (SITES[site].laterality === "sided") lat[f] = cx(f) >= headX ? "left" : "right";
}

// Thumb: within each hand, the sub-mass reaching forward of the hand's mean.
for (const side of ["left", "right"] as const) {
  const handSites = new Set(["hand", "palm", "knuckles", "fingers"]);
  const hf: number[] = [];
  for (let f = 0; f < bodyFaces; f++) if (lat[f] === side && label[f] !== null && handSites.has(label[f]!)) hf.push(f);
  if (hf.length === 0) continue;
  const meanY = hf.reduce((s2, f) => s2 + cy(f), 0) / hf.length;
  for (const f of hf) if (cy(f) < meanY - 0.022 * H) label[f] = "thumb";
}

// ---------------------------------------------------------------------------
// Do not smooth through the eye bags or mouth interior.
const exclusionBytes = readFileSync(new URL(`../public/${POSE_CATALOG.exclusion_asset.path}`, import.meta.url));
if (
  exclusionBytes.length !== nFaces
  || await sha256Hex(exclusionBytes.buffer.slice(exclusionBytes.byteOffset, exclusionBytes.byteOffset + exclusionBytes.byteLength)) !== POSE_CATALOG.exclusion_asset.sha256
) throw new Error("upstream exclusion asset does not match the pose catalog");
for (let face = 0; face < nFaces; face += 1) {
  if (exclusionBytes[face] === 1) {
    label[face] = null;
    lat[face] = null;
  } else if (exclusionBytes[face] !== 0) {
    throw new Error(`invalid exclusion byte on face ${face}`);
  }
}

// Clean the boundaries. Per-face normal/threshold rules leave salt-and-pepper
// edges and stray islands (a "ribs" face in the middle of the stomach). Two
// passes fix it without moving real boundaries far: (1) majority relaxation —
// a face whose neighbours mostly belong to another region joins it; (2)
// island absorption — each region keeps its largest connected component per
// side, smaller islands take their surrounding region's label. A size floor
// keeps every site alive.
const keyOf = (f: number) => (label[f] === null ? null : `${label[f]}|${lat[f] ?? ""}`);
{
  const counts0 = new Map<string, number>();
  for (let f = 0; f < bodyFaces; f++) { const k = keyOf(f); if (k) counts0.set(k, (counts0.get(k) ?? 0) + 1); }
  const floorOf = new Map([...counts0].map(([k, n]) => [k, Math.max(12, Math.floor(0.25 * n))]));
  const size = new Map(counts0);
  for (let iter = 0; iter < 4; iter++) {
    let changed = 0;
    for (let f = 0; f < bodyFaces; f++) {
      const own = keyOf(f);
      if (!own) continue;
      const tally = new Map<string, number>();
      for (const g of adj[f]) { if (g >= bodyFaces) continue; const k = keyOf(g); if (k) tally.set(k, (tally.get(k) ?? 0) + 1); }
      let best: string | null = null, bn = 0;
      for (const [k, n] of tally) if (n > bn) { best = k; bn = n; }
      if (best !== null && best !== own && bn >= 2 && (size.get(own) ?? 0) > (floorOf.get(own) ?? 12)) {
        const [s, l] = best.split("|");
        label[f] = s; lat[f] = l === "" ? null : (l as "left" | "right");
        size.set(own, size.get(own)! - 1); size.set(best, (size.get(best) ?? 0) + 1);
        changed++;
      }
    }
    if (changed === 0) break;
  }
  // Keep axillary anatomy distinct from the surrounding deltoid/arm
  // smoothing. These faces have no validated internal registration.
  for (let f = 0; f < nFaces; f++) {
    if (label[f] !== null && isArm(f) && axillaryFold(f)) label[f] = "armpit";
  }

  // Islands: connected components per (site, side); absorb all but the largest. Fingers and knuckles are
  // the exception: the webs between the fingers split each into real parts, so a component at least a
  // quarter the size of the site's largest is a finger or its knuckle, not an island, and stays.
  const comp = new Int32Array(bodyFaces).fill(-1);
  const comps: { key: string; faces: number[] }[] = [];
  for (let f = 0; f < bodyFaces; f++) {
    if (comp[f] >= 0 || keyOf(f) === null) continue;
    const key = keyOf(f)!;
    const faces: number[] = [];
    const stack = [f];
    comp[f] = comps.length;
    while (stack.length) {
      const g = stack.pop()!;
      faces.push(g);
      for (const h of adj[g]) if (h < bodyFaces && comp[h] < 0 && keyOf(h) === key) { comp[h] = comps.length; stack.push(h); }
    }
    comps.push({ key, faces });
  }
  const largest = new Map<string, number>();
  for (const [i, c] of comps.entries()) {
    const cur = largest.get(c.key);
    if (cur === undefined || comps[cur].faces.length < c.faces.length) largest.set(c.key, i);
  }
  const isDigit = (c: { key: string; faces: number[] }) =>
    /^(fingers|knuckles)\|/.test(c.key) && 4 * c.faces.length >= comps[largest.get(c.key)!].faces.length;
  // A distinct midline label (sternum, spine, throat) can divide a
  // single semantic region into two real panels. Keep the largest
  // component on each side instead of assigning one half to its neighbour.
  const panels = new Map<string, number>();
  for (const [i, c] of comps.entries()) {
    if (!/^(chest|underboob|upper_back|mid_back|lower_back|neck)\|/.test(c.key)) continue;
    const key = c.key + (c.faces.reduce((sum, f) => sum + cx(f), 0) >= 0 ? "left" : "right");
    const previous = panels.get(key);
    if (previous === undefined || c.faces.length > comps[previous].faces.length) panels.set(key, i);
  }
  const keepPanels = new Set([...panels.values()].filter(i => comps[i].faces.length >= 4));
  let absorbed = 0, absorbedComponents = 0;
  for (const [i, c] of comps.entries()) {
    if (largest.get(c.key) === i || isDigit(c) || keepPanels.has(i)) continue;
    const tally = new Map<string, number>();
    for (const f of c.faces) {
      for (const g of adj[f]) {
        if (g >= bodyFaces) continue;
        const k = keyOf(g);
        if (k && k !== c.key) tally.set(k, (tally.get(k) ?? 0) + 1);
      }
    }
    let best: string | null = null, bn = 0;
    for (const [k, n] of tally) if (n > bn) { best = k; bn = n; }
    if (best === null) continue;
    const [s, l] = best.split("|");
    for (const f of c.faces) { label[f] = s; lat[f] = l === "" ? null : (l as "left" | "right"); }
    absorbed += c.faces.length;
    absorbedComponents++;
  }
  console.log(`smoothing: ${comps.length} components → ${comps.length - absorbedComponents} kept, ${absorbed} island faces absorbed`);
}

// ---------------------------------------------------------------------------
// Audit + write.
const counts = new Map<string, { n: number; left: number; right: number; cz: number }>();
for (let f = 0; f < nFaces; f++) {
  const s = label[f];
  if (!s) continue;
  const e = counts.get(s) ?? { n: 0, left: 0, right: 0, cz: 0 };
  e.n++; e.cz += cz(f);
  if (lat[f] === "left") e.left++;
  if (lat[f] === "right") e.right++;
  counts.set(s, e);
}
const missing = Object.keys(SITES).filter((s) => !counts.has(s));
console.log(`# ${spec.id}: torsoHalf=${torsoHalf.toFixed(3)} shoulderHalf=${shoulderHalf.toFixed(3)} H=${H.toFixed(3)} crotch=${crotchZ.toFixed(3)} shoulderLine=${shoulderLineZ.toFixed(3)} neck=${neckZ.toFixed(3)} chin=${chinZ.toFixed(3)} eye=${(eyeZ - minZ).toFixed(3)}`);
for (const [s, e] of [...counts.entries()].sort((a, b) => a[0].localeCompare(b[0]))) {
  const latRule = SITES[s]?.laterality;
  const balance = e.left + e.right > 0 ? ` L${e.left}/R${e.right}` : "";
  console.log(`${s.padEnd(15)} ${String(e.n).padStart(5)} faces  z̄=${(e.cz / e.n).toFixed(3)}${balance}${latRule === "sided" && (e.left === 0 || e.right === 0) ? "  !! sided but one-sided" : ""}`);
}
if (missing.length) console.log("MISSING:", missing.join(", "));
const unlabeled = label.slice(0, bodyFaces).filter((l) => l === null).length;
console.log(`unlabeled body faces: ${unlabeled}, eye faces: ${nFaces - bodyFaces}`);

const siteIds = Object.keys(SITES).sort();
const siteIndex = new Map(siteIds.map((s, i) => [s, i]));
const faces = new Array<number>(nFaces);
for (let f = 0; f < nFaces; f++) {
  const s = label[f];
  faces[f] = s === null ? -1 : siteIndex.get(s)! * 4 + (lat[f] === "left" ? 1 : lat[f] === "right" ? 2 : 0);
}
const eligibleFaces = faces.map((code) => (
  code >= 0 && SUPPORTED_SITES.has(siteIds[code >> 2]) ? 1 : 0
));
const toolBytes = readFileSync(new URL(import.meta.url));
const toolBuffer = toolBytes.buffer.slice(toolBytes.byteOffset, toolBytes.byteOffset + toolBytes.byteLength);
const out = {
  atlas_schema_version: ATLAS_SCHEMA_VERSION,
  inklang_version: INKLANG_VERSION,
  body: {
    model_spec_id: spec.id,
    model_spec_sha256: spec.modelSpecSha256,
    identity_sha256: spec.identitySha256,
    topology_sha256: await sha256Hex(canonicalTopologyBytes(skin.geometry)),
    rest_surface_sha256: await sha256Hex(canonicalSurfaceBytes(skin.geometry)),
    asset_sha256: await sha256Hex(buf),
  },
  builder: {
    name: "web/inkmap/tools/build_atlas.ts",
    version: 6,
    source_sha256: await sha256Hex(toolBuffer),
  },
  frame: { front: "-y", left: "+x", up: "+z" },
  encoding: "faces[i] = siteIndex*4 + laterality (0 none, 1 left, 2 right); -1 = not skin",
  sites: siteIds,
  site_status: Object.fromEntries(siteIds.map((site) => [
    site,
    counts.has(site) && SUPPORTED_SITES.has(site)
      ? { status: "mapped_supported", face_count: counts.get(site)!.n }
      : counts.has(site)
        ? { status: "mapped_unsupported", face_count: counts.get(site)!.n, reason: "outside the initial reviewed tattoo domain" }
      : { status: "unsupported", face_count: 0, reason: "no eligible SOMA faces after upstream exclusions" },
  ])),
  region_meaning_count: Object.values(SITES).reduce((total, site) => total + (site.laterality === "sided" ? 2 : 1), 0),
  upstream_exclusions: {
    asset_sha256: POSE_CATALOG.exclusion_asset.sha256,
    segments: POSE_CATALOG.exclusion_asset.source_segments,
    excluded_faces: POSE_CATALOG.exclusion_asset.excluded_faces,
  },
  faces,
  eligible_faces: eligibleFaces,
  regions: buildRegionRecords(siteIds, faces, skin.geometry, skin.centroids),
};
const dest = new URL(`../public/bodies/${spec.id}.regions.json`, import.meta.url);
writeFileSync(dest, JSON.stringify(out));
console.log(`wrote ${dest.pathname} (${counts.size}/${siteIds.length} sites mapped, 99 meanings declared)`);
