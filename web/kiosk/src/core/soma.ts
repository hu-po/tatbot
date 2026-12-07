import * as THREE from "three";
import { GLTFLoader } from "three/examples/jsm/loaders/GLTFLoader.js";
import poseCatalogJson from "../../../../config/inkmap/body-poses.json" with { type: "json" };
import { BACKING_COLORS, CORRIDOR_COLOR, loadAnatomyField, type AnatomyField } from "./anatomy.ts";
import type { FacePrior, SiteAnchor } from "../types.ts";

interface PoseEntry {
  label: string;
  body_rotation_xyzw: [number, number, number, number];
  byte_offset: number;
  byte_length: number;
}

const POSE_CATALOG = poseCatalogJson as unknown as {
  poses: Record<string, PoseEntry>;
};

const MID_VERTEX_COUNT = 18_056;
const MID_FACE_COUNT = 36_108;

export interface LoadedSomaPose {
  poseId: string;
  geometry: THREE.BufferGeometry;
  tissueGeometry: THREE.BufferGeometry;
  corridorLines: THREE.BufferGeometry;
  anatomy: AnatomyField;
}

let restGeometryPromise: Promise<THREE.BufferGeometry> | null = null;
let posesBufferPromise: Promise<ArrayBuffer> | null = null;
const posedCache = new Map<string, Promise<LoadedSomaPose>>();

function loadRestGeometry(): Promise<THREE.BufferGeometry> {
  if (!restGeometryPromise) {
    restGeometryPromise = new Promise((resolve, reject) => {
      const loader = new GLTFLoader();
      loader.load(
        "/bodies/mhr-soma-v1.glb",
        (gltf) => {
          gltf.scene.updateMatrixWorld(true);
          const mesh = gltf.scene.getObjectByName("SOMA") as THREE.Mesh | undefined;
          if (!mesh?.isMesh) {
            reject(new Error("SOMA mesh missing in mhr-soma-v1.glb"));
            return;
          }
          let geo = mesh.geometry.clone();
          if (geo.getIndex()) geo = geo.toNonIndexed();
          geo.applyMatrix4(mesh.matrixWorld);
          geo.computeVertexNormals();
          resolve(geo);
        },
        undefined,
        reject,
      );
    });
  }
  return restGeometryPromise;
}

function loadPosesBuffer(): Promise<ArrayBuffer> {
  if (!posesBufferPromise) {
    posesBufferPromise = fetch("/bodies/mhr-soma-v1.poses.bin").then((res) => {
      if (!res.ok) throw new Error(`Poses asset HTTP ${res.status}`);
      return res.arrayBuffer();
    });
  }
  return posesBufferPromise;
}

function buildTissueOverlayGeometries(
  skin: THREE.BufferGeometry,
  anatomy: AnatomyField,
): { tissueGeometry: THREE.BufferGeometry; corridorLines: THREE.BufferGeometry } {
  const pos = skin.getAttribute("position") as THREE.BufferAttribute;
  const nrm = skin.getAttribute("normal") as THREE.BufferAttribute;
  const src = skin.getAttribute("_soma_vertex") as THREE.BufferAttribute | undefined;
  const colors = new Float32Array(pos.count * 3);
  const palette = Object.fromEntries(
    Object.entries(BACKING_COLORS).map(([k, hex]) => [k, new THREE.Color(hex)]),
  );
  // Keep only perimeter edges of the union of corridor faces (interior shared edges cancel out).
  const edges = new Map<number, [number, number]>();
  for (let f = 0; f < MID_FACE_COUNT; f++) {
    const row = anatomy(f);
    const col = palette[row.backing] ?? palette.unmapped;
    const base = f * 3;
    for (let k = 0; k < 3; k++) {
      col.toArray(colors, (base + k) * 3);
    }
    if (row.insideCorridor && src) {
      for (let k = 0; k < 3; k++) {
        const a = base + k;
        const b = base + ((k + 1) % 3);
        const u = src.getX(a);
        const v = src.getX(b);
        const key = Math.min(u, v) * MID_VERTEX_COUNT + Math.max(u, v);
        if (!edges.delete(key)) edges.set(key, [a, b]);
      }
    }
  }
  const corridorPts: number[] = [];
  for (const [a, b] of edges.values()) {
    corridorPts.push(
      pos.getX(a) + nrm.getX(a) * 0.00028,
      pos.getY(a) + nrm.getY(a) * 0.00028,
      pos.getZ(a) + nrm.getZ(a) * 0.00028,
      pos.getX(b) + nrm.getX(b) * 0.00028,
      pos.getY(b) + nrm.getY(b) * 0.00028,
      pos.getZ(b) + nrm.getZ(b) * 0.00028,
    );
  }
  const tissueGeometry = new THREE.BufferGeometry();
  tissueGeometry.setAttribute("position", pos);
  tissueGeometry.setAttribute("normal", nrm);
  tissueGeometry.setAttribute("color", new THREE.BufferAttribute(colors, 3));

  const corridorLines = new THREE.BufferGeometry();
  corridorLines.setAttribute("position", new THREE.Float32BufferAttribute(corridorPts, 3));
  return { tissueGeometry, corridorLines };
}

/** Lazy-load posed SOMA mesh + real BodyParts3D per-face anatomy field. */
export function loadSomaPose(poseId: string): Promise<LoadedSomaPose> {
  const existing = posedCache.get(poseId);
  if (existing) return existing;
  const promise = Promise.all([loadRestGeometry(), loadPosesBuffer(), loadAnatomyField()]).then(
    ([restGeo, posesBuf, anatomy]) => {
      const rec = POSE_CATALOG.poses[poseId] ?? POSE_CATALOG.poses["standing-neutral"];
      const slice = posesBuf.slice(rec.byte_offset, rec.byte_offset + rec.byte_length);
      const view = new DataView(slice);
      const positions = new Float32Array(MID_FACE_COUNT * 3 * 3);
      for (let i = 0; i < positions.length; i++) {
        positions[i] = view.getFloat32(i * 4, true);
      }
      const geometry = restGeo.clone();
      geometry.setAttribute("position", new THREE.BufferAttribute(positions, 3));
      const quat = new THREE.Quaternion(...rec.body_rotation_xyzw);
      geometry.applyMatrix4(new THREE.Matrix4().makeRotationFromQuaternion(quat));
      geometry.computeVertexNormals();
      const { tissueGeometry, corridorLines } = buildTissueOverlayGeometries(geometry, anatomy);
      return { poseId, geometry, tissueGeometry, corridorLines, anatomy };
    },
  );
  posedCache.set(poseId, promise);
  return promise;
}

/**
 * Compute rigid transform aligning a SOMA surface anchor `(p, u, v, n)` to the page-local origin
 * `(0, 0, 0)` with outward normal along `+Z` (so the limb sits directly behind the cutaway patch).
 */
export function patchFromBodyMatrix(geometry: THREE.BufferGeometry, anchor: SiteAnchor): THREE.Matrix4 {
  const pos = geometry.getAttribute("position") as THREE.BufferAttribute;
  const nrm = geometry.getAttribute("normal") as THREE.BufferAttribute;
  const base = Math.max(0, Math.min(MID_FACE_COUNT - 1, anchor.face)) * 3;
  const [w0, w1, w2] = anchor.barycentric;
  const p = new THREE.Vector3(
    pos.getX(base) * w0 + pos.getX(base + 1) * w1 + pos.getX(base + 2) * w2,
    pos.getY(base) * w0 + pos.getY(base + 1) * w1 + pos.getY(base + 2) * w2,
    pos.getZ(base) * w0 + pos.getZ(base + 1) * w1 + pos.getZ(base + 2) * w2,
  );
  const n = new THREE.Vector3(
    nrm.getX(base) * w0 + nrm.getX(base + 1) * w1 + nrm.getX(base + 2) * w2,
    nrm.getY(base) * w0 + nrm.getY(base + 1) * w1 + nrm.getY(base + 2) * w2,
    nrm.getZ(base) * w0 + nrm.getZ(base + 1) * w1 + nrm.getZ(base + 2) * w2,
  ).normalize();
  const up = new THREE.Vector3(0, 0, 1);
  const v = up.clone().addScaledVector(n, -up.dot(n));
  if (v.lengthSq() < 1e-6) v.set(0, 1, 0).addScaledVector(n, -n.y);
  v.normalize().applyAxisAngle(n, anchor.rotation_rad || 0);
  const u = new THREE.Vector3().crossVectors(v, n).normalize();

  // body_from_patch = [u v n p; 0 0 0 1]; invert to get patch_from_body.
  const bodyFromPatch = new THREE.Matrix4().makeBasis(u, v, n);
  bodyFromPatch.setPosition(p);
  return bodyFromPatch.invert();
}

export function readAnchorPrior(anatomy: AnatomyField, anchor: SiteAnchor | null): FacePrior | null {
  if (!anchor) return null;
  return anatomy(anchor.face);
}

export { CORRIDOR_COLOR };
