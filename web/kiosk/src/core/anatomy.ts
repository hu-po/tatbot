import type { BackingClass, FacePrior } from "../types.ts";

export const BACKING_NAMES: readonly BackingClass[] = ["unmapped", "bone", "tendon", "muscle", "fat"] as const;
export const BACKING_COLORS: Record<BackingClass, string> = {
  unmapped: "#747781",
  bone: "#e8d5ab",
  tendon: "#79aabe",
  muscle: "#bc7982",
  fat: "#d6aa65",
};
export const CORRIDOR_COLOR = "#80ece1";

const MID_FACE_COUNT = 36_108;
const RECORD_BYTES = 10;
const EXPECTED_BYTES = MID_FACE_COUNT * RECORD_BYTES;
const MISSING = 0xffff;
const MAPPED = 1;
const VALID_RAY = 2;
const VALID_BACKING = 4;
const LOW_CONFIDENCE = 16;
const VALID_NERVE = 128;
const NERVE_DISTANCE = 0x7fff;
const NERVE_LOW_CONFIDENCE = 0x8000;

export type AnatomyField = (face: number) => FacePrior;

/** Decode the packed BodyParts3D / SOMA anatomy field (`<HHHBBH`, 0.1 mm units). */
export function decodeAnatomyBinary(buffer: ArrayBuffer): AnatomyField {
  if (buffer.byteLength !== EXPECTED_BYTES) {
    throw new Error(`Unexpected anatomy binary length: ${buffer.byteLength} (expected ${EXPECTED_BYTES})`);
  }
  const view = new DataView(buffer);
  return (face: number): FacePrior => {
    if (face < 0 || face >= MID_FACE_COUNT) {
      return {
        mapped: false,
        backing: "unmapped",
        rayMm: null,
        nearestMm: null,
        boneLowConfidence: false,
        nerveDistanceMm: null,
        insideCorridor: false,
      };
    }
    const at = face * RECORD_BYTES;
    const flags = view.getUint8(at + 7);
    const mapped = Boolean(flags & MAPPED);
    if (!mapped) {
      return {
        mapped: false,
        backing: "unmapped",
        rayMm: null,
        nearestMm: null,
        boneLowConfidence: false,
        nerveDistanceMm: null,
        insideCorridor: false,
      };
    }
    const ray = view.getUint16(at, true);
    const nearest = view.getUint16(at + 2, true);
    const nerve = view.getUint16(at + 8, true);
    const hasNerve = Boolean(flags & VALID_NERVE) && nerve !== MISSING && (nerve & NERVE_DISTANCE) < NERVE_DISTANCE;
    return {
      mapped: true,
      backing: flags & VALID_BACKING ? (BACKING_NAMES[view.getUint8(at + 6)] ?? "unmapped") : "unmapped",
      rayMm: flags & VALID_RAY && ray !== MISSING ? ray / 10 : null,
      nearestMm: nearest !== MISSING ? nearest / 10 : null,
      boneLowConfidence: Boolean(flags & LOW_CONFIDENCE),
      nerveDistanceMm: hasNerve ? (nerve & NERVE_DISTANCE) / 10 : null,
      insideCorridor: hasNerve && Boolean(nerve & NERVE_LOW_CONFIDENCE),
    };
  };
}

let cachedField: AnatomyField | null = null;
let inflight: Promise<AnatomyField> | null = null;

export function loadAnatomyField(): Promise<AnatomyField> {
  if (cachedField) return Promise.resolve(cachedField);
  if (!inflight) {
    inflight = fetch("/bodies/anatomy/mhr-soma-v1.anatomy.bin")
      .then((res) => {
        if (!res.ok) throw new Error(`Anatomy asset HTTP ${res.status}`);
        return res.arrayBuffer();
      })
      .then((buf) => {
        cachedField = decodeAnatomyBinary(buf);
        return cachedField;
      })
      .finally(() => {
        inflight = null;
      });
  }
  return inflight;
}
