/** Which way a placement's tile top points on the surface, independent of how rotation numbers are stored. */
import * as THREE from "three";
import { frameAt, type Anchor } from "./anchor.ts";
import type { AtlasIndex } from "./atlas.ts";

/** The turn from `towards` to the design's top, degrees, clockwise as seen from outside the skin. */
export function clockwiseFrom(rest: THREE.BufferGeometry, anchor: Anchor, rotationRad: number, towards: THREE.Vector3): number {
  const frame = frameAt(rest, anchor, rotationRad);
  const reference = towards.clone().addScaledVector(frame.n, -towards.dot(frame.n)).normalize();
  const anticlockwise = Math.atan2(new THREE.Vector3().crossVectors(reference, frame.v).dot(frame.n), reference.dot(frame.v));
  return -THREE.MathUtils.radToDeg(anticlockwise);
}

/** The stored rotation that stands a design upright at this anchor: none on most of the body, and on an arm the turn
 *  from the body's up to the limb's. It is measured for the anchor, so it follows the skin where the body's up, which
 *  stored rotations are measured from, stands nearly square to the surface. */
export function uprightRotation(atlas: AtlasIndex, rest: THREE.BufferGeometry, anchor: Anchor): number {
  const up = atlas.upAt(anchor.face);
  return up.z === 1 ? 0 : THREE.MathUtils.degToRad(clockwiseFrom(rest, anchor, 0, up));
}
