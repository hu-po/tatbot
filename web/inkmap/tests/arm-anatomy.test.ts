import { before, test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import * as THREE from "three";
import { GLTFLoader } from "three/examples/jsm/loaders/GLTFLoader.js";
import { anchorToPoint, faceCentroids, frameAt, type Anchor } from "../src/core/anchor.ts";
import { AtlasIndex, parseAtlas } from "../src/core/atlas.ts";
import { BODY_SPEC, MODEL_SPEC_ID, buildSkin } from "../src/core/body.ts";
import { uprightRotation } from "../src/core/landmarks.ts";

// The rest surface is a T-pose, palms down: arms lie along x, so left and right, inner and outer, and up all differ
// from a body standing with its arms down. Each claim here is about where the skin is, not what it is called.
let index: AtlasIndex;
let rest: THREE.BufferGeometry;
let centroids: Float32Array;

before(async () => {
  const bytes = readFileSync(new URL(`../public/${BODY_SPEC.path}`, import.meta.url));
  const gltf = await new GLTFLoader().parseAsync(bytes.buffer.slice(bytes.byteOffset, bytes.byteOffset + bytes.byteLength), "");
  const skin = buildSkin(gltf.scene);
  rest = skin.geometry;
  centroids = faceCentroids(rest);
  const atlas = parseAtlas(JSON.parse(readFileSync(new URL(`../public/bodies/${MODEL_SPEC_ID}.regions.json`, import.meta.url), "utf8")), centroids.length / 3);
  index = new AtlasIndex(atlas, skin.geometry, skin.centroids);
});

const centre = (face: number) => new THREE.Vector3().fromArray(centroids, 3 * face);
const SIDES = [["left", 1], ["right", -1]] as const;
const site = (id: string, laterality: "left" | "right", aspect: string | null = null, level: "upper" | "lower" | null = null) =>
  ({ id, laterality, aspect, level });
const placed = (anchor: Anchor) => anchorToPoint(rest, anchor);
const centreOf = (face: number): Anchor => ({ face, barycentric: [1 / 3, 1 / 3, 1 / 3] });

for (const [side, sign] of SIDES) {
  test(`${side} arm: outer is the lateral face of the upper arm and the back of the forearm, inner the other side`, () => {
    for (const id of ["bicep", "tricep", "forearm"]) {
      const outer = placed(index.anchorFor(site(id, side, "outer")));
      const inner = placed(index.anchorFor(site(id, side, "inner")));
      assert.ok(outer.n.z > 0.25, `outer ${id} faces out, up on the rest surface: ${outer.n.z}`);
      assert.ok(inner.n.z < -0.25, `inner ${id} faces the body, down on the rest surface: ${inner.n.z}`);
      assert.ok(outer.p.z > inner.p.z);
    }
  });

  test(`${side} arm: the outer bicep is the middle of the upper arm, nowhere near the armpit`, () => {
    const { p } = placed(index.anchorFor(site("bicep", side, "outer")));
    assert.ok(Math.abs(p.x) > 0.27 && Math.abs(p.x) < 0.37, `along the arm: ${p.x}`);
    assert.ok(p.x * sign > 0);
  });

  test(`${side} arm: upper is toward the shoulder on every long arm site`, () => {
    for (const id of ["bicep", "tricep", "forearm"]) {
      const upper = placed(index.anchorFor(site(id, side, null, "upper"))).p;
      const lower = placed(index.anchorFor(site(id, side, null, "lower"))).p;
      assert.ok(Math.abs(upper.x) < Math.abs(lower.x) - 0.02, `${id}: upper ${upper.x}, lower ${lower.x}`);
    }
    assert.equal(index.describe(index.anchorFor(site("bicep", side, "outer", "upper")))?.level, "upper");
  });

  test(`${side} arm: above and below follow the limb, as they do on a hanging arm`, () => {
    const elbow = placed(index.anchorFor(site("elbow", side))).p;
    const walk = (kind: "above" | "below") => index.anchorForPhraseDetailed({ ...site("elbow", side), relation: { kind, offset_m: 0.0508, render: "two inches" } });
    const above = walk("above"), below = walk("below");
    assert.ok(Math.abs(placed(above.anchor).p.x) < Math.abs(elbow.x) - 0.03, "above is toward the shoulder");
    assert.ok(Math.abs(placed(below.anchor).p.x) > Math.abs(elbow.x) + 0.03, "below is toward the wrist");
    assert.ok(Math.abs(above.relative!.achieved_m - 0.0508) < 0.012, `walked ${above.relative!.achieved_m} of 50.8 mm`);
  });

  test(`${side} arm: upright is along the limb all the way round it, with no jump at the outer line`, () => {
    const shoulderward = new THREE.Vector3(-sign, 0, 0);
    for (let face = 0; face < centroids.length / 3; face++) {
      const anchor = centreOf(face), ref = index.regionOf(face), x = centre(face).x * sign;
      if (!ref || ref.laterality !== side || !["bicep", "tricep", "forearm"].includes(ref.id) || x < 0.28 || !index.isValidAnchor(anchor)) continue;
      const { n, v: top } = frameAt(rest, anchor, uprightRotation(index, rest, anchor));
      // Where a limb flares its skin leans off the axis, so the top can only point as far along it as the skin allows.
      const along = shoulderward.clone().addScaledVector(n, -shoulderward.dot(n)).normalize();
      assert.ok(top.dot(along) > 0.99, `${ref.id} face ${face}: its top is ${top.dot(along).toFixed(3)} of the way along the skin to the shoulder`);
    }
  });
}

// Independent skin probes on the fixed SOMA topology. In index-to-little order these
// are the faces over the four registered MCP centres, then the faces 17 mm farther
// along each proximal phalanx. Dorsal and volar probes are selected separately.
const registeredSkin = {
  left: {
    mcp: [10757, 10898, 11231, 11456],
    dorsalPhalanx: [11255, 11598, 11974, 12749],
    volarPhalanx: [12160, 12595, 12204, 12996],
    volarMetacarpal: [10270, 10293, 10259, 10920],
    deltoidInsertion: 6747, innerUpperArm: 7000, beyondInsertion: 6742,
  },
  right: {
    mcp: [28810, 28948, 28940, 29510],
    dorsalPhalanx: [29312, 29656, 29632, 30801],
    volarPhalanx: [30215, 30646, 30258, 31050],
    volarMetacarpal: [28648, 28349, 28313, 28974],
    deltoidInsertion: 24799, innerUpperArm: 25055, beyondInsertion: 24801,
  },
};

for (const [side] of SIDES) {
  const probes = registeredSkin[side];
  const expectSite = (face: number, id: string) =>
    assert.deepEqual(index.regionOf(face), { id, laterality: side }, `face ${face} should be ${side} ${id}`);

  test(`${side} knuckles cover all four MCP heads and end before the finger shafts`, () => {
    for (const face of probes.mcp) expectSite(face, "knuckles");
    for (const face of probes.dorsalPhalanx) expectSite(face, "fingers");
  });

  test(`${side} palm covers the volar metacarpals and ends before the finger shafts`, () => {
    for (const face of probes.volarMetacarpal) expectSite(face, "palm");
    for (const face of probes.volarPhalanx) expectSite(face, "fingers");
  });

  test(`${side} shoulder cap tapers to the skin over the deltoid insertion`, () => {
    expectSite(probes.deltoidInsertion, "shoulder_cap");
    expectSite(probes.innerUpperArm, "tricep");
    expectSite(probes.beyondInsertion, "tricep");
  });
}

// Measured BodyParts3D MCP joint centres on this rest mesh, (y, |x|) in metres,
// from index to little finger.
const registeredMcpLine = {
  left: [[-0.0085, 0.7836], [0.0121, 0.7820], [0.0321, 0.7755], [0.0494, 0.7663]],
  right: [[-0.0113, 0.7815], [0.0096, 0.7796], [0.0306, 0.7732], [0.0474, 0.7643]],
} as const;

const mcpXAt = (side: "left" | "right", y: number): number => {
  const joints = registeredMcpLine[side];
  for (let i = 1; i < joints.length; i++) {
    const [y0, x0] = joints[i - 1], [y1, x1] = joints[i];
    if (y <= y1) return THREE.MathUtils.lerp(x0, x1, Math.max(0, (y - y0) / (y1 - y0)));
  }
  return joints[joints.length - 1][1];
};

// How far each of a site's faces sits along the arm, from the body's midline, in metres.
const alongArm = (id: string, side: "left" | "right") => index.facesOf(id, side).map((face) => Math.abs(centre(face).x));
// The arm's width, front to back, in the 2 cm slab around a distance along it.
const armWidth = (x: number, sign: number) => {
  let front = Infinity, back = -Infinity;
  for (let face = 0; face < centroids.length / 3; face++) {
    const c = centre(face);
    if (Math.abs(c.x * sign - x) < 0.01) { front = Math.min(front, c.y); back = Math.max(back, c.y); }
  }
  return back - front;
};

for (const [side, sign] of SIDES) {
  test(`${side} arm: the wrist is where the arm is narrowest, with the forearm on one side and the hand on the other`, () => {
    const at = (id: string) => Math.abs(placed(index.anchorFor(site(id, side))).p.x);
    const forearm = at("forearm"), wrist = at("wrist"), hand = at("hand");
    assert.ok(forearm < wrist && wrist < hand, `forearm ${forearm}, wrist ${wrist}, hand ${hand}`);
    assert.ok(armWidth(wrist, sign) < armWidth(forearm, sign) && armWidth(wrist, sign) < armWidth(hand, sign) - 0.02,
      `widths: forearm ${armWidth(forearm, sign)}, wrist ${armWidth(wrist, sign)}, hand ${armWidth(hand, sign)}`);
    // The forearm stops at the wrist: none of it is out where the hand has widened.
    assert.ok(Math.max(...alongArm("forearm", side)) < wrist);
  });

  test(`${side} arm: the knuckles are at the base of the fingers, and every finger is a finger to its tip`, () => {
    const knuckleFaces = index.facesOf("knuckles", side);
    const knuckles = alongArm("knuckles", side), fingers = alongArm("fingers", side);
    const tip = Math.max(...fingers);
    const knuckleMax = Math.max(...knuckles);
    assert.ok(knuckleMax < tip - 0.05, `knuckles reach ${knuckleMax}, 5 cm short of the tip at ${tip}`);
    // The back of the hand separates wrist and knuckles even at the shorter 5th metacarpal.
    assert.ok(Math.min(...knuckles) > Math.max(...alongArm("wrist", side)) + 0.025, "the back of the hand lies between wrist and knuckles");
    // The knuckle band sits on the measured MCP line across all four digits.
    const offsets = knuckleFaces.map((face) => {
      const c = centre(face);
      return Math.abs(c.x) - mcpXAt(side, c.y);
    }).sort((a, b) => a - b);
    const medianOffset = offsets[Math.floor(offsets.length / 2)];
    assert.ok(Math.abs(medianOffset) < 0.005, `median knuckle offset ${medianOffset} m from MCP line`);
    assert.ok(offsets[0] >= -0.02 && offsets[offsets.length - 1] <= 0.008,
      `knuckle offsets [${offsets[0]}, ${offsets[offsets.length - 1]}] m around MCP line`);
    // Past the knuckle band every non-thumb face is fingers (the thumb tip reaches past the MCP line),
    // and the four fingers span most of the hand's width.
    const beyond = index.facesOf("fingers", side).filter((face) => Math.abs(centre(face).x) > knuckleMax);
    const across = beyond.map((face) => centre(face).y);
    assert.ok(Math.max(...across) - Math.min(...across) > 0.06, `fingers span ${Math.max(...across) - Math.min(...across)} m across the hand`);
    for (let face = 0; face < centroids.length / 3; face++) {
      const ref = index.regionOf(face);
      const c = centre(face);
      if (ref?.laterality === side && ref.id !== "thumb" && (Math.abs(c.x) > knuckleMax || Math.abs(c.x) > mcpXAt(side, c.y) + 0.007)) {
        assert.equal(ref.id, "fingers", `face ${face}`);
      }
    }
  });
}

test("everywhere off the arm, up is the body's and upright needs no turn, exactly", () => {
  for (let face = 0; face < centroids.length / 3; face += 7) {
    const ref = index.regionOf(face);
    if (!ref || ["shoulder_cap", "bicep", "tricep", "elbow", "elbow_ditch", "forearm", "wrist", "hand", "palm", "fingers", "knuckles", "thumb", "shoulder_blade"].includes(ref.id)) continue;
    const up = index.upAt(face);
    assert.ok(up.x === 0 && up.y === 0 && up.z === 1, `${ref.id} face ${face}`);
    assert.equal(uprightRotation(index, rest, centreOf(face)), 0);
  }
});

test("up turns smoothly over the shoulder rather than switching", () => {
  const up = (x: number) => { let best = 0, gap = Infinity; for (let f = 0; f < centroids.length / 3; f++) { const ref = index.regionOf(f); if (ref?.laterality === "left" && ["shoulder_cap", "bicep"].includes(ref.id) && Math.abs(centre(f).x - x) < gap) { gap = Math.abs(centre(f).x - x); best = f; } } return index.upAt(best); };
  const steps = [0.2, 0.215, 0.23, 0.245, 0.26, 0.275].map(up);
  for (let i = 1; i < steps.length; i++) assert.ok(steps[i].angleTo(steps[i - 1]) < 0.6, `${i}: ${steps[i].angleTo(steps[i - 1])} rad between neighbours`);
  assert.ok(up(0.19).z > 0.99 && up(0.3).x < -0.99);
});

test("legs keep their inner and outer: the thigh's outer side still faces away from the midline", () => {
  for (const [side, sign] of SIDES) {
    const outer = placed(index.anchorFor(site("thigh", side, "outer"))), inner = placed(index.anchorFor(site("thigh", side, "inner")));
    assert.ok(outer.n.x * sign > 0.35 && inner.n.x * sign < -0.35);
    assert.ok(placed(index.anchorFor(site("shin", side, "outer"))).n.x * sign > 0.35);
  }
});
