import test from "node:test";
import assert from "node:assert/strict";
import { ATLAS_POSES, listAtlasPoses, resolveAtlasPose } from "../src/core/atlas-poses.ts";
import { computeStudioLayout, STUDIO_SCENE, supportKindForPose } from "../src/core/environment.ts";
import { routeStudioMessage } from "../src/core/studio-agent.ts";
import { POSE_SUPPORTS, resolveStudioLayout } from "../../shared/studio-scene/contract.ts";

test("loads shared studio-scene contract and maps SOMA poses to grounded Z-up layout", () => {
  assert.equal(STUDIO_SCENE.schema, "tatbot.studio-scene/1");
  assert.ok(STUDIO_SCENE.robot.upper_arm_m > 0.25 && STUDIO_SCENE.robot.forearm_m > 0.3);
  assert.equal(supportKindForPose("standing-neutral"), "floor");
  assert.equal(supportKindForPose("supine"), "bed");
  assert.equal(supportKindForPose("reclined-seated"), "chair");

  const standing = computeStudioLayout("standing-neutral", { min: [-0.3, -0.2, 0], max: [0.3, 0.2, 1.72] });
  assert.equal(standing.supportKind, "floor");
  assert.ok(standing.floorZ < 0 && standing.floorZ > -0.02);
  assert.ok(standing.lightPos[2] > 2.4);
  assert.ok(standing.robotBasePos[0] - 0.3 >= 0.62);

  const supine = computeStudioLayout("supine", { min: [-0.35, -0.9, 0.5], max: [0.35, 0.9, 0.85] });
  assert.equal(supine.supportKind, "bed");
  assert.equal(supine.support?.id, "tattoo-bed-v1");
  assert.ok(supine.floorZ < supine.supportOrigin[2]);
  assert.ok(supine.robotBasePos[0] >= 0.69);

  // The arm rolls up to a bed on its chair base, within the base's lift, and stands on the desk elsewhere
  assert.equal(standing.armStand, "desk");
  assert.equal(supine.armStand, "rolling-base");
  const [low, high] = STUDIO_SCENE.rig.rolling_base.lift_m;
  const lift = supine.robotMountZ - supine.floorZ;
  assert.ok(lift >= low - 1e-9 && lift <= high + 1e-9);

  // Explicit contactZ lifts bed/seat flush to the torso/pelvis instead of dangling limbs
  const groundedBed = resolveStudioLayout("tattoo-bed-v1", { min: [-0.3, -0.9, -0.34], max: [0.3, 0.9, 0.24] }, -0.13, "prone");
  assert.equal(groundedBed.supportOrigin[2], -0.13);
  assert.ok(groundedBed.floorZ < -0.6);

  const groundedSeated = resolveStudioLayout(
    "tattoo-chair-right-armrest-v1",
    { min: [-0.3, -0.4, -0.69], max: [0.3, 0.4, 0.72] },
    -0.21,
    "seated-upright-arm-table",
  );
  assert.ok(groundedSeated.fittedSupport);
  assert.ok(groundedSeated.fittedSupport?.pads.some((p) => p.name === "right-armrest"));

  // Side-lying poses rotate the rig to approach along the bed's short axis (-Y -> +Y)
  const sideLying = resolveStudioLayout(
    "tattoo-bed-v1",
    { min: [-0.98, -0.35, -0.32], max: [0.78, 0.34, 0.35] },
    undefined,
    "side-lying-left",
  );
  assert.ok(Math.abs(sideLying.robotYawRad - Math.PI * 0.5) < 1e-6);
  assert.ok(sideLying.robotBasePos[1] < -0.8);

  const kneeBolster = resolveStudioLayout(
    "tattoo-bed-v1",
    { min: [-0.35, -0.9, -0.15], max: [0.35, 0.9, 0.3] },
    undefined,
    "supine-knee-bolster",
  );
  assert.ok(kneeBolster.fittedSupport?.bolsters?.some((b) => b.name === "knee-bolster"));
});

test("atlas pose catalog and chat router expose every supported catalog pose", () => {
  assert.deepEqual(ATLAS_POSES.map(p => p.id).sort(), Object.keys(POSE_SUPPORTS).sort());
  assert.equal(listAtlasPoses().poses.length, ATLAS_POSES.length);
  for (const { id, supportKind } of ATLAS_POSES) {
    assert.equal(resolveAtlasPose(id)?.pose.id, id);
    assert.equal(supportKind, POSE_SUPPORTS[id].support_kind);
  }
  assert.equal(resolveAtlasPose("prone")?.pose.id, "prone");
  assert.equal(resolveAtlasPose("sit upright")?.pose.id, "seated-upright-arm-table");
  assert.equal(resolveAtlasPose("calf")?.pose.id, "prone");
  assert.equal(listAtlasPoses("calf").poses[0]?.id, "prone");

  assert.deepEqual(routeStudioMessage("list atlas poses", false), { kind: "list_poses", filter: undefined });
  assert.deepEqual(routeStudioMessage("poses for shoulder", false), { kind: "list_poses", filter: "shoulder" });
  assert.deepEqual(routeStudioMessage("pose prone", false), { kind: "set_pose", poseQuery: "prone" });
  assert.deepEqual(routeStudioMessage("lie on stomach", false), { kind: "set_pose", poseQuery: "lie on stomach" });
});

test("views find the same sided candidates without changing tattoo rankings", () => {
  const ids = (q: string) => listAtlasPoses(q).poses.map(p => p.id);
  assert.deepEqual(ids("ultrasound carotid left"), ["supine-neck-extended-right"]);
  assert.equal(resolveAtlasPose("ultrasound.carotid.left")?.pose.id, "supine-neck-extended-right");
  assert.deepEqual(ids("ultrasound.wrist.volar.left"), ["seated-upright-arm-table-left"]);
  assert.deepEqual(ids("ultrasound reflux right"), ["standing-supported-leg-unloaded-right"]);
  assert.equal(ids("calf")[0], "prone");
});
