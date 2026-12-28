/** Shared Studio Scene contract & deterministic layout solver (`config/studio-scene.json`).
 *
 *  Framework-free and app-agnostic so `web/inkmap`, `web/kiosk`, and future viewers share
 *  one exact geometry/lighting specification compiled from `config/sim2/supports/*.yaml`,
 *  `urdf/xarm7.urdf`, `config/palette_geometry.json`, and `config/lights.json`. */
import sceneJson from "../../../config/studio-scene.json" with { type: "json" };
import poseSupportsJson from "../../../config/inkmap/pose-supports.json" with { type: "json" };

export type StudioLightingPreset = "low-key" | "studio";

export interface FittedPadSpec {
  name: string;
  center_m: [number, number, number];
  size_m: [number, number, number];
  quaternion_xyzw: [number, number, number, number];
  tilt_deg: number;
  is_armrest: boolean;
}

export interface FittedBolsterSpec {
  name: string;
  center_m: [number, number, number];
  radius_m: number;
  length_m: number;
  axis_xy: [number, number];
}

export interface PoseSupportRecord {
  support_id: string;
  support_kind: "bed" | "chair" | "floor";
  floor_z_m: number;
  long_axis_xy: [number, number];
  pads: FittedPadSpec[];
  bolsters?: FittedBolsterSpec[];
}

export const POSE_SUPPORTS = (poseSupportsJson.poses ?? {}) as unknown as Record<string, PoseSupportRecord>;

export interface PadSpec {
  width_m?: number;
  length_m?: number;
  foam_thickness_m?: number;
}

export interface SupportSpec {
  id: string;
  display_name: string;
  seat_height_m: number;
  pads: Record<string, PadSpec>;
  armrest_side?: "left" | "right";
}

export interface RobotSpec {
  model: string;
  urdf: string;
  base_height_m: number;
  upper_arm_m: number;
  elbow_offset_m: number;
  forearm_m: number;
  wrist_m: number;
  tool_length_m: number;
  pedestal_height_m: number;
}

export interface RigObstaclePart {
  id: string;
  group: string;
  kind: "box" | "cylinder";
  center_m: [number, number, number];
  size_m?: [number, number, number];
  radius_m?: number;
  height_m?: number;
  rpy_rad: [number, number, number];
  rgba: [number, number, number, number];
}

export interface StudioAssetsSpec {
  xarm7_glb: string;
  /** The same arm reaching over a bed from the low rolling base. */
  xarm7_raised_glb: string;
  rolling_base_glb: string;
  palette_glb: string;
  rinse_glb: string;
}

export interface RigSpec {
  palette_revision: string;
  palette_size_m: [number, number, number];
  palette_caps: number;
  /** The wheeled office-chair base: the arm's mounting plane over the floor, lowest and highest. */
  rolling_base: { lift_m: [number, number] };
  rinse_radius_m: number;
  rinse_height_m: number;
  side_table_size_m: [number, number, number];
  desk_parts: RigObstaclePart[];
  lower_table: RigObstaclePart;
  overhead: {
    model: string;
    camera: string;
    placement: string;
    optical_pivot_m: [number, number, number];
    guard_only_ids: string[];
    uncertainty_basis: string;
    uncertainty_m: { head: number; arm: number; clamp: number };
    head_parts: RigObstaclePart[];
    boom_parts: RigObstaclePart[];
  };
}

export interface LightingSpec {
  label: string;
  background: string;
  floor: string;
  wall: string;
  ambient_intensity: number;
  key_color: string;
  key_intensity: number;
  rim_color: string;
  rim_intensity: number;
}

export interface StudioSceneContract {
  schema: string;
  assets: StudioAssetsSpec;
  supports: Record<string, SupportSpec>;
  robot: RobotSpec;
  rig: RigSpec;
  lighting_presets: Record<StudioLightingPreset, LightingSpec>;
}

export const STUDIO_SCENE = sceneJson as unknown as StudioSceneContract;

export interface StudioBounds {
  min: [number, number, number];
  max: [number, number, number];
}

export interface SiteRigGeometry {
  site_origin_m: [number, number, number];
  site_u_axis: [number, number, number];
  site_v_axis: [number, number, number];
  site_normal: [number, number, number];
  camera_pole_pos_m: [number, number, number];
  robot_base_pos_m: [number, number, number];
  robot_yaw_rad: number;
  center_qpos_rad?: number[];
}

export interface SetupOverlaySlot {
  id: string;
  label: string;
  role: string;
  u_m: number;
  v_m: number;
  size_m: number;
  required_for_orientation?: boolean;
}

export interface StudioSetupOverlaySpec {
  rigGeometry: SiteRigGeometry;
  clearZoneUvM?: [number, number];
  slots?: SetupOverlaySlot[];
  poleLabel?: string;
  feasibilityGrade?: string;
  empiricalStatus?: import("./rig-qa.ts").RigQaStatus;
}

export interface SharedStudioLayout {
  support: SupportSpec | null;
  fittedSupport: PoseSupportRecord | null;
  supportKind: "floor" | "bed" | "chair";
  floorZ: number;
  center: [number, number, number];
  lightPos: [number, number, number];
  rimLightPos: [number, number, number];
  supportOrigin: [number, number, number];
  robotBasePos: [number, number, number];
  robotMountZ: number;
  robotYawRad: number;
  /** What the arm stands on: the rig's desk, or the wheeled office-chair base beside a bed. */
  armStand: "desk" | "rolling-base";
  cameraPosition: [number, number, number];
  cameraTarget: [number, number, number];
  sideTablePos: [number, number, number];
}

/** The transform that holds the rig still: it maps the layout's world frame into the robot
 *  mount frame (the robot base at the origin with zero yaw). Applied to a whole scene, it keeps
 *  the arm, desk and overhead boom where the real ones are bolted down, and moves the body and
 *  support to the place the layout puts them relative to the arm. */
export interface RigAnchor {
  position: [number, number, number];
  yawRad: number;
}

export function rigAnchor(layout: SharedStudioLayout): RigAnchor {
  const [rx, ry] = layout.robotBasePos;
  const rz = layout.robotMountZ;
  const c = Math.cos(-layout.robotYawRad);
  const s = Math.sin(-layout.robotYawRad);
  return {
    position: [-(c * rx - s * ry), -(s * rx + c * ry), -rz],
    yawRad: -layout.robotYawRad,
  };
}

/** A point in the layout's world frame, expressed in the frame `rigAnchor` holds still. */
export function toRigFrame(anchor: RigAnchor, p: [number, number, number]): [number, number, number] {
  const c = Math.cos(anchor.yawRad);
  const s = Math.sin(anchor.yawRad);
  return [
    c * p[0] - s * p[1] + anchor.position[0],
    s * p[0] + c * p[1] + anchor.position[1],
    p[2] + anchor.position[2],
  ];
}

export function lookupSupportSpec(supportId: string | null | undefined): SupportSpec | null {
  if (!supportId) return null;
  const key = supportId.trim().toLowerCase();
  if (STUDIO_SCENE.supports[key]) return STUDIO_SCENE.supports[key];
  if (key.includes("bed") || key.includes("table")) return STUDIO_SCENE.supports["tattoo-bed-v1"] ?? null;
  if (key.includes("left-armrest")) return STUDIO_SCENE.supports["tattoo-chair-left-armrest-v1"] ?? null;
  if (key.includes("right-armrest")) return STUDIO_SCENE.supports["tattoo-chair-right-armrest-v1"] ?? null;
  if (key.includes("chair")) return STUDIO_SCENE.supports["tattoo-chair-v1"] ?? null;
  return null;
}

/** The spot worked on, and where that part joins the trunk. The second says which side of the body the site is on: a
 *  turned head rolls the skin of the neck over the middle of the body, and its collarbone stays on its own side. */
export interface StudioSitePoint {
  spot: [number, number, number];
  root: [number, number, number];
}

/** Compute grounded Z-up world placements for every shared studio element from the posed body bounds.
 *  When `contactZ` (the torso/pelvis 5th-percentile height on the support) is supplied, the bed
 *  mattress or chair seat meets the body flush instead of dropping to a dangling foot/hand `minZ`.
 *  With no solved rig, the arm and the overhead camera go beside `site`, or the body's middle. */
export function resolveStudioLayout(
  supportId: string | null | undefined,
  bounds: StudioBounds,
  contactZ?: number,
  poseId?: string | null,
  rigGeometry?: SiteRigGeometry | null,
  site?: StudioSitePoint | null,
): SharedStudioLayout {
  const [minX, minY, minZ] = bounds.min;
  const [maxX, maxY, maxZ] = bounds.max;
  const cx = (minX + maxX) * 0.5;
  const cy = (minY + maxY) * 0.5;
  const fittedSupport = poseId ? POSE_SUPPORTS[poseId] ?? null : null;
  const support = lookupSupportSpec(fittedSupport?.support_id ?? supportId);
  const supportKind: "floor" | "bed" | "chair" = fittedSupport
    ? fittedSupport.support_kind
    : !support
      ? "floor"
      : support.id.includes("bed")
        ? "bed"
        : "chair";

  const plinthH = support ? Math.min(support.seat_height_m, 0.58) : 0;
  const isUprightSeated = Boolean(poseId && poseId.startsWith("seated-"));
  const supportTopZ = contactZ ?? minZ + 0.02;
  const floorZ = fittedSupport
    ? fittedSupport.floor_z_m
    : !support
      ? minZ - 0.004
      : isUprightSeated
        ? minZ
        : Math.min(minZ - 0.02, supportTopZ - plinthH);
  const halfWidth = supportKind === "bed"
    ? ((support?.pads.bed?.width_m ?? 0.72) * 0.5)
    : ((support?.pads.seat?.width_m ?? 0.53) * 0.5 + 0.14);

  // Align the robot desk along the body's short axis so they never
  // collide with the head or feet (crucial for X-aligned side-lying poses).
  const isXAligned = Boolean(fittedSupport && Math.abs(fittedSupport.long_axis_xy[0]) > 0.7);
  let robotMountZ = floorZ + 0.72;
  let robotBasePos: [number, number, number];
  let robotYawRad: number;
  let rimLightPos: [number, number, number];
  // The arm rolls up to a bed on its chair base. A site's own setup was solved with the arm on its desk, so it keeps it.
  const armStand = supportKind === "bed" && !rigGeometry ? "rolling-base" : "desk";
  if (armStand === "rolling-base") robotMountZ = floorZ + STUDIO_SCENE.rig.rolling_base.lift_m[1];

  if (rigGeometry) {
    const [rx, ry, rz] = rigGeometry.robot_base_pos_m;
    robotBasePos = [rx, ry, floorZ];
    robotMountZ = Math.max(floorZ + 0.18, rz);
    robotYawRad = rigGeometry.robot_yaw_rad;
    rimLightPos = [rx + 0.65, ry + 0.65, maxZ + 0.55];
  } else if (isXAligned) {
    // The arm stands on the side the site is on, beside it; with no site, at the body's middle.
    const side = site && site.root[1] > cy ? 1 : -1;
    const robotX = site ? site.spot[0] : cx;
    const robotY = (side > 0 ? Math.max(maxY, cy + halfWidth) : Math.min(minY, cy - halfWidth)) + side * 0.54;
    robotBasePos = [robotX, robotY, floorZ];
    robotYawRad = -side * Math.PI * 0.5;
    rimLightPos = [robotX + 0.6, robotY + side * 0.85, maxZ + 0.55];
  } else {
    // In the unsupported standing preview, leave space between the hanging hand
    // and the wrist assembly. A site-specific rig pose uses the branch above.
    const deskGap = supportId === "standing-reference-v1" ? 0.62 : 0.42;
    const side = site && site.root[0] < cx ? -1 : 1;
    const robotX = (side > 0 ? Math.max(maxX, cx + halfWidth) : Math.min(minX, cx - halfWidth)) + side * deskGap;
    const robotY = site ? site.spot[1] : cy;
    robotBasePos = [robotX, robotY, floorZ];
    robotYawRad = side > 0 ? Math.PI : 0;
    rimLightPos = [robotX + side * 0.85, robotY + 0.6, maxZ + 0.55];
  }
  const [aimX, aimY, aimZ] = site?.spot ?? [cx, cy, maxZ];
  const sideTablePos: [number, number, number] = [robotBasePos[0] + 0.04, robotBasePos[1] - 0.52, floorZ];

  return {
    support,
    fittedSupport,
    supportKind,
    floorZ,
    center: [cx, cy, (minZ + maxZ) * 0.5],
    lightPos: [cx, cy, maxZ + 0.92],
    rimLightPos,
    supportOrigin: [cx, cy, supportTopZ],
    robotBasePos,
    robotMountZ,
    robotYawRad,
    armStand,
    cameraPosition: rigGeometry?.camera_pole_pos_m ?? [
      aimX + 0.4 * Math.cos(robotYawRad), aimY + 0.4 * Math.sin(robotYawRad), maxZ + 0.65,
    ],
    cameraTarget: rigGeometry?.site_origin_m ?? [aimX, aimY, aimZ],
    sideTablePos,
  };
}
