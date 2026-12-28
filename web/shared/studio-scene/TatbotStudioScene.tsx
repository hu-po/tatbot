import { Suspense, useEffect, useMemo } from "react";
import { useGLTF } from "@react-three/drei";
import { BufferGeometry, Color, Euler, Float32BufferAttribute, Matrix4, Object3D, Quaternion, Vector3 } from "three";
import {
  resolveStudioLayout,
  STUDIO_SCENE,
  type FittedBolsterSpec,
  type FittedPadSpec,
  type LightingSpec,
  type PoseSupportRecord,
  type RigObstaclePart,
  type SharedStudioLayout,
  type SiteRigGeometry,
  type StudioBounds,
  type StudioLightingPreset,
  type StudioSetupOverlaySpec,
  type StudioSitePoint,
  type SupportSpec,
} from "./contract.ts";
import { AMBER, MINT, PURPLE, RED } from "../palette.ts";

export interface TatbotStudioSceneProps {
  supportId: string | null | undefined;
  bounds: StudioBounds;
  contactZ?: number;
  poseId?: string | null;
  rigGeometry?: SiteRigGeometry | null;
  site?: StudioSitePoint | null;
  setupOverlay?: StudioSetupOverlaySpec | null;
  lighting?: StudioLightingPreset;
  assetBaseUrl?: string;
  showRoom?: boolean;
  showRobot?: boolean;
  showSupport?: boolean;
  showRig?: boolean;
}

/** Shared Tatbot Studio Scene driven 100% by canonical `urdf/` GLBs and `config/studio-scene.json`
 *  (compiled from `config/sim2/supports/*.yaml`, `config/sim2/rig-scene-obstacles.yaml`,
 *  `urdf/xarm7.urdf`, `urdf/rolling_base.urdf`, the fitted palette's URDF, and `urdf/rinse.urdf`). */
export function TatbotStudioScene({
  supportId,
  bounds,
  contactZ,
  poseId,
  rigGeometry,
  site,
  setupOverlay,
  lighting = "low-key",
  assetBaseUrl = "/",
  showRoom = true,
  showRobot = true,
  showSupport = true,
  showRig = true,
}: TatbotStudioSceneProps) {
  const effectiveRig = rigGeometry ?? setupOverlay?.rigGeometry ?? null;
  const layout = useMemo(
    () => resolveStudioLayout(supportId, bounds, contactZ, poseId, effectiveRig, site),
    [supportId, bounds, contactZ, poseId, effectiveRig, site],
  );
  const light = STUDIO_SCENE.lighting_presets[lighting] ?? STUDIO_SCENE.lighting_presets["low-key"];
  const base = assetBaseUrl.endsWith("/") ? assetBaseUrl : `${assetBaseUrl}/`;

  return (
    <group name="tatbot-studio-scene">
      <color attach="background" args={[light.background]} />
      <ambientLight intensity={light.ambient_intensity} />
      {showRoom && <StudioRoom floorZ={layout.floorZ} light={light} />}
      <OverheadAndRimLights layout={layout} light={light} />
      {showSupport && layout.fittedSupport ? (
        <FittedSupportPads fitted={layout.fittedSupport} floorZ={layout.floorZ} />
      ) : showSupport && layout.support ? (
        layout.supportKind === "bed"
          ? <HydraulicBed support={layout.support} origin={layout.supportOrigin} floorZ={layout.floorZ} />
          : <HydraulicChair support={layout.support} origin={layout.supportOrigin} floorZ={layout.floorZ} />
      ) : null}
      {(showRobot || showRig) && (
        <RealTatbotRig
          layout={layout}
          base={base}
          showRobot={showRobot}
          showRig={showRig}
        />
      )}
      {showRig && <OverheadAssembly layout={layout} />}
      {setupOverlay && <SiteSetupOverlay overlay={setupOverlay} />}
    </group>
  );
}

function StudioRoom({ floorZ, light }: { floorZ: number; light: LightingSpec }) {
  return (
    <group position={[0, 0, floorZ]} name="studio-room">
      {/* Matte studio floor */}
      <mesh>
        <circleGeometry args={[4.2, 40]} />
        <meshStandardMaterial color={light.floor} roughness={0.95} metalness={0.05} />
      </mesh>
      {/* Subtle floor work-zone ring */}
      <mesh position={[0, 0, 0.002]}>
        <ringGeometry args={[1.55, 1.58, 48]} />
        <meshBasicMaterial color="#2f3542" transparent opacity={0.45} />
      </mesh>
      {/* Subtle studio corner backdrop walls (behind +Y and -X, open to the front camera) */}
      <mesh position={[0, 2.5, 1.5]} rotation={[Math.PI / 2, 0, 0]}>
        <planeGeometry args={[6.4, 3.0]} />
        <meshStandardMaterial color={light.wall} roughness={0.92} metalness={0.04} />
      </mesh>
      <mesh position={[-2.6, 0.2, 1.5]} rotation={[Math.PI / 2, Math.PI / 2, 0]}>
        <planeGeometry args={[5.4, 3.0]} />
        <meshStandardMaterial color={light.wall} roughness={0.92} metalness={0.04} />
      </mesh>
    </group>
  );
}

function OverheadAndRimLights({ layout, light }: { layout: SharedStudioLayout; light: LightingSpec }) {
  const [lx, ly, lz] = layout.lightPos;
  const [rx, ry, rz] = layout.rimLightPos;
  return (
    <group name="studio-lighting">
      <pointLight position={[lx, ly, lz]} intensity={light.key_intensity} distance={6} decay={1.5} color={light.key_color} />
      {/* Cool rim light behind the robot arm (matching build_scene.py low-key look) */}
      <directionalLight position={[rx, ry, rz]} intensity={light.rim_intensity} color={light.rim_color} />
    </group>
  );
}

function FittedPadMesh({ pad, floorZ }: { pad: FittedPadSpec; floorZ: number }) {
  const quat = useMemo(
    () => new Quaternion(pad.quaternion_xyzw[0], pad.quaternion_xyzw[1], pad.quaternion_xyzw[2], pad.quaternion_xyzw[3]),
    [pad.quaternion_xyzw],
  );
  const [cx, cy, cz] = pad.center_m;
  const [sx, sy, sz] = pad.size_m;
  const postH = Math.max(0.08, cz - sz * 0.5 - floorZ);

  return (
    <group name={`fitted-pad-${pad.name}`}>
      <mesh position={[cx, cy, cz]} quaternion={quat}>
        <boxGeometry args={[sx, sy, sz]} />
        <meshStandardMaterial
          color={pad.is_armrest ? "#2a2e39" : "#23262f"}
          roughness={0.84}
          metalness={0.06}
        />
      </mesh>
      {/* Telescoping floor stand under standalone armrest pads */}
      {(pad.is_armrest || pad.name === "rail" || pad.name === "arm-cradle" || pad.name === "footrest" || pad.name === "chest-rest") && (
        <>
          <mesh position={[cx, cy, floorZ + postH * 0.5]} rotation={[Math.PI / 2, 0, 0]}>
            <cylinderGeometry args={[0.018, 0.022, postH, 10]} />
            <meshStandardMaterial color="#383d4a" roughness={0.4} metalness={0.68} />
          </mesh>
          <mesh position={[cx, cy, floorZ + 0.015]} rotation={[Math.PI / 2, 0, 0]}>
            <cylinderGeometry args={[0.14, 0.16, 0.03, 16]} />
            <meshStandardMaterial color="#1f222a" roughness={0.55} metalness={0.5} />
          </mesh>
        </>
      )}
    </group>
  );
}

function FittedBolsterMesh({ bolster }: { bolster: FittedBolsterSpec }) {
  const [cx, cy, cz] = bolster.center_m;
  const [ax, ay] = bolster.axis_xy;
  // CylinderGeometry axis is local +Y; rotate around Z so +Y aligns with axis_xy in the XY plane
  const yaw = Math.atan2(ay, ax) - Math.PI * 0.5;
  return (
    <mesh position={[cx, cy, cz]} rotation={[0, 0, yaw]} name={`fitted-bolster-${bolster.name}`}>
      <cylinderGeometry args={[bolster.radius_m, bolster.radius_m, bolster.length_m, 20]} />
      <meshStandardMaterial color="#2c313d" roughness={0.88} metalness={0.04} />
    </mesh>
  );
}

/** Exact per-pose fitted pads from `tatbot_site.supports.adjust` (`config/inkmap/pose-supports.json`). */
function FittedSupportPads({ fitted, floorZ }: { fitted: PoseSupportRecord; floorZ: number }) {
  const anchorPad = fitted.pads.find((p) => p.name === "bed" || p.name === "seat") ?? fitted.pads[0];
  const [ax, ay, az] = anchorPad ? anchorPad.center_m : [0, 0, floorZ + 0.5];
  const padBottomZ = anchorPad ? az - anchorPad.size_m[2] * 0.5 : floorZ + 0.45;
  const colH = Math.max(0.12, padBottomZ - floorZ);
  const colZ = floorZ + colH * 0.5;
  const [lx, ly] = fitted.long_axis_xy;
  const baseYaw = Math.atan2(ly, lx);

  return (
    <group name={`studio-fitted-${fitted.support_kind}`}>
      {fitted.pads.map((pad) => (
        <FittedPadMesh key={pad.name} pad={pad} floorZ={floorZ} />
      ))}
      {(fitted.bolsters ?? []).map((bolster) => (
        <FittedBolsterMesh key={bolster.name} bolster={bolster} />
      ))}
      {fitted.support_kind === "bed" ? (
        <>
          <mesh position={[ax - lx * 0.42, ay - ly * 0.42, colZ]} rotation={[Math.PI / 2, 0, 0]}>
            <cylinderGeometry args={[0.055, 0.065, colH, 12]} />
            <meshStandardMaterial color="#383d4a" roughness={0.4} metalness={0.65} />
          </mesh>
          <mesh position={[ax + lx * 0.42, ay + ly * 0.42, colZ]} rotation={[Math.PI / 2, 0, 0]}>
            <cylinderGeometry args={[0.055, 0.065, colH, 12]} />
            <meshStandardMaterial color="#383d4a" roughness={0.4} metalness={0.65} />
          </mesh>
          <mesh position={[ax, ay, floorZ + 0.02]} rotation={[0, 0, baseYaw]}>
            <boxGeometry args={[1.18, 0.54, 0.04]} />
            <meshStandardMaterial color="#1f222a" roughness={0.55} metalness={0.5} />
          </mesh>
        </>
      ) : fitted.support_kind === "chair" ? (
        <>
          <mesh position={[ax, ay, colZ]} rotation={[Math.PI / 2, 0, 0]}>
            <cylinderGeometry args={[0.06, 0.075, colH, 12]} />
            <meshStandardMaterial color="#3b404e" roughness={0.35} metalness={0.7} />
          </mesh>
          <mesh position={[ax, ay, floorZ + 0.02]}>
            <boxGeometry args={[0.56, 0.72, 0.04]} />
            <meshStandardMaterial color="#1f222a" roughness={0.55} metalness={0.5} />
          </mesh>
        </>
      ) : null}
    </group>
  );
}

function HydraulicBed({ support, origin, floorZ }: { support: SupportSpec; origin: [number, number, number]; floorZ: number }) {
  const [cx, cy, topZ] = origin;
  const pad = support.pads.bed ?? {};
  const w = pad.width_m ?? 0.72;
  const l = pad.length_m ?? 1.9;
  const t = pad.foam_thickness_m ?? 0.1;
  const legH = Math.max(0.12, topZ - floorZ - t);
  const colZ = floorZ + legH * 0.5;
  return (
    <group name="studio-tattoo-bed">
      {/* Main mattress pad (exact sim2 width x length x foam thickness) */}
      <mesh position={[cx, cy, topZ - t * 0.5]}>
        <boxGeometry args={[w, l, t]} />
        <meshStandardMaterial color="#23262f" roughness={0.85} metalness={0.05} />
      </mesh>
      {/* Hydraulic dual-column studio base */}
      <mesh position={[cx, cy - l * 0.22, colZ]} rotation={[Math.PI / 2, 0, 0]}>
        <cylinderGeometry args={[0.055, 0.065, legH, 12]} />
        <meshStandardMaterial color="#383d4a" roughness={0.4} metalness={0.65} />
      </mesh>
      <mesh position={[cx, cy + l * 0.22, colZ]} rotation={[Math.PI / 2, 0, 0]}>
        <cylinderGeometry args={[0.055, 0.065, legH, 12]} />
        <meshStandardMaterial color="#383d4a" roughness={0.4} metalness={0.65} />
      </mesh>
      <mesh position={[cx, cy, floorZ + 0.02]}>
        <boxGeometry args={[w * 0.76, l * 0.62, 0.04]} />
        <meshStandardMaterial color="#1f222a" roughness={0.55} metalness={0.5} />
      </mesh>
    </group>
  );
}

function HydraulicChair({ support, origin, floorZ }: { support: SupportSpec; origin: [number, number, number]; floorZ: number }) {
  const [cx, cy, topZ] = origin;
  const seat = support.pads.seat ?? {};
  const back = support.pads.back ?? {};
  const leg = support.pads["leg-rest"] ?? {};
  const arm = support.pads["right-armrest"] ?? {};
  const sw = seat.width_m ?? 0.53;
  const sl = seat.length_m ?? 0.45;
  const st = seat.foam_thickness_m ?? 0.08;
  const bw = back.width_m ?? 0.53;
  const bl = back.length_m ?? 0.7;
  const lw = leg.width_m ?? 0.45;
  const ll = leg.length_m ?? 0.55;
  const colH = Math.max(0.15, topZ - floorZ - st);
  const armSide = support.armrest_side === "left" ? 1 : support.armrest_side === "right" ? -1 : 0;

  return (
    <group name="studio-tattoo-chair">
      {/* Seat pad */}
      <mesh position={[cx, cy, topZ - st * 0.5]}>
        <boxGeometry args={[sw, sl, st]} />
        <meshStandardMaterial color="#23262f" roughness={0.85} metalness={0.05} />
      </mesh>
      {/* Reclined backrest pad */}
      <mesh position={[cx, cy + sl * 0.46 + bl * 0.34, topZ + bl * 0.24]} rotation={[0.58, 0, 0]}>
        <boxGeometry args={[bw, bl, st]} />
        <meshStandardMaterial color="#23262f" roughness={0.85} metalness={0.05} />
      </mesh>
      {/* Angled leg rest pad */}
      <mesh position={[cx, cy - sl * 0.46 - ll * 0.36, topZ - ll * 0.18]} rotation={[-0.42, 0, 0]}>
        <boxGeometry args={[lw, ll, st]} />
        <meshStandardMaterial color="#23262f" roughness={0.85} metalness={0.05} />
      </mesh>
      {/* Optional client armrest */}
      {armSide !== 0 && (
        <mesh position={[cx + armSide * (sw * 0.5 + (arm.width_m ?? 0.18) * 0.55), cy - 0.06, topZ + 0.06]}>
          <boxGeometry args={[arm.width_m ?? 0.18, arm.length_m ?? 0.4, arm.foam_thickness_m ?? 0.05]} />
          <meshStandardMaterial color="#292d38" roughness={0.82} metalness={0.06} />
        </mesh>
      )}
      {/* Central hydraulic pedestal */}
      <mesh position={[cx, cy, floorZ + colH * 0.5]} rotation={[Math.PI / 2, 0, 0]}>
        <cylinderGeometry args={[0.06, 0.075, colH, 12]} />
        <meshStandardMaterial color="#3b404e" roughness={0.35} metalness={0.7} />
      </mesh>
      <mesh position={[cx, cy, floorZ + 0.02]}>
        <boxGeometry args={[0.56, 0.72, 0.04]} />
        <meshStandardMaterial color="#1f222a" roughness={0.55} metalness={0.5} />
      </mesh>
    </group>
  );
}

function GlbAsset({
  url,
  position = [0, 0, 0],
  rotationZ = 0,
}: {
  url: string;
  position?: [number, number, number];
  rotationZ?: number;
}) {
  const { scene } = useGLTF(url);
  const cloned = useMemo(() => scene.clone(true), [scene]);
  // GLB files are exported in glTF Y-up; rotate +90 deg around X to align with Z-up world.
  return (
    <group position={position} rotation={[0, 0, rotationZ]}>
      <primitive object={cloned} rotation={[Math.PI / 2, 0, 0]} />
    </group>
  );
}

/** The wheeled base under the arm: its `rolling` body goes down to the floor, its `mount` stays at the arm's base. */
function RollingBase({ url, liftM }: { url: string; liftM: number }) {
  const { scene } = useGLTF(url);
  const lowered = useMemo(() => {
    const copy = scene.clone(true);
    copy.getObjectByName("rolling")!.position.y = -liftM;
    return copy;
  }, [scene, liftM]);
  return <primitive object={lowered} rotation={[Math.PI / 2, 0, 0]} name="rolling-base" />;
}

/** A site view is a proposed camera pose. Move the complete boom to its pivot, keeping both link lengths
 *  and the clamp upright. The clamp represents a possible mounting point, independent of the robot desk. */
function OverheadAssembly({ layout }: { layout: SharedStudioLayout }) {
  const rig = STUDIO_SCENE.rig.overhead;
  const { optical, boom, shelf } = useMemo(() => {
    const lens = new Vector3(...layout.cameraPosition);
    const forward = new Vector3(...layout.cameraTarget).sub(lens).normalize();
    // Keep the site viewing ray and roll the look-at basis 180° for the inverted D555.
    // Optical +Y points up the bracket toward the panel.
    const up = Math.abs(forward.z) > 0.98 ? new Vector3(0, 1, 0) : new Vector3(0, 0, 1);
    const right = up.cross(forward).normalize();
    const down = forward.clone().cross(right);
    const optical = new Matrix4().makeBasis(right, down, forward).setPosition(lens);
    const pivot = new Vector3(...rig.optical_pivot_m).applyMatrix4(optical);
    const joint = rig.boom_parts.find((part) => part.id === "hero_pivot")!;
    const socket = rig.boom_parts.find((part) => part.id === "hero_socket")!;
    const outward = new Vector3(...socket.center_m).sub(new Vector3(...joint.center_m));
    const azimuth = Math.atan2(-forward.y, -forward.x) - Math.atan2(outward.y, outward.x);
    const boom = new Matrix4().makeRotationZ(azimuth);
    const offset = new Vector3(...joint.center_m).applyMatrix4(boom);
    boom.setPosition(pivot.sub(offset));
    const table = STUDIO_SCENE.rig.lower_table;
    const shelf: [number, number, number] = [socket.center_m[0] - 0.034, socket.center_m[1], table.center_m[2]];
    return { optical, boom, shelf };
  }, [layout, rig]);

  return (
    <group name="studio-overhead">
      <group matrix={boom} matrixAutoUpdate={false} name="hero-mi01">
        {rig.boom_parts.map((part) => <RigPartMesh key={part.id} part={part} />)}
        <mesh position={shelf} name="clamp-seat">
          <boxGeometry args={[0.12, 0.105, STUDIO_SCENE.rig.lower_table.size_m![2]]} />
          <meshStandardMaterial color="#675843" roughness={0.7} />
        </mesh>
      </group>
      <group matrix={optical} matrixAutoUpdate={false} name="d555-optical">
        {rig.head_parts.map((part) => <RigPartMesh key={part.id} part={part} />)}
      </group>
    </group>
  );
}

function RigPartMesh({ part }: { part: RigObstaclePart }) {
  const color = useMemo(
    () => new Color(part.rgba[0], part.rgba[1], part.rgba[2]),
    [part.rgba],
  );
  const euler = useMemo(
    () => new Euler(part.rpy_rad[0], part.rpy_rad[1], part.rpy_rad[2], "ZYX"),
    [part.rpy_rad],
  );
  const opacity = part.rgba[3] ?? 1;
  const diffuser = part.id === "panel_diffuser";
  const target = useMemo(() => {
    const point = new Object3D();
    point.position.z = 1;
    return point;
  }, []);

  if (part.kind === "cylinder") {
    return (
      <group position={part.center_m} rotation={euler} name={part.id}>
        <mesh rotation={[Math.PI / 2, 0, 0]}>
          <cylinderGeometry args={[part.radius_m!, part.radius_m!, part.height_m!, 28]} />
          <meshStandardMaterial color={color} roughness={0.48} metalness={0.42} />
        </mesh>
      </group>
    );
  }

  const [sx, sy, sz] = part.size_m ?? [0.1, 0.1, 0.1];
  return (
    <group position={part.center_m} rotation={euler} name={part.id}>
      <mesh>
        <boxGeometry args={[sx, sy, sz]} />
        <meshStandardMaterial
          color={color}
          emissive={diffuser ? "#fff9ef" : "#000000"}
          roughness={part.group === "desk" ? 0.72 : 0.48}
          metalness={part.group === "desk" ? 0.12 : 0.42}
          transparent={opacity < 0.99}
          opacity={opacity}
        />
      </mesh>
      {diffuser && (
        <>
          <primitive object={target} />
          <spotLight position={[0, 0, 0.003]} target={target} color="#fff9ef" intensity={0.6}
            distance={2.5} angle={1.13} penumbra={0.7} />
        </>
      )}
    </group>
  );
}

/** Real Tatbot rig: actual xArm 7 + dual D405 wrist cameras + R7 EE + tattoo pen,
 *  actual calibrated desk & clamps, installed palette + mini rinse palette,
 *  and the desk equipment. The overhead assembly has its own placement. */
function RealTatbotRig({
  layout,
  base,
  showRobot,
  showRig,
}: {
  layout: SharedStudioLayout;
  base: string;
  showRobot: boolean;
  showRig: boolean;
}) {
  const [rx, ry] = layout.robotBasePos;
  const floorLocalZ = layout.floorZ - layout.robotMountZ;
  const desk = STUDIO_SCENE.rig.desk_parts.find((p) => p.id === "upper_desk_top");
  const onDesk = layout.armStand === "desk";
  const deskTopZ = desk ? desk.center_m[2] + (desk.size_m?.[2] ?? 0.03) * 0.5 : -0.012;
  const deskBottomZ = desk ? desk.center_m[2] - (desk.size_m?.[2] ?? 0.03) * 0.5 : -0.042;
  const legH = Math.max(0.15, deskBottomZ - floorLocalZ);
  const legZ = floorLocalZ + legH * 0.5;
  const legOffsets: [number, number][] = desk && desk.size_m
    ? [
        [desk.center_m[0] - desk.size_m[0] * 0.44, desk.center_m[1] - desk.size_m[1] * 0.44],
        [desk.center_m[0] + desk.size_m[0] * 0.44, desk.center_m[1] - desk.size_m[1] * 0.44],
        [desk.center_m[0] - desk.size_m[0] * 0.44, desk.center_m[1] + desk.size_m[1] * 0.44],
        [desk.center_m[0] + desk.size_m[0] * 0.44, desk.center_m[1] + desk.size_m[1] * 0.44],
      ]
    : [];

  return (
    <group
      position={[rx, ry, layout.robotMountZ]}
      rotation={[0, 0, layout.robotYawRad]}
      name="studio-real-tatbot-rig"
    >
      {/* Actual Tatbot desk, clamps, edge bin, and control box from rig-scene-obstacles.yaml */}
      {showRig && onDesk && (
        <group name="studio-real-desk">
          {STUDIO_SCENE.rig.desk_parts.map((part) => (
            <RigPartMesh key={part.id} part={part} />
          ))}
          {legOffsets.map(([lx, ly], idx) => (
            <mesh key={idx} position={[lx, ly, legZ]}>
              <boxGeometry args={[0.042, 0.042, legH]} />
              <meshStandardMaterial color="#1f232c" roughness={0.5} metalness={0.55} />
            </mesh>
          ))}
        </group>
      )}

      {/* The wheeled office-chair base (urdf/rolling_base.urdf) */}
      {showRobot && !onDesk && (
        <Suspense fallback={null}>
          <RollingBase url={`${base}${STUDIO_SCENE.assets.rolling_base_glb}`} liftM={-floorLocalZ} />
        </Suspense>
      )}

      {/* Actual xArm 7 + dual D405 wrist cameras + R7 EE + tattoo pen + cable sleeve (urdf/xarm7.urdf) */}
      {showRobot && (
        <Suspense fallback={null}>
          <GlbAsset url={`${base}${onDesk ? STUDIO_SCENE.assets.xarm7_glb : STUDIO_SCENE.assets.xarm7_raised_glb}`} />
        </Suspense>
      )}

      {/* Installed palette and rinse holder in the illustrative setup layout: they stand on the desk */}
      {showRig && onDesk && (
        <Suspense fallback={null}>
          <GlbAsset
            url={`${base}${STUDIO_SCENE.assets.palette_glb}`}
            position={[-0.14, 0.22, deskTopZ]}
            rotationZ={-Math.PI / 2}
          />
          <GlbAsset
            url={`${base}${STUDIO_SCENE.assets.rinse_glb}`}
            position={[-0.36, 0.24, deskTopZ]}
            rotationZ={Math.PI}
          />
        </Suspense>
      )}

    </group>
  );
}

/** Shared Setup/QA overlay rendered directly from `sim2`'s `rig_geometry` + constellation slots:
 *  recommended overhead camera pole ray, clear-zone canvas ellipse, and 4 AprilTag sticker pads. */
function SiteSetupOverlay({ overlay }: { overlay: StudioSetupOverlaySpec }) {
  const { rigGeometry, clearZoneUvM, slots = [], feasibilityGrade, empiricalStatus } = overlay;
  const accent =
    empiricalStatus === "real_regression"
      ? "#f97316"
      : feasibilityGrade === "feasible"
        ? MINT
        : feasibilityGrade === "needs_pose_variant"
          ? RED
          : AMBER;

  const { siteQuat, rayMid, rayQuat, rayLen, ovalGeo } = useMemo(() => {
    const origin = new Vector3(...rigGeometry.site_origin_m);
    const u = new Vector3(...rigGeometry.site_u_axis).normalize();
    const v = new Vector3(...rigGeometry.site_v_axis).normalize();
    const n = new Vector3(...rigGeometry.site_normal).normalize();
    const basis = new Matrix4().makeBasis(u, v, n);
    const sQuat = new Quaternion().setFromRotationMatrix(basis);

    const cam = new Vector3(...rigGeometry.camera_pole_pos_m);
    const diff = origin.clone().sub(cam);
    const len = Math.max(diff.length(), 0.05);
    const dir = diff.clone().divideScalar(len);
    const rMid = cam.clone().add(origin).multiplyScalar(0.5);
    const rQuat = new Quaternion().setFromUnitVectors(new Vector3(0, 1, 0), dir);

    const [cu, cv] = clearZoneUvM ?? [0.032, 0.022];
    const segs = 40;
    const pts: number[] = [];
    for (let i = 0; i <= segs; i++) {
      const a = (i / segs) * Math.PI * 2;
      pts.push(Math.cos(a) * cu, Math.sin(a) * cv, 0.0025);
    }
    const geo = new BufferGeometry();
    geo.setAttribute("position", new Float32BufferAttribute(pts, 3));
    return { siteQuat: sQuat, rayMid: rMid, rayQuat: rQuat, rayLen: len, ovalGeo: geo };
  }, [rigGeometry, clearZoneUvM]);

  useEffect(() => () => ovalGeo.dispose(), [ovalGeo]);

  return (
    <group name="studio-site-setup-overlay">
      {/* Site tangent frame: clear-zone canvas oval + 4 constellation sticker pads */}
      <group position={rigGeometry.site_origin_m} quaternion={siteQuat}>
        <lineLoop geometry={ovalGeo}>
          <lineBasicMaterial color={accent} />
        </lineLoop>
        <mesh position={[0, 0, 0.002]}>
          <circleGeometry args={[0.005, 16]} />
          <meshBasicMaterial color={accent} transparent opacity={0.85} />
        </mesh>
        {slots.map((slot) => {
          const isAnchor = Boolean(slot.required_for_orientation || slot.size_m >= 0.016);
          return (
            <group key={slot.id} position={[slot.u_m, slot.v_m, 0.003]}>
              <mesh>
                <boxGeometry args={[slot.size_m, slot.size_m, 0.0018]} />
                <meshStandardMaterial
                  color={isAnchor ? AMBER : PURPLE}
                  emissive={isAnchor ? AMBER : PURPLE}
                  emissiveIntensity={0.45}
                  roughness={0.35}
                />
              </mesh>
            </group>
          );
        })}
      </group>

      {/* The ray starts at the D555 optical centre. */}
      <mesh position={rayMid} quaternion={rayQuat}>
        <cylinderGeometry args={[0.0022, 0.0022, rayLen, 8]} />
        <meshBasicMaterial color={accent} transparent opacity={0.55} />
      </mesh>
    </group>
  );
}
